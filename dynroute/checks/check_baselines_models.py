"""Check (CPU, float32, no real training): the model side of dynroute/baselines == the code that ran.

Per model family, on the first 8 decoder layers of the real checkpoint (as in check_executor):
  MindSkip   gates with random router weights vs llm_depth_router.mindskip: eval-mode logits and masks,
             train-mode loss (CE + lambda * capacity term) and router gradients, the frozen-mask test arm
             (answer, Eq. 2 confidence, skip pattern, capacity; same sampling seed), routers.pt round trip
  Dr.LLM     teacher-forced features and routed decisions/logits vs llm_depth_router.drllm.LayerRouterDriver
             (run under the old per-family patch, as it ran), the routed greedy test arm, label prompts
Once:
  MindSkip training loop vs scripts/baselines/train_mindskip.py (DeepSeek, 8 layers, 8 rows, a few updates,
             with and without gradient checkpointing); Dr.LLM router training vs train_router.py on random
             features; PoLar candidate decoding with the stored few-shot checkpoints vs the stored test rows.

    cd <dir containing dynroute/> && HF_HOME=/data/llmc-michal/PP2/hf HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES= \\
      POLAR_REPO=/data/llmc-michal/PP2/PoLar python -I -m dynroute.checks.check_baselines_models [family ...]
"""
import json
import os
import sys
import tempfile

REPO = os.environ.get("POLAR_REPO", "/data/llmc-michal/PP2/PoLar")
sys.path.insert(0, os.getcwd())                     # dynroute from the current directory (python -I drops it)
sys.path.append(REPO)                               # llm_depth_router (the original code)
for sub in ("scripts/baselines", "scripts/baselines/drllm"):   # train_mindskip.py, train_router.py
    sys.path.append(os.path.join(REPO, sub))

import torch                                                          # noqa: E402
from transformers import AutoTokenizer                               # noqa: E402

from dynroute.baselines import mindskip, drllm, polar_predictor      # noqa: E402
from dynroute.checks.check_executor import MODELS as CKPT, truncated  # noqa: E402
from dynroute.models import MODELS                                    # noqa: E402

# family (check_executor.MODELS key) -> model tag of dynroute.models / drllm.LABEL_SCAFFOLD
FAMILIES = {"qwen2": "ds", "llama": "lm8", "ministral3": "min3", "qwen3": "q3", "qwen3_5": "q35",
            "gemma4": "gm26", "gemma4_dense": "gm31"}
# a short raw-text query (no chat template) ending in the answer scaffold
PROMPT = "Q: Which planet is known as the red planet?\nchoice: Mars\nchoice: Venus\nA: The final answer is \\boxed{"
SAMPLING = dict(temperature=.6, top_p=.95)                            # sampling kwargs of the MindSkip test arm
results = {}                                                          # check name -> passed


def report(name, ok, detail=""):
    """Record and print one check result."""
    results[name] = bool(ok)
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}", flush=True)


def last_logits(model, ids):
    """Next-token logits (vocab,) at the last position of one cache-free forward of ids (1, T)."""
    with torch.no_grad():
        return model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False).logits[0, -1]


def orig_conf(model, tok, out, p0, logits_to_keep):
    """Eq. 2 confidence exactly as eval_mindskip.py (logits_to_keep) / eval_mmlu.py (full logits) computed it.
    out: (1, T) prompt + generated ids; p0: prompt length."""
    gen = out[0, p0:]                                                 # generated ids
    # answer length n: up to the first token after which the decoded text's last 2 characters contain "}"
    n = next((j + 1 for j in range(len(gen)) if "}" in tok.decode(gen[:j + 1])[-2:]), len(gen))
    kw = dict(logits_to_keep=out.shape[1] - (p0 - 1)) if logits_to_keep else {}   # logits from position p0 - 1 on
    with torch.no_grad():
        lg = model(input_ids=out, attention_mask=torch.ones_like(out), use_cache=False, **kw).logits
    off = 0 if logits_to_keep else p0 - 1                             # row of lg that predicts token p0
    # log-probabilities of the n answer tokens, (n,)
    lp = torch.log_softmax(lg[0, off:off + n].float(), -1).gather(1, out[0, p0:p0 + n, None])[:, 0]
    return round(torch.exp(lp.sum() / n).item(), 6)                   # geometric mean of the token probabilities


def check_family(fam):
    """MindSkip and Dr.LLM model-side checks on the first 8 layers of family `fam` (the checks listed above)."""
    tag, name = FAMILIES[fam], CKPT[fam]                              # model tag, checkpoint of that family
    tok = AutoTokenizer.from_pretrained(name)
    ids = tok(PROMPT, return_tensors="pt").input_ids
    model = truncated(name)                                           # first 8 decoder layers, float32
    for p in model.parameters():
        p.requires_grad_(False)                                       # base weights frozen: only routers get grads
    d = model.config.get_text_config().hidden_size                    # text hidden size (multimodal configs too)
    lam, new = .1, {}                                                 # capacity-loss weight; results of the new code

    # ---------------- new code (stock forward) ----------------
    gates = mindskip.attach(model)
    model.eval()
    for seed in range(50):                                            # random routers that switch some layers off
        g = torch.Generator().manual_seed(seed)
        W = {i: torch.randn(1, d, generator=g) * 3 / d ** .5 for i in gates}   # (1, d) per gate, std 3 / sqrt(d)
        with torch.no_grad():
            for i, gt in gates.items():
                gt.router.weight.copy_(W[i])
        new["ms_logits"] = last_logits(model, ids)
        new["ms_masks"] = [float(gt.mask[0, 0]) for gt in gates.values()]   # 1. = attention on, 0. = off
        if 0 < sum(new["ms_masks"]) < len(gates):                     # stop at the first seed with a mixed mask
            break
    model.train()
    # language-model CE on the prompt itself (labels = ids)
    ce = model(input_ids=ids, attention_mask=torch.ones_like(ids), labels=ids, use_cache=False).loss
    mod = [gt.loss for gt in gates.values()]                          # per-gate capacity terms
    (ce.float() + lam * sum(mod[1:], mod[0])).backward()              # CE + lambda * sum of the capacity terms
    new["ms_loss"] = ce.item()
    new["ms_grads"] = [gt.router.weight.grad.clone() for gt in gates.values()]
    model.eval()
    torch.manual_seed(0)                                              # sampling seed, repeated for the original
    new["ms_answer"] = mindskip.answer(model, tok, gates, PROMPT, "Mars", SAMPLING, max_new_tokens=6)
    routers_file = tempfile.mktemp(suffix=".pt")
    torch.save(mindskip.state(gates, model), routers_file)            # the original loads these routers below
    mindskip.detach(model, gates)

    D = 8                                                             # layers of the truncated model
    counts = [1, 2, 0, 1, 1, 2, 1, 1]                                 # teacher-forced counts: skip, run, repeat
    with torch.no_grad(), drllm.Driver(model, counts=counts) as drv:
        new["dr_forced_logits"] = model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False).logits[0, -1]
    new["dr_forced_feats"] = torch.stack(drv.features)               # (D, 8, d) pooled layer inputs
    torch.manual_seed(1)                                              # random router initialisation
    routers = drllm.make_routers(D, d).float()
    with torch.no_grad(), drllm.Driver(model, routers=routers) as drv:
        model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False)
    new["dr_decisions"], new["dr_routed_feats"] = drv.decisions, torch.stack(drv.features)
    new["dr_answer"] = drllm.answer(model, tok, routers, PROMPT, "Mars", max_new_tokens=6)

    # ---------------- original code (old per-family patch, as it ran) ----------------
    from llm_depth_router.model import apply_ulysses_patch, setup_custom_path, _supported_model_key
    from llm_depth_router import drllm as odr
    from llm_depth_router.mindskip import attach_mindskip
    from dynroute.programs import decoder_stack
    apply_ulysses_patch(name)
    if _supported_model_key(name) == "ministral3":
        from llm_depth_router.patches.ministral3 import _ministral3_forward_patch
        type(decoder_stack(model)).forward = _ministral3_forward_patch
    model.model.loop_safe = True
    setup_custom_path(model, list(range(D)))                          # the original executor, standard pass
    ctl = attach_mindskip(model)
    ctl.load_routers(routers_file)                                    # also checks the routers.pt format
    model.eval()
    ok = torch.equal(last_logits(model, ids), new["ms_logits"])       # bit-equal logits
    ok &= [float(ctl.gates[i].last_mask[0, 0]) for i in ctl.layer_indices] == new["ms_masks"]
    report(f"{fam} mindskip eval logits+masks", ok, f"masks {new['ms_masks']}")
    model.train()
    ce = model(input_ids=ids, attention_mask=torch.ones_like(ids), labels=ids, use_cache=False).loss
    (ce.float() + lam * ctl.mod_loss()).backward()
    # largest gradient difference of any gate, relative to that gate's largest new-code gradient entry
    diff = max(float((ctl.gates[i].router.weight.grad - gn).abs().max() / gn.abs().max())
               for i, gn in zip(ctl.layer_indices, new["ms_grads"]))
    # bit-equal, except Gemma-4-26B: its MoE backward is not bit-deterministic on CPU (two identical backward
    # passes of the same code differ by ~1e-6 relative), so there the gradients must agree to 1e-5 relative
    ok = ce.item() == new["ms_loss"] and diff <= (1e-5 if fam == "gemma4" else 0.0)
    report(f"{fam} mindskip train loss+grads", ok, f"max relative grad diff {diff:.1e}")
    model.eval()
    torch.manual_seed(0)                                              # eval_mindskip.py, inline
    with torch.no_grad():
        model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False)   # prompt pass: the decision
        skip, caps = ctl.skip_pattern(), [c for c in ctl.capacities().values()]
        ctl.freeze()                                                  # pin that mask for generation
        out = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=6,
                             pad_token_id=tok.pad_token_id, use_cache=False, do_sample=True, **SAMPLING)
    raw = tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True).split("}")[0]   # text before the first "}"
    ans, a = " ".join(raw.split()), new["ms_answer"]                  # whitespace collapsed
    # same answer, same gated-off layers, same capacity (mean share of routed attention sub-layers on)
    ok = ans == a["answer"] and skip == a["skip_layers"] and round(sum(caps) / len(caps), 4) == a["mindskip_capacity"]
    ok &= not ans or orig_conf(model, tok, out, ids.shape[1], True) == a["ans_conf"]   # no answer: no confidence
    report(f"{fam} mindskip frozen-mask arm", ok, f"answer {ans!r} conf {a.get('ans_conf')} skip {skip}")
    ctl.unfreeze()
    ctl.detach()

    # the original Dr.LLM driver: teacher-forced with the same counts, then routed by the same random routers
    drv = odr.LayerRouterDriver(model, mode="forced", counts=counts, capture=True)
    with torch.no_grad(), drv:
        lg = model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False).logits[0, -1]
    report(f"{fam} drllm forced features+logits", torch.equal(drv.feature_block(), new["dr_forced_feats"])
           and torch.equal(lg, new["dr_forced_logits"]))
    drv = odr.LayerRouterDriver(model, mode="routed", routers=routers, capture=True)
    with torch.no_grad(), drv:
        model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False)
    report(f"{fam} drllm routed decisions+features", drv.decisions == new["dr_decisions"]
           and torch.equal(drv.feature_block(), new["dr_routed_feats"]), f"decisions {drv.decisions}")
    path = odr.labels_to_path(drv.decisions)                          # eval_mmlu.py phase 2, inline
    setup_custom_path(model, path)
    with torch.no_grad():
        out = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=6,
                             pad_token_id=tok.pad_token_id, use_cache=False, do_sample=False)
    raw = tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True).split("}")[0]   # text before the first "}"
    ans, a = " ".join(raw.split()), new["dr_answer"]
    ok = ans == a["answer"] and (not ans or orig_conf(model, tok, out, ids.shape[1], False) == a["ans_conf"])
    report(f"{fam} drllm routed greedy arm", ok, f"answer {ans!r} conf {a.get('ans_conf')}")
    setup_custom_path(model, list(range(D)))                          # back to the standard pass

    q = "Which planet is known as the red planet?" + drllm.SUFFIX
    sc = drllm.LABEL_SCAFFOLD[tag]
    # the prompt text the labels and features were computed on, same string from both implementations
    report(f"{fam} drllm label prompt", drllm.label_prompt(tok, q, sc) == odr.render_label_prompt(tok, q, True, sc))
    del model


def check_mindskip_training():
    """mindskip.train == train_mindskip.py on DeepSeek's first 8 layers and 8 calibration rows: identical router
    weights and validation report (CE, capacity, number of updates), without and with gradient checkpointing."""
    import llm_depth_router.model as lm
    import train_mindskip
    name = CKPT["qwen2"]
    tok = AutoTokenizer.from_pretrained(name)
    rows = [json.loads(line) for line in open("/data/llmc-michal/PP2/data_calib_mixed5000.jsonl")][:8]
    tmp = tempfile.mkdtemp()
    data = os.path.join(tmp, "calib.jsonl")                           # the 8 rows as the original's --data file
    with open(data, "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
    over = dict(max_samples=8, val_samples=2, global_bs=2, seqlen=256, lr=1e-2)   # = the command-line flags below
    for gc in (False, True):
        lm.get_model = lambda *a, **k: truncated(name)                # the original loads the full model here
        sys.argv = ["train_mindskip.py", "--model_path", name, "--lambda", "0.1", "--out", tmp, "--data", data,
                    "--max_samples", "8", "--val_samples", "2", "--global_bs", "2", "--seqlen", "256",
                    "--lr", "1e-2", "--device", "cpu"] + (["--gradient_checkpointing"] if gc else [])
        train_mindskip.main()                                         # writes routers.pt and val_report.json to tmp
        old = torch.load(os.path.join(tmp, "routers.pt"))["routers"]
        old_rep = json.load(open(os.path.join(tmp, "val_report.json")))
        gates, rep = mindskip.train(truncated(name), tok, rows, .1, gradient_checkpointing=gc, **over)
        # routers.pt keys are the layer indices as strings
        ok = all(torch.equal(old[str(i)]["weight"], gt.router.weight.detach()) for i, gt in gates.items())
        ok &= all(rep[k] == old_rep[k] for k in ("val_ce", "realized_capacity", "updates"))
        report(f"mindskip training loop (checkpointing={gc})", ok,
               f"val_ce {rep['val_ce']} vs {old_rep['val_ce']}, capacity {rep['realized_capacity']}, updates {rep['updates']}")


def check_drllm_training():
    """drllm.train == train_router.py on random features: identical router state dicts after 3 epochs."""
    import train_router
    g = torch.Generator().manual_seed(3)
    n, L, d = 60, 4, 16                                               # samples, layers, hidden size
    X = torch.randn(n, L, 8, d, generator=g).half()                   # (n, L, 8 windows, d), fp16 as cached
    Y = torch.randint(0, 3, (n, L), generator=g).to(torch.int8)       # labels skip / execute / repeat
    ds = ["a"] * 30 + ["b"] * 30                                      # two dataset slices (10 held out of each)
    tmp = tempfile.mkdtemp()
    f = os.path.join(tmp, "features.shard0of1.pt")                    # the feature-shard format the original reads
    torch.save({"features": X, "labels": Y, "dataset": ds, "sha1": [str(i) for i in range(n)],
                "meta": {"model_path": "synthetic"}}, f)
    train_router.main(["--features", f, "--out_dir", tmp, "--epochs", "3", "--warmup_steps", "5", "--device", "cpu"])
    old = torch.load(os.path.join(tmp, "routers.pt"), weights_only=False)["state_dict"]
    routers, info = drllm.train(X, Y, ds, epochs=3, warmup=5, device="cpu")
    ok = all(torch.equal(old[k], v) for k, v in routers.state_dict().items())
    report("drllm router training (synthetic features)", ok, json.dumps(info))


def check_polar_candidates(n=5):
    """polar_predictor.candidates with the stored few-shot checkpoints of DeepSeek and Llama == the 5 candidate
    programs (and decode scores) stored in the test rows, for the first n MMLU test queries."""
    test = [json.loads(line) for line in open(f"{REPO}/data/mmlu_test.jsonl")][:n]
    for tag in ("ds", "lm8"):
        D = MODELS[tag]["layers"]
        # the first .pt file found under the model's checkpoint dir
        ck = next(os.path.join(dp, f) for dp, _, fs in os.walk(f"/data/llmc-michal/PP2/out/fs/polar_ckpt_{tag}")
                  for f in fs if f.endswith(".pt"))
        pred = polar_predictor.load_predictor(ck, D)
        stored = {}                                                   # query id -> [(rank, program, decode score)]
        for line in open(f"/data/llmc-michal/PP2/out/fs/polararm_{tag}/results.shard0.jsonl"):
            r = json.loads(line)
            stored.setdefault(r["id"], []).append((r["cand_rank"], r["path"], r["decode_score"]))
        # new candidates paired with the stored ones in rank order
        pairs = [(a, b) for q in test for a, b in zip(polar_predictor.candidates(pred, q["question"], D),
                                                       sorted(stored[q["id"]]))]
        ok = len(pairs) == 5 * n and all(a[:2] == b[:2] for a, b in pairs)   # 5 per query; same rank and program
        dmax = max(abs(a[2] - b[2]) for a, b in pairs)                # the runs decoded on GPU: scores agree to ~1e-6
        report(f"polar few-shot candidates {tag}", ok and dmax < 1e-5,
               f"{n} test queries x 5 candidates: programs identical, max |score diff| {dmax:.1e}")


if __name__ == "__main__":
    # family names given on the command line, else all; --skip-families / --families-only select the parts
    fams = [a for a in sys.argv[1:] if a in FAMILIES] or list(FAMILIES)
    if "--skip-families" not in sys.argv:
        for fam in fams:
            check_family(fam)
    if "--families-only" not in sys.argv:
        check_drllm_training()
        check_mindskip_training()
        check_polar_candidates()
    print("ALL PASS" if all(results.values()) else f"FAILED: {[k for k, v in results.items() if not v]}")
