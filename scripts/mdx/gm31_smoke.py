"""gm31 smoke: sharded load, custom paths (identity/skip/loop), memory, depth."""
import json, os, time
os.environ.setdefault("POLAR_DEVICE_MAP", "auto")
import torch, transformers
from collections import Counter
from llm_depth_router.model import get_model, get_tokenizer, setup_custom_path

print("tf", transformers.__version__, "| gpus", torch.cuda.device_count(),
      torch.cuda.get_device_name(0),
      f"{torch.cuda.get_device_properties(0).total_memory/2**30:.0f}GiB", flush=True)
M = "google/gemma-4-31B-it"
t0 = time.time(); model = get_model(M, device="cuda").eval(); print(f"load {time.time()-t0:.0f}s", flush=True)
_cfg = model.config
D = int(getattr(_cfg, "num_hidden_layers", 0) or _cfg.text_config.num_hidden_layers)
print("depth", D, "| device_map:", Counter(str(d) for d in getattr(model, "hf_device_map", {}).values()))
tok = get_tokenizer(M)
row = json.loads(open("data/mmlu_test.jsonl").readline())
q = row.get("question") or row.get("prompt")
msgs = [{"role": "user", "content": q}]
s = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True) + "The final answer is \\boxed{"
inp = tok(s, return_tensors="pt").to(model.device)
print("prompt tokens", inp.input_ids.shape[1], "| gt", row.get("gt") or row.get("answer"))
for path, tag in [(list(range(D)), "identity"),
                  ([i for i in range(D) if i != D // 2], "skip1"),
                  (list(range(D)) + list(range(D - 4, D)), "loop4")]:
    setup_custom_path(model, path)
    kw = dict(max_new_tokens=8, do_sample=False, pad_token_id=tok.pad_token_id)
    if path != list(range(D)):
        kw["use_cache"] = False
    t0 = time.time()
    with torch.no_grad():
        out = model.generate(**inp, **kw)
    txt = tok.decode(out[0][inp.input_ids.shape[1]:], skip_special_tokens=True)
    print(f"{tag:9s} {time.time()-t0:5.1f}s -> {txt!r}", flush=True)
print("max mem:", [f"cuda{i} {torch.cuda.max_memory_allocated(i)/2**30:.1f}GiB"
                   for i in range(torch.cuda.device_count())])
print("SMOKE_OK")
