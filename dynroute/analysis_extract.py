"""How the inputs of Tables 3 and 4 were produced from the searches: pair mining (CPU) and hidden-state
capture (GPU). Compact rewrites of build_ds_pairs.py, mine_reverse_pairs.py, the balanced_sample of
extract_flip_geometry.py, mmlu_loop_scan.py and mmlu_b3_queries.py; execution goes through
programs.run_program instead of the old PathModel / setup_custom_path patches.

Not rewritten (their outputs are read from the hosts, see tables/table3.py): the chain-of-thought sampling
and anchor capture (mmlu_b3_cot.py, mmlu_turning_points.py, mmlu_tp_anchors.py) and the GSM1k branch-3
pipeline, whose outputs are lost.

States are LAST-TOKEN residual states after every executed decoder layer (no embedding row), as hooks on the
decoder layers recorded them; with a cycle the same layer appears several times in the trajectory.
Trajectories were cached by `cache_key` (hs_cache.HSCache layout: <root>/<key>.npy).
"""
import hashlib
from collections import Counter, defaultdict

from .programs import decoder_stack, run_program


def cache_key(pid, path):
    return hashlib.sha1((f"{pid}|" + ",".join(map(str, path))).encode()).hexdigest()[:16]


def loop_path(D, b0, w):
    """The standard pass with block [b0, b0+w-1] run once more right after itself."""
    full = list(range(D))
    return full[:b0 + w] + full[b0:b0 + w] + full[b0 + w:]


def exit_index(path, b1):
    """Trajectory index of the block's LAST execution (= b1 + w in a loop path, = b1 in the standard pass)."""
    return max(i for i, l in enumerate(path) if l == b1)


# ------------------------------------------------------------------------------ pair mining (CPU)

def matched_pairs(samples, D=28):
    """Table 4 pairs (build_ds_pairs.py). samples: search records {id, question, evaluated: [{path, correct}]}.
    Per problem, among programs that contain a repeat, group by (passes, repeated passes) and keep the
    group with the most repeated passes that holds both a correct and a wrong program; take the first of
    each (search order). A problem present in several pool files is merged (later records win per path)."""
    prob = {}
    for s in samples:
        routes = prob.setdefault(str(s["id"]), {})
        for e in s.get("evaluated", []):
            p = tuple(e.get("path") or ())
            if p and len(p) > len(set(p)):
                c = e.get("correct")
                routes[p] = (len(p), len(p) - len(set(p)), bool(e.get("reward", 0) >= 1.0) if c is None else bool(c))
    pairs = []
    for pid, routes in prob.items():
        by = defaultdict(lambda: {True: [], False: []})
        for p, (n, rep, ok) in routes.items():
            by[(n, rep)][ok].append(list(p))
        cand = [(k, v) for k, v in by.items() if v[True] and v[False]]
        if cand:
            (n, rep), v = max(cand, key=lambda kv: kv[0][1])
            pairs.append(dict(pid=pid, exec_len=n, rep=rep, correct_path=v[True][0],
                              wrong_path=v[False][0], ref_path=list(range(D))))
    return pairs


def repeated_runs(path):
    """Contiguous runs of layers executed more than once, as (first layer, width, min passes)."""
    reps = sorted(l for l, n in Counter(path).items() if n > 1)
    runs = []
    for l in reps:
        if runs and l == runs[-1][-1] + 1:
            runs[-1].append(l)
        else:
            runs.append([l])
    return [(r[0], len(r), min(path.count(l) for l in r)) for r in runs]


def drop_cycle(path, start, w):
    """The same program with the block [start, start+w-1] executed once."""
    out, i, blk = [], 0, list(range(start, start + w))
    while i < len(path):
        if path[i:i + w] == blk:
            out += blk; i += w
            while path[i:i + w] == blk:
                i += w
        else:
            out.append(path[i]); i += 1
    return out


def flip_pairs(supervisions, D=28):
    """Fix/break pairs (mine_reverse_pairs.py): a program with a cycle and the same program without it
    (dominant block = largest width x passes), both visited by the search, with opposite outcomes.
    Outcomes are OR-ed over the supervision files. Returns {'fix': rows, 'break': rows}."""
    ev = defaultdict(dict)
    for data in supervisions:
        for s in data["samples"]:
            for e in s.get("evaluated", []):
                c = e.get("correct")
                c = bool(e.get("reward", 0) >= 1.0) if c is None else bool(c)
                ev[str(s["id"])][tuple(e["path"])] = c or ev[str(s["id"])].get(tuple(e["path"]), False)
    out = {}
    for direction, want_on, want_off in (("fix", True, False), ("break", False, True)):
        rows, seen = [], set()
        for pid, E in ev.items():
            for path, ok in E.items():
                blocks = repeated_runs(list(path)) if ok == want_on else []
                if not blocks:
                    continue
                b = max(blocks, key=lambda x: x[1] * x[2])
                off = tuple(drop_cycle(list(path), b[0], b[1]))
                if off == path or len(set(off)) < 4 or E.get(off) != want_off or (pid, path, off) in seen:
                    continue
                seen.add((pid, path, off))
                rows.append(dict(id=pid, block=[b[0], b[0] + b[1] - 1], block_len=b[1], block_count=b[2],
                                 n_skip=D - len(set(path)), exec_len=len(path), path=list(path), path_off=list(off)))
        out[direction] = rows
    return out


def balanced_sample(rows, n=500):
    """The 500 + 500 pairs every fix/break analysis used: per problem the pair with the shortest program
    (then fewest distinct layers), problems in string order of their id, first n."""
    by = {}
    for r in rows:
        if r["id"] not in by or (r["exec_len"], len(set(r["path"]))) < (by[r["id"]]["exec_len"], len(set(by[r["id"]]["path"]))):
            by[r["id"]] = r
    return sorted(by.values(), key=lambda r: r["id"])[:n]


# --------------------------------------------------------------------------- MMLU cycle scan labels

def scan_routes(D, max_width=4):
    """The 122 single-block, one-extra-pass programs of the MMLU scan (Qwen3.5-9B, D = 32), in scan order."""
    return [(b0, w) for w in range(1, max_width + 1) for b0 in range(0, D - w + 1)]


def cycle_labels(scan, mode="all"):
    """Which cycles become queries and their helpful ('fix') / harmful ('break') label (mmlu_b3_queries.py).
    scan: [{id, identity_correct, identity_margin, routes: [{b0, L, correct, margin}]}], margin = gold
    option score minus the best other option (length-normalised log-probability, forced choice).
      'binary' answer flips: helpful = standard pass wrong and cycle right, harmful = the reverse;
      'all'    every cycle, labelled by the sign of its margin change (zero changes dropped);
      'graded' per item the 5 largest margin gains, each paired with the unused margin loss of closest size.
    Note: in the 'all' and 'graded' sets 'fix' means 'raises the gold margin', not 'flips the answer'."""
    rows = []
    for r in scan:
        idm, ok = r["identity_margin"], bool(r["identity_correct"])
        d = [(c, c["margin"] - idm) for c in r["routes"]]
        if mode == "binary":
            sel = [(c, "fix" if c["correct"] else "break") for c, _ in d if bool(c["correct"]) != ok]
        elif mode == "all":
            sel = [(c, "fix" if dm > 0 else "break") for c, dm in d if dm != 0]
        else:
            pos = sorted([x for x in d if x[1] > 0], key=lambda x: -x[1])[:5]
            neg, used, sel = [x for x in d if x[1] < 0], set(), []
            for c, dm in (pos if neg else []):
                free = [(j, abs(abs(x[1]) - dm)) for j, x in enumerate(neg) if j not in used]
                if not free:
                    break
                j = min(free, key=lambda t: t[1])[0]
                used.add(j)
                sel += [(c, "fix"), (neg[j][0], "break")]
        rows += [dict(id=r["id"], direction=lab, b0=c["b0"], b1=c["b0"] + c["L"] - 1, block_len=c["L"])
                 for c, lab in sel]
    return rows


# ----------------------------------------------------------------------------- model side (GPU)

def trajectory(model, input_ids, path):
    """Last-token state after every executed layer of `path` (cache-free forward), shape (len(path), H)."""
    import torch
    states = []
    hooks = [l.register_forward_hook(lambda _m, _i, out: states.append(
        (out[0] if isinstance(out, tuple) else out)[0, -1].detach().float().cpu()))
        for l in decoder_stack(model).layers]
    try:
        with run_program(model, path), torch.no_grad():
            model(input_ids=input_ids, attention_mask=torch.ones_like(input_ids), use_cache=False)
    finally:
        for h in hooks:
            h.remove()
    return torch.stack(states).numpy()


def option_scores(model, prompt_ids, option_ids, path):
    """Forced choice (mmlu_loop_scan.py): length-normalised log-probability of each option's tokens after
    the answer scaffold, one cache-free forward per option."""
    import torch
    out = []
    with run_program(model, path), torch.no_grad():
        for oid in option_ids:
            ids = torch.cat([prompt_ids, oid], 1)
            lp = torch.log_softmax(model(input_ids=ids, attention_mask=torch.ones_like(ids),
                                         use_cache=False).logits[0, -oid.shape[1] - 1:-1].float(), -1)
            out.append(float(lp.gather(1, oid[0, :, None]).sum()) / oid.shape[1])
    return out


def cycle_query(traj_loop, traj_full, b0, w):
    """C = h_on(b1) - h_off(b1): what the extra pass over [b0, b1] wrote, read at the block's last execution."""
    b1 = b0 + w - 1
    return traj_loop[exit_index(loop_path(len(traj_full), b0, w), b1)] - traj_full[b1]
