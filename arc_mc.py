COT_GEN_KW = {}  # set by the caller for card-compliant sampling
"""Forced-choice evaluation for the multiple-choice textual ARC set (prep_arc.py).

Two things the math path cannot do:

1. `MCChecker` -- correctness is a letter comparison. No dart_math, therefore no
   Pebble worker: the C-level regex/sympy livelock that `AnswerChecker` exists to
   contain simply cannot happen on a single character.

2. `choose_letter` -- scores a program with ONE forward pass and no decoding. The
   `--immediate` scaffold already ends the prompt with "\\boxed{", so the answer is
   whatever token comes next; we read the logits at that position and take the argmax
   restricted to the option letters. That turns an MCTS rollout from "generate N
   tokens" into "one prefill", which is what makes 150-200 rollouts per problem
   affordable. It also means a degenerate program always emits a legal letter rather
   than garbage -- so its floor is chance, not zero, which is exactly why
   `score_variants` (below) exists.

`score_variants` implements consistency-across-option-orderings: a program is correct
on a problem only if it picks the gold in ALL k stored variants (gold sits in a
different position in each). Uniform guessing passes at (1/n_options)**k; a program
that always answers the same letter passes at 0.
"""
import ast
import math
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

LETTERS = "ABCDEFGH"

_BOXED = re.compile(r"\\boxed\{\s*\(?\s*([A-Ha-h])\s*\)?\s*\}")
_BARE = re.compile(r"\b([A-Ha-h])\b")


def extract_letter(resp: str) -> str:
    """Pull the chosen option letter out of a decoded response.

    Handles the immediate-mode convention where callers prepend the "\\boxed{" that
    lived in the prefill, plus the common stray forms ("(A)", "A.", " A").
    """
    if not resp:
        return ""
    m = _BOXED.search(resp)
    if m:
        return m.group(1).upper()
    head = resp.strip()[:24]
    m = _BARE.search(head)
    return m.group(1).upper() if m else ""


class MCChecker:
    """Drop-in stand-in for generate_mcts.AnswerChecker on letter-answer tasks."""

    def is_correct(self, gt: str, resp: str) -> Tuple[bool, str]:
        ans = extract_letter(resp)
        return (bool(ans) and ans == str(gt).strip().upper()), ans


# ---------------------------------------------------------------------------
# forced choice: one forward pass per (problem-variant, program)
# ---------------------------------------------------------------------------

def letter_token_ids(tokenizer, letters: str = "ABCD") -> List[int]:
    """First token id of each bare letter (the prompt ends with '{', so no space)."""
    ids = []
    for L in letters:
        enc = tokenizer.encode(L, add_special_tokens=False)
        if not enc:
            raise ValueError(f"tokenizer produced no tokens for option letter {L!r}")
        ids.append(int(enc[0]))
    if len(set(ids)) != len(ids):
        raise ValueError(f"option letters are not distinct as first tokens: {ids}")
    return ids


def choose_letter(pm, question: str, path: Sequence[int], letters: str,
                  letter_ids: Sequence[int]) -> Tuple[str, List[float]]:
    """Run `path` on `question` and return (chosen letter, per-letter logits).

    Single forward pass, no KV cache, no sampling -- fully deterministic.
    """
    from llm_depth_router.model import setup_custom_path

    setup_custom_path(pm.model, list(path))
    inputs = pm._build_inputs(question)
    with pm.torch.no_grad():
        out = pm.model(**inputs, use_cache=False)
    row = out.logits[0, -1].float()
    vals = [float(row[i]) for i in letter_ids]
    return letters[max(range(len(vals)), key=vals.__getitem__)], vals


def score_variants(pm, variants: List[Dict[str, str]], path: Sequence[int],
                   letters: str, letter_ids: Sequence[int],
                   short_circuit: bool = True) -> Tuple[bool, str, List[str]]:
    """Correct iff the program picks the gold in EVERY variant.

    Returns (all_correct, "picks/golds" summary string, picks). By default
    short-circuits on the first miss, so a wrong program usually costs one forward
    pass, not k. Pass ``short_circuit=False`` when the caller needs every variant
    scored (e.g. to count partial passes) -- see ``score_variants_full``.
    """
    picks: List[str] = []
    ok = True
    for v in variants:
        L, _ = choose_letter(pm, v["question"], path, letters, letter_ids)
        picks.append(L)
        if L != str(v["answer"]).strip().upper():
            ok = False
            if short_circuit:
                break
    golds = "".join(str(v["answer"]).strip().upper() for v in variants[: len(picks)])
    return ok, f"{''.join(picks)}|{golds}", picks


def score_variants_full(pm, variants: List[Dict[str, str]], path: Sequence[int],
                        letters: str, letter_ids: Sequence[int]) -> Dict[str, Any]:
    """Every variant scored, with the CONTINUOUS evidence kept.

    ``score_variants`` reduces a program's behaviour on a problem to one bit, which
    throws away almost everything the forward pass computed: with two demonstrations
    that leaves 2 bits to choose among ~100 candidate programs, so candidates tie in
    large blocks and any tie-break dominates the decision. Here we keep, per variant:

      p_gold  softmax over the option letters ONLY (a forced-choice probability)
      margin  p_gold - best competing option (signed; >0 exactly when correct)

    and return their means plus the pass count, so a caller can rank programs on a
    continuous scale instead of a 3-level one.
    """
    picks, pg, mg = [], [], []
    n_pass = 0
    for v in variants:
        gold = str(v["answer"]).strip().upper()
        L, vals = choose_letter(pm, v["question"], path, letters, letter_ids)
        picks.append(L)
        n_pass += int(L == gold)
        m = max(vals)
        ex = [math.exp(x - m) for x in vals]
        Z = sum(ex)
        probs = [e / Z for e in ex]
        gi = letters.index(gold)
        others = [p for j, p in enumerate(probs) if j != gi]
        pg.append(probs[gi])
        mg.append(probs[gi] - max(others))
    k = len(variants) or 1
    return {"n_pass": n_pass, "n_variants": len(variants),
            "correct": n_pass == len(variants),
            "p_gold": sum(pg) / k, "margin": sum(mg) / k,
            "p_gold_min": min(pg) if pg else 0.0,
            "margin_min": min(mg) if mg else 0.0,
            # per-ordering values, so a caller can measure how selection quality
            # scales with the number of trials (subsample 3 of 8, etc.)
            "p_gold_all": [round(x, 6) for x in pg],
            "margin_all": [round(x, 6) for x in mg],
            "picks": picks,
            "golds": "".join(str(v["answer"]).strip().upper() for v in variants)}


# ---------------------------------------------------------------------------
# chain-of-thought arm (the conventional baseline to contextualise programs against)
# ---------------------------------------------------------------------------

def _boxed_spans(resp: str) -> List[str]:
    """All \\boxed{...} contents, brace-matched (nested braces are common in grids)."""
    out, i = [], 0
    while True:
        j = resp.find("\\boxed{", i)
        if j < 0:
            return out
        k, depth = j + 7, 1
        while k < len(resp) and depth:
            if resp[k] == "{":
                depth += 1
            elif resp[k] == "}":
                depth -= 1
            k += 1
        out.append(resp[j + 7:k - 1])
        i = k


_OPTION_RE = re.compile(r"^([A-H])\.\s*(\[\[.*\]\])\s*$", re.M)


def options_from_question(question: str) -> Dict[str, str]:
    """letter -> canonical grid string, parsed back out of the rendered prompt."""
    out = {}
    for L, g in _OPTION_RE.findall(question):
        try:
            out[L] = repr(ast.literal_eval(g))
        except (ValueError, SyntaxError):
            pass
    return out


def extract_letter_cot(resp: str, question: str) -> str:
    """Letter chosen by a reasoning response.

    Takes the LAST \\boxed{} (a chain of thought often boxes intermediate work), and
    accepts either a bare letter or the grid itself -- the model frequently answers with
    the matrix despite being asked for a letter, and scoring that as wrong would
    understate the CoT baseline. A grid is matched against the options in the prompt.
    """
    spans = _boxed_spans(resp)
    for s in reversed(spans):
        t = s.strip().strip("()").strip()
        if len(t) == 1 and t.upper() in LETTERS:
            return t.upper()
        if t.startswith("[["):
            try:
                key = repr(ast.literal_eval(t))
            except (ValueError, SyntaxError):
                continue
            for L, g in options_from_question(question).items():
                if g == key:
                    return L
    # last resort: a trailing standalone letter, e.g. "... so the answer is C."
    m = re.findall(r"\b([A-H])\b[.)]?\s*$", resp.strip())
    return m[-1].upper() if m else ""


COT_FORCE = "\n</think>\n\nThe final answer is \\boxed{"


def score_variants_cot(model, tok, torch_mod, variants: List[Dict[str, str]],
                       path: Sequence[int], *, max_new_tokens: int = 1536,
                       letters: str = "ABCD",
                       letter_ids: Optional[Sequence[int]] = None) -> Dict[str, Any]:
    """Score a program on a problem WITH chain-of-thought reasoning.

    Same k-ordering consistency rule as the forced-choice path, so the number is
    directly comparable -- but each ordering costs a full generation instead of one
    forward pass, which is the whole point of the comparison.
    """
    from llm_depth_router.model import setup_custom_path

    setup_custom_path(model, list(path))
    picks, toks, caps = [], [], []
    n_pass = n_forced = 0
    for v in variants:
        instr = (v["question"]
                 + "\n\nPlease reason step by step, and put your final answer within \\boxed{}.")
        text = tok.apply_chat_template([{"role": "user", "content": instr}],
                                       tokenize=False, add_generation_prompt=True)
        inputs = tok([text], return_tensors="pt").to(model.device)
        with torch_mod.no_grad():
            o = model.generate(**inputs, max_new_tokens=max_new_tokens,
                               pad_token_id=tok.pad_token_id,
                               **(COT_GEN_KW or {"do_sample": False}))
        nt = int(o[0].shape[0] - inputs.input_ids.shape[1])
        resp = tok.decode(o[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
        L = extract_letter_cot(resp, v["question"])
        if not L and letter_ids is not None:
            # Budget forcing: reasoning ran past the cap without committing. Close
            # </think>, append the answer scaffold to the tokens ALREADY generated (no
            # re-tokenisation, so no boundary drift) and take the forced choice. Without
            # this, a capped generation scores as wrong and the CoT arm measures the
            # token budget rather than the model -- every smoke-test generation hit the
            # cap with no answer.
            suf = tok(COT_FORCE, return_tensors="pt", add_special_tokens=False)
            ids = torch_mod.cat([o[0].unsqueeze(0), suf.input_ids.to(o.device)], dim=1)
            with torch_mod.no_grad():
                out2 = model(input_ids=ids,
                             attention_mask=torch_mod.ones_like(ids), use_cache=False)
            row = out2.logits[0, -1].float()
            vals = [float(row[i]) for i in letter_ids]
            L = letters[max(range(len(vals)), key=vals.__getitem__)]
            n_forced += 1
        picks.append(L or "?")
        toks.append(nt)
        caps.append(nt >= max_new_tokens)
        n_pass += int(L == str(v["answer"]).strip().upper())
    return {"n_pass": n_pass, "n_variants": len(variants),
            "correct": n_pass == len(variants), "picks": picks,
            "golds": "".join(str(v["answer"]).strip().upper() for v in variants),
            "resp_tokens": sum(toks) // max(1, len(toks)), "hit_cap": any(caps),
            "no_answer": sum(1 for p in picks if p == "?"), "n_forced": n_forced}


def problem_variants(p: Dict[str, Any], question: str, gt: str,
                     max_k: Optional[int] = None) -> List[Dict[str, str]]:
    """Variant list for a problem record, falling back to the single (question, gt)."""
    vs = p.get("variants") or [{"question": question, "answer": gt}]
    return vs[:max_k] if max_k else list(vs)
