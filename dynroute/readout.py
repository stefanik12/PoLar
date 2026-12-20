"""Reading answers, fitness and confidence out of one forward pass (paper Eq. 1, Eq. 2, Appendix B).

fitness     Eq. 1 term p_pi(y_i | D_-i, x_i): the gold answer is teacher-forced after the answer scaffold.
            Free-form gold text (MMLU golds are option TEXTS): geometric-mean probability of the tokens of
            "<gold>}" (length-normalised, not compared with the other options).
            Gold that is a single letter A-D (textual ARC): probability of the gold letter normalised over the
            four letter tokens.
answer      Direct / Program arms: sample at most 120 tokens after the scaffold; the answer is the text before
            the first "}"; confidence (Eq. 2) = geometric-mean probability of those tokens.
answer_cot  CoT arm: reason with a 10k-token budget; answer = content of the last balanced \\boxed{...};
            if the chain never wrote \\boxed{, append the scaffold and decode 80 tokens greedily (budget
            forcing). Confidence = one extra forward that appends the scaffold and the model's own answer.
Answers are scored with selection.ok.
"""
import math
import re

import torch

from .programs import run_program, n_layers
from .prompts import SCAFFOLDS


def _forward_logprobs(model, ids, start, n, keep_all=False):
    """log-probabilities of tokens ids[start:start+n] given everything before them (no KV cache).
    Confidence passes materialise only the scored positions (logits_to_keep), fitness passes all, as they ran.
    ids: (1, T) token ids. Returns (lp, tok_lp): lp (n, vocab) = log-softmax at the n positions that predict the
    scored tokens; tok_lp (n,) = log-probability of each scored token."""
    with torch.no_grad():
        # logits_to_keep = T - (start - 1): keep the logits of positions start-1 .. T-1 only
        kw = {} if keep_all else dict(logits_to_keep=ids.shape[1] - (start - 1))
        logits = model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False, **kw).logits
    # position t predicts token t+1, so tokens start .. start+n-1 are predicted at positions start-1 .. start+n-2;
    # with logits_to_keep those positions are the first n rows of the kept logits
    lp = torch.log_softmax(logits[0, start - 1:start - 1 + n].float() if keep_all else logits[0, :n].float(), -1)
    return lp, lp.gather(1, ids[0, start:start + n, None])[:, 0]      # pick each scored token's log-probability


def fitness(model, tok, prompt, gold, path=None, letters="ABCD"):
    """p_pi(gold | prompt) under program `path` (Eq. 1). Returns (p, greedy_match).
    greedy_match: whether greedy decoding would emit exactly these gold tokens (None for letter golds)."""
    with run_program(model, path or list(range(n_layers(model)))):    # no path = the standard pass
        p_ids = tok(prompt, return_tensors="pt").input_ids
        # the gold is encoded on its own and appended as ids (the prompt/gold boundary is never re-tokenised);
        # "}" closes the \boxed{ of the scaffold, so the model must also end the answer there
        g_ids = tok.encode(str(gold).strip() + "}", add_special_tokens=False)
        ids = torch.cat([p_ids, torch.tensor([g_ids])], 1).to(model.device)
        lp, tok_lp = _forward_logprobs(model, ids, p_ids.shape[1], len(g_ids), keep_all=True)
        # letter gold: "A}" is one or two tokens; the letter is the first
        if str(gold).strip().upper() in letters and len(g_ids) <= 2:   # letter answer: normalise over the letters
            letter_ids = [tok.encode(c, add_special_tokens=False)[0] for c in letters]
            if g_ids[0] not in letter_ids:                 # the gold letter merged with "}" into another token
                return 0.0, None
            # softmax over the four letter tokens at the first answer position, read at the gold letter
            return math.exp(float(torch.log_softmax(lp[0, letter_ids], -1)[letter_ids.index(g_ids[0])])), None
        # geometric mean of the gold tokens' probabilities; greedy match = arg-max equals the gold at every position
        return math.exp(float(tok_lp.sum()) / len(g_ids)), bool((lp.argmax(-1) == ids[0, -len(g_ids):]).all())


def _generate(model, tok, ids, path, sampling, max_new_tokens):
    """Generate after `ids` (inside run_program). sampling: model-card settings, or None for greedy decoding.
    Only the standard pass uses the KV cache (a repeated layer would overwrite its own cache slot)."""
    identity = path == list(range(n_layers(model)))
    kw = dict(max_new_tokens=max_new_tokens, pad_token_id=tok.pad_token_id, use_cache=identity)
    kw.update(dict(do_sample=True, **sampling) if sampling else dict(do_sample=False))
    with torch.no_grad():
        return model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), **kw)   # (1, prompt + new tokens)


def read_answer(model, tok, out, start, keep_all=False):
    """The answer in the generated tokens out[0, start:] -- the text before the first "}", whitespace-normalised --
    and its confidence (Eq. 2): geometric-mean probability of the generated tokens up to and incl. the one holding
    the "}". Must run under the same program / routing that generated `out`. Returns (answer, confidence or None)."""
    gen = out[0, start:]                                       # the generated tokens only
    ans = " ".join(tok.decode(gen, skip_special_tokens=True).split("}")[0].split())   # text before "}", spaces collapsed
    if not ans:
        return ans, None                                       # no answer, no confidence
    # number of tokens up to and including the first one that contains "}" (a token may hold "}." or "}\n", so the
    # last two decoded characters are checked); all generated tokens if "}" never came
    stop = next((j + 1 for j in range(len(gen)) if "}" in tok.decode(gen[:j + 1])[-2:]), len(gen))
    _, tok_lp = _forward_logprobs(model, out, start, stop, keep_all)  # one forward over prompt + generation
    return ans, math.exp(float(tok_lp.sum()) / stop)


def answer(model, tok, prompt, path=None, sampling=None, max_new_tokens=120):
    """Direct / Program arm on an immediate-mode prompt. Returns (answer, confidence)."""
    path = path or list(range(n_layers(model)))
    with run_program(model, path):                             # generation and confidence under the same program
        ids = tok(prompt, return_tensors="pt").input_ids.to(model.device)
        return read_answer(model, tok, _generate(model, tok, ids, path, sampling, max_new_tokens), ids.shape[1])


def last_boxed(text):
    """Content of the last balanced \\boxed{...} (with \\text{...} unwrapped), or ''."""
    i = text.rfind("\\boxed{")                                 # start at the last \boxed{ and walk backwards
    while i != -1:
        depth, j = 1, i + 7                                    # i + 7: first character after "\boxed{"
        while j < len(text) and depth:                         # find the matching closing brace
            depth += {"{": 1, "}": -1}.get(text[j], 0)
            j += 1
        if depth == 0 and text[i + 7:j - 1]:                   # balanced and not empty
            raw = text[i + 7:j - 1]
            m = re.fullmatch(r"\\text\{(.*)\}", raw.strip(), re.S)
            return m.group(1) if m else raw
        i = text.rfind("\\boxed{", 0, i)                       # unbalanced or empty: try the previous \boxed{
    return ""


def answer_cot(model, tok, prompt, scaffold, path=None, sampling=None, budget=10000):
    """CoT arm on a cot-mode prompt. Returns (answer, confidence, n_reasoning_tokens, forced)."""
    path = path or list(range(n_layers(model)))
    # the family's "close the chain + answer scaffold" text, e.g. "\n</think>\n\nThe final answer is \boxed{"
    force = tok(SCAFFOLDS[scaffold]["force"], return_tensors="pt", add_special_tokens=False).input_ids.to(model.device)
    with run_program(model, path):
        ids = tok(prompt, return_tensors="pt").input_ids.to(model.device)
        out = _generate(model, tok, ids, path, sampling, budget)     # the chain of thought (sampled)
        n_tok = out.shape[1] - ids.shape[1]
        resp, forced = tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True), False
        if "\\boxed{" not in resp:                     # budget forcing: commit an answer greedily
            out2 = _generate(model, tok, torch.cat([out, force], 1), path, None, 80)
            # the text the forced continuation added after chain + scaffold
            resp += SCAFFOLDS[scaffold]["force"] + tok.decode(out2[0, out.shape[1] + force.shape[1]:], skip_special_tokens=True)
            forced = True
        ans = " ".join(last_boxed(resp).strip().split())
        if not ans:
            return ans, None, n_tok, forced
        # confidence (Eq. 2): append scaffold + the model's own answer + "}" to the chain and score the answer tokens
        own = torch.tensor([tok.encode(ans + "}", add_special_tokens=False)], device=model.device)
        ids_c = torch.cat([out, force, own], 1)
        _, tok_lp = _forward_logprobs(model, ids_c, ids_c.shape[1] - own.shape[1], own.shape[1])
        return ans, math.exp(float(tok_lp.sum()) / own.shape[1]), n_tok, forced
