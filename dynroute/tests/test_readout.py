"""Reading fitness, answers and confidence out of forward passes (dynroute/readout.py; Eq. 1, Eq. 2, App. B).

References are computed independently from one plain forward of the full sequence. Scenarios follow the
log-likelihood conventions of evaluation harnesses (the continuation is tokenised on its own and appended, so
the context/continuation boundary is never re-tokenised) and answer-extraction tests for \\boxed{} answers."""
import math

import pytest

from dynroute import readout
from dynroute.programs import build, identity
from dynroute.prompts import render

Q = "Q: Which planet is known as the red planet?\n  choice: Mars\n  choice: Venus"


def plain_logprobs(model, ids):
    import torch
    with torch.no_grad():
        return torch.log_softmax(model(input_ids=ids, use_cache=False).logits[0].float(), -1)


# ---- last \boxed{...} extraction (pure Python) ------------------------------------------------------------------

@pytest.mark.parametrize("text, expected", [
    ("so \\boxed{Mars}", "Mars"),
    ("first \\boxed{Venus} then \\boxed{Mars}", "Mars"),                 # the LAST box counts
    ("\\boxed{\\frac{1}{2}}", "\\frac{1}{2}"),                           # nested braces
    ("\\boxed{\\text{Mars, the red planet}}", "Mars, the red planet"),    # \text{} unwrapped
    ("\\boxed{Mars} and an unclosed \\boxed{Ven", "Mars"),               # an unbalanced box is skipped
    ("\\boxed{Mars} \\boxed{}", "Mars"),                                 # an empty box is skipped
    ("no box at all", ""),
])
def test_last_boxed(text, expected):
    assert readout.last_boxed(text) == expected


# ---- fitness (Eq. 1) ------------------------------------------------------------------------------------------------

def test_fitness_is_the_length_normalised_gold_probability(tiny_qwen3):
    """p = exp(mean log p(token)) over the tokens of '<gold>}', each predicted from the position before it."""
    import torch
    model, tok = tiny_qwen3
    prompt = render(tok, Q, "qwen3", "immediate")
    p_ids = tok(prompt, return_tensors="pt").input_ids
    g_ids = tok.encode("Mars}", add_special_tokens=False)
    ids = torch.cat([p_ids, torch.tensor([g_ids])], 1)
    lp = plain_logprobs(model, ids)
    ref = math.exp(sum(float(lp[p_ids.shape[1] - 1 + j, t]) for j, t in enumerate(g_ids)) / len(g_ids))
    p, greedy = readout.fitness(model, tok, prompt, "Mars")
    assert p == pytest.approx(ref, rel=1e-5)
    assert greedy == all(int(lp[p_ids.shape[1] - 1 + j].argmax()) == t for j, t in enumerate(g_ids))


def test_fitness_scores_the_separately_encoded_gold_not_a_retokenised_join(tiny_qwen3):
    """Evaluation-harness convention: prompt ids + encode(gold + '}') are concatenated as ids. Here joint
    tokenisation of 'The capital is Pa' + 'ris}' would merge across the boundary; the fitness must equal the
    reference computed on the separately encoded ids."""
    import torch
    model, tok = tiny_qwen3
    prompt, gold = "The capital is Pa", "ris"
    p_ids = tok(prompt).input_ids
    g_ids = tok.encode(gold + "}", add_special_tokens=False)
    if p_ids + g_ids == tok(prompt + gold + "}").input_ids:
        pytest.skip("no merge across the boundary for this tokenizer")
    lp = plain_logprobs(model, torch.tensor([p_ids + g_ids]))
    ref = math.exp(sum(float(lp[len(p_ids) - 1 + j, t]) for j, t in enumerate(g_ids)) / len(g_ids))
    assert readout.fitness(model, tok, prompt, gold)[0] == pytest.approx(ref, rel=1e-5)


def test_fitness_strips_surrounding_whitespace_of_the_gold(tiny_qwen3):
    model, tok = tiny_qwen3
    assert readout.fitness(model, tok, "answer:", " Mars ") == readout.fitness(model, tok, "answer:", "Mars")


def test_fitness_under_a_program_differs_from_the_standard_pass(tiny_qwen3):
    model, tok = tiny_qwen3
    prompt = render(tok, Q, "qwen3", "immediate")
    D = model.config.num_hidden_layers
    assert readout.fitness(model, tok, prompt, "Mars", identity(D)) == readout.fitness(model, tok, prompt, "Mars")
    assert readout.fitness(model, tok, prompt, "Mars", build(D, [("rep", 1, 2, 1)]))[0] != \
        readout.fitness(model, tok, prompt, "Mars")[0]


def test_letter_gold_is_normalised_over_the_four_letters(tiny_qwen3):
    """Textual ARC: the gold is a letter; its probability is renormalised over A-D, so the four sum to 1."""
    model, tok = tiny_qwen3
    prompt = render(tok, "Pick A, B, C or D.", "qwen3", "immediate")
    total = sum(readout.fitness(model, tok, prompt, L)[0] for L in "ABCD")
    assert total == pytest.approx(1.0, abs=1e-6)


# ---- answers and confidence (Eq. 2) ------------------------------------------------------------------------------

class FakeTok:
    """Character-level tokenizer: token i = chr(i); enough to test the answer cut-off logic."""
    def decode(self, ids, skip_special_tokens=True):
        return "".join(chr(int(i)) for i in ids)


def test_read_answer_cuts_at_the_first_closing_brace_and_scores_up_to_it(monkeypatch):
    import torch
    seen = {}

    def fake_logprobs(model, out, start, n, keep_all=False):
        seen["n"] = n
        return None, torch.full((n,), math.log(.5))
    monkeypatch.setattr(readout, "_forward_logprobs", fake_logprobs)
    prompt = [ord(c) for c in "P:"]
    gen = [ord(c) for c in "Mars  is}.} more"]
    ans, conf = readout.read_answer(None, FakeTok(), torch.tensor([prompt + gen]), len(prompt))
    assert ans == "Mars is"                              # whitespace collapsed, text after "}" ignored
    assert seen["n"] == len("Mars  is}")                 # confidence covers the tokens up to and incl. "}"
    assert conf == pytest.approx(.5)


def test_read_answer_without_text_has_no_confidence():
    import torch
    ans, conf = readout.read_answer(None, FakeTok(), torch.tensor([[ord("P"), ord("}")]]), 1)
    assert ans == "" and conf is None


def test_answer_confidence_is_the_geometric_mean_probability_of_the_generated_tokens(tiny_qwen3):
    import torch
    model, tok = tiny_qwen3
    prompt = render(tok, Q, "qwen3", "immediate")
    ans, conf = readout.answer(model, tok, prompt, max_new_tokens=12)    # greedy
    if not ans:
        pytest.skip("the random tiny model produced no answer text")
    p_ids = tok(prompt, return_tensors="pt").input_ids
    with torch.no_grad():
        out = model.generate(input_ids=p_ids, attention_mask=torch.ones_like(p_ids), max_new_tokens=12,
                             do_sample=False, pad_token_id=tok.pad_token_id)
    gen = out[0, p_ids.shape[1]:].tolist()
    stop = next((j + 1 for j in range(len(gen)) if "}" in tok.decode(gen[:j + 1])[-2:]), len(gen))
    lp = plain_logprobs(model, out)
    ref = math.exp(sum(float(lp[p_ids.shape[1] - 1 + j, gen[j]]) for j in range(stop)) / stop)
    assert conf == pytest.approx(ref, rel=1e-4)


def test_greedy_generation_is_the_same_with_and_without_the_kv_cache(tiny_qwen3):
    """The standard pass generates with the cache, programs without it (a repeated layer would overwrite its
    cache slot); for the standard pass both must agree."""
    import torch
    model, tok = tiny_qwen3
    ids = tok(render(tok, Q, "qwen3", "immediate"), return_tensors="pt").input_ids
    kw = dict(attention_mask=torch.ones_like(ids), max_new_tokens=8, do_sample=False, pad_token_id=tok.pad_token_id)
    with torch.no_grad():
        assert torch.equal(model.generate(input_ids=ids, use_cache=True, **kw),
                           model.generate(input_ids=ids, use_cache=False, **kw))


def test_programs_generate_without_the_kv_cache(tiny_qwen3, monkeypatch):
    import torch
    model, tok = tiny_qwen3
    seen = []
    orig = model.generate
    monkeypatch.setattr(model, "generate", lambda **kw: seen.append(kw["use_cache"]) or orig(**kw))
    ids = tok("x", return_tensors="pt").input_ids
    D = model.config.num_hidden_layers
    readout._generate(model, tok, ids, identity(D), None, 2)
    readout._generate(model, tok, ids, build(D, [("rep", 0, 1, 1)]), None, 2)
    assert seen == [True, False]


def test_cot_answer_is_forced_when_the_chain_never_boxes_an_answer(tiny_qwen3):
    """Budget forcing: with a 4-token budget the random model writes no \\boxed{, so the scaffold is appended and
    an answer is decoded greedily (n_forced = 1)."""
    model, tok = tiny_qwen3
    ans, conf, n_tok, forced = readout.answer_cot(model, tok, render(tok, Q, "qwen3", "cot"), "qwen3", budget=4)
    assert n_tok <= 4 and forced is True
    assert (conf is None) == (ans == "")
