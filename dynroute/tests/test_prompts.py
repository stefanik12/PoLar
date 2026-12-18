"""Prompts and answer scaffolds (dynroute/prompts.py; paper §3.1, Appendix A).

Uses the real chat templates (tokenizers from the local cache), as in transformers' chat-templating tests:
the generation prompt is added, the answer scaffold is pre-filled in immediate mode and absent in CoT mode,
thinking is switched off / on through the template where the family supports it."""
import pytest

from dynroute.prompts import ANSWER, IMMEDIATE, REASON, SCAFFOLDS, render

Q = "Q: Which planet is known as the red planet?\n  choice: Mars\n  choice: Venus"


def test_every_scaffold_prefills_the_same_answer_scaffold():
    for name, sc in SCAFFOLDS.items():
        assert sc["prefill"].endswith(ANSWER), name
        assert sc["force"].endswith(ANSWER), name


def test_r1_closes_the_reasoning_block_before_the_answer():
    assert SCAFFOLDS["r1"]["prefill"] == "</think>\n\n" + ANSWER


def test_raw_scaffold_is_plain_text_without_a_chat_template(tiny_qwen3):
    _, tok = tiny_qwen3
    text = render(tok, Q, "raw", "immediate", system="Be brief.")
    assert text == "Be brief.\n\n" + Q + "\n\n" + IMMEDIATE + "\n\n" + ANSWER


def test_immediate_prompt_ends_in_the_answer_scaffold_and_cot_prompt_does_not(tiny_qwen3):
    _, tok = tiny_qwen3
    imm, cot = render(tok, Q, "qwen3", "immediate"), render(tok, Q, "qwen3", "cot")
    assert imm.endswith(ANSWER) and not cot.endswith(ANSWER)
    assert IMMEDIATE in imm and REASON in cot
    assert imm.count(Q) == cot.count(Q) == 1


def test_qwen3_thinking_is_off_in_immediate_mode_and_on_in_cot_mode(tiny_qwen3):
    """Qwen3's template writes an empty <think></think> block when enable_thinking=False."""
    _, tok = tiny_qwen3
    assert "<think>\n\n</think>" in render(tok, Q, "qwen3", "immediate")
    assert "<think>\n\n</think>" not in render(tok, Q, "qwen3", "cot")


def test_system_prompt_is_rendered_as_a_system_turn(tiny_llama):
    _, tok = tiny_llama
    text = render(tok, Q, "plain", "immediate", system="Answer with the option text.")
    assert "system" in text and "Answer with the option text." in text
    assert text.index("Answer with the option text.") < text.index(Q)


def test_generation_prompt_is_added_before_the_prefill(tiny_llama):
    """The prefill must sit in the assistant turn: the template's generation prompt comes right before it."""
    _, tok = tiny_llama
    text = render(tok, Q, "plain", "immediate")
    gen = tok.apply_chat_template([{"role": "user", "content": Q + "\n\n" + IMMEDIATE}], tokenize=False,
                                  add_generation_prompt=True)
    assert text == gen + ANSWER


def test_the_question_is_not_altered(tiny_qwen3):
    _, tok = tiny_qwen3
    weird = "Q: 2 {x} \\boxed{y}\n  choice: a  b"
    assert weird in render(tok, weird, "qwen3", "immediate")
