"""Prompts and answer scaffolds (paper §3.1, Appendix A-B).

Every query is the question text (for MMLU: the 10 demonstrations of the subject as Q/A blocks, then the test
question with its "choice:" lines; see data/mmlu_test.jsonl) followed by an instruction, rendered with the
model's chat template. Two modes:

  immediate  "Give the final answer directly." + pre-filled answer scaffold "The final answer is \\boxed{",
             so the model's next tokens ARE the answer (Direct, Program, and the fitness of Eq. 1).
  cot        "Please reason step by step, ..." with thinking enabled; after the chain the same scaffold is
             appended to force a committed answer if the chain did not produce one (CoT arm).

A scaffold per family closes its reasoning block where the template leaves it open:
  prefill    text appended after the generation prompt in immediate mode
  force      text appended after a chain of thought to read the answer at the answer position
  imm_kw / cot_kw   extra chat-template arguments (thinking off / on)
"""
ANSWER = "The final answer is \\boxed{"
IMMEDIATE = "Give the final answer directly."
REASON = "Please reason step by step, and put your final answer within \\boxed{}."

SCAFFOLDS = {
    # DeepSeek-R1-Distill: the template opens <think>; close it, then the answer scaffold
    "r1":         dict(prefill="</think>\n\n" + ANSWER, force="\n</think>\n\n" + ANSWER, imm_kw={}, cot_kw={}),
    "qwen3":      dict(prefill=ANSWER, force="\n</think>\n\n" + ANSWER,
                       imm_kw={"enable_thinking": False}, cot_kw={"enable_thinking": True}),
    "smollm3":    dict(prefill=ANSWER, force="\n</think>\n\n" + ANSWER,
                       imm_kw={"enable_thinking": False}, cot_kw={"enable_thinking": True}),
    "gemma4":     dict(prefill=ANSWER, force="\n<channel|>\n\n" + ANSWER, imm_kw={}, cot_kw={"enable_thinking": True}),
    # Ministral-3-Reasoning with a system prompt (no thinking instructions injected); [/THINK] closes a chain
    "ministral3": dict(prefill=ANSWER, force="[/THINK]\n\n" + ANSWER, imm_kw={}, cot_kw={}),
    "plain":      dict(prefill=ANSWER, force="\n\n" + ANSWER, imm_kw={}, cot_kw={}),
    # base checkpoints without a chat template (trajectory ladders): plain-text few-shot continuation
    "raw":        dict(prefill=ANSWER, force="\n\n" + ANSWER, imm_kw={}, cot_kw={}, template=False),
}


def render(tok, question, scaffold, mode="immediate", system=None):
    """The exact prompt string of one query. mode: 'immediate' (ends in the answer scaffold) or 'cot'."""
    sc = SCAFFOLDS[scaffold]
    instr = question + "\n\n" + (IMMEDIATE if mode == "immediate" else REASON)
    if sc.get("template", True):
        msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": instr}]
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                       **(sc["imm_kw"] if mode == "immediate" else sc["cot_kw"]))
    else:
        text = ((system + "\n\n") if system else "") + instr + "\n\n"
    return text + sc["prefill"] if mode == "immediate" else text
