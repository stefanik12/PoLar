"""Fresh-port identity check: patched LlamaModel forward must match stock logits."""
import json, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
M = "meta-llama/Llama-3.1-8B-Instruct"
tok = AutoTokenizer.from_pretrained(M)
row = json.loads(open("data/mmlu_test.jsonl").readline())
msgs = [{"role": "user", "content": row["question"] + "\n\nGive the final answer directly."}]
text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True) + "The final answer is \\boxed{"
ids = tok(text, return_tensors="pt").input_ids.cuda()
stock = AutoModelForCausalLM.from_pretrained(M, torch_dtype="auto").cuda().eval()
with torch.no_grad():
    ls = stock(input_ids=ids, use_cache=False).logits[0, -1].float().cpu()
del stock; torch.cuda.empty_cache()
from llm_depth_router.model import get_model, setup_custom_path
m = get_model(M, device="cuda").eval()
setup_custom_path(m, list(range(32)))
with torch.no_grad():
    lp = m(input_ids=ids, use_cache=False).logits[0, -1].float().cpu()
d = (ls - lp).abs().max().item()
print(f"identity max|dlogit| vs stock = {d:.2e}")
assert d < 1e-2, "patched identity diverges from stock"
setup_custom_path(m, list(range(32)) + list(range(28, 32)))
with torch.no_grad():
    m.generate(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=5,
               do_sample=False, use_cache=False, pad_token_id=tok.pad_token_id)
print("loop path OK\nLM8_PATCH_OK")
