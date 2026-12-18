"""The experiment runner (dynroute/mmlu.py) and the model registry (dynroute/models.py).

The runner is exercised end to end on a tiny random Qwen3 model with a two-subject toy bed: a short search,
the arms and the evidence pass, plus the naming of output directories that the table scripts rely on."""
import gzip
import json

import pytest

from dynroute import mmlu, models
from dynroute.programs import identity


# ---- registry ----------------------------------------------------------------------------------------------------

def test_every_main_model_has_a_known_scaffold_and_sampling():
    from dynroute.prompts import SCAFFOLDS
    for key, cfg in models.MODELS.items():
        assert cfg["scaffold"] in SCAFFOLDS, key
        assert 0 < cfg["sampling"]["temperature"] <= 1 and 0 < cfg["sampling"]["top_p"] <= 1, key


def test_cot_settings_as_run():
    """Qwen3/Qwen3.5 sample their CoT with the thinking-mode card; Ministral's CoT had no system prompt."""
    assert models.MODELS["q3"]["cot_sampling"]["temperature"] == .6
    assert models.MODELS["q35"]["cot_sampling"]["temperature"] == 1.0
    assert models.MODELS["min3"]["system"] and models.MODELS["min3"]["cot_system"] is None


def test_ladder_rungs_resolve_to_local_checkpoints_and_scaffolds(monkeypatch):
    monkeypatch.setattr(models, "CKPTS", "/ckpts")
    assert models.config("ol_base")["hf"] == "/ckpts/olmo3_ol_base"
    assert models.config("ol_base")["scaffold"] == "raw" and models.config("ol_sft")["scaffold"] == "plain"
    assert models.config("smollm3_final")["scaffold"] == "smollm3"
    assert models.config("lm8") is models.MODELS["lm8"]


@pytest.mark.parametrize("key", ["ds", "lm8", "q3"])
def test_registered_depth_matches_the_checkpoint_config(key):
    from transformers import AutoConfig
    try:
        cfg = AutoConfig.from_pretrained(models.MODELS[key]["hf"])
    except OSError:
        pytest.skip("config not cached")
    assert (getattr(cfg, "text_config", None) or cfg).num_hidden_layers == models.MODELS[key]["layers"]


def test_moe_expert_chunking_does_not_change_outputs():
    """Gemma-4 MoE memory workaround: running experts over token chunks equals running them at once."""
    import torch

    class Gemma4TextExperts(torch.nn.Module):
        def forward(self, h, idx):
            return h * 2 + idx[:, None]
    m = torch.nn.Sequential(Gemma4TextExperts())
    h, idx = torch.randn(10, 3), torch.arange(10.)
    ref = m[0](h, idx)
    models.chunk_moe_experts(m, chunk=3)
    assert torch.equal(m[0](h, idx), ref)


# ---- output naming -----------------------------------------------------------------------------------------------

@pytest.mark.parametrize("step, which, name", [
    ("search", None, "k_mcts"), ("search", "3", "bag_k_m3"),
    ("arm", "direct", "k_direct"), ("arm", "cot", "k_cot"), ("arm", "cand:4", "k_cand_k4"), ("arm", "bag:2", "bagarm_k_m2"),
    ("evidence", "ident", "k_idev"), ("evidence", "cand:0", "k_ev_k0"), ("evidence", "bag:7", "oobev_k_m7"),
])
def test_output_directories_are_named_like_the_stored_ones(step, which, name):
    assert mmlu.out_name("k", step, which) == name


# ---- end to end on a tiny model --------------------------------------------------------------------------------------

@pytest.fixture
def toy_bed(bank_dir):
    """Two subjects x 10 demonstrations (fit) + 2 test questions, in the bed's format."""
    fit, test = [], []
    for s, gold in (("astro", "Mars"), ("geo", "Paris")):
        for i in range(10):
            fit.append({"id": f"{s}-fit{i}-ord0", "pid": s, "question": f"Q: {s} {i}?\n  choice: {gold}\n  choice: X",
                        "answer": gold})
        for i in range(2):
            test.append({"id": f"{s}-test{i}-ord0", "pid": s, "question": f"Q: {s} test {i}?", "answer": gold})
    for name, rows in (("mmlu_fit", fit), ("mmlu_test", test)):
        with gzip.open(bank_dir / f"{name}.jsonl.gz", "wt") as f:
            f.writelines(json.dumps(r) + "\n" for r in rows)
    return bank_dir


def tiny_cfg(model):
    return dict(layers=model.config.num_hidden_layers, scaffold="qwen3", sampling=dict(temperature=.7, top_p=.8))


def test_items_select_a_subject(toy_bed):
    assert len(mmlu.items("fit")) == 20 and {r["pid"] for r in mmlu.items("fit", "geo")} == {"geo"}


def test_search_returns_the_top_ten_with_per_demonstration_fitness(toy_bed, tiny_qwen3):
    model, tok = tiny_qwen3
    rec = mmlu.search(model, tok, tiny_cfg(model), "astro", rollouts=12)
    assert rec["task"] == "astro" and rec["n_evals"] == 12 and len(rec["top"]) == 10
    assert all(len(t["p_gold_items"]) == 10 for t in rec["top"])
    assert rec["top"][0]["reward"] >= rec["full_reward"]


def test_bagging_member_fits_on_the_eight_demonstrations_outside_its_pair(toy_bed, tiny_qwen3):
    model, tok = tiny_qwen3
    rec = mmlu.search(model, tok, tiny_cfg(model), "astro", member=0, rollouts=4)
    assert all(len(t["p_gold_items"]) == 8 for t in rec["top"])


def test_program_of_reads_the_kth_program_of_the_stored_search(tmp_path, monkeypatch):
    monkeypatch.setattr(mmlu, "RUNS", str(tmp_path))
    (tmp_path / "k_mcts").mkdir()
    (tmp_path / "k_mcts" / "astro.json").write_text(json.dumps({"top": [{"path": [0, 1]}, {"path": [0, 0, 1]}]}))
    assert mmlu.program_of("k", "cand:1", "astro", 2) == [0, 0, 1]
    assert mmlu.program_of("k", "direct", "astro", 2) == identity(2)


def test_answer_and_evidence_rows_have_the_fields_the_tables_read(toy_bed, tiny_qwen3):
    model, tok = tiny_qwen3
    cfg = tiny_cfg(model)
    it = mmlu.items("test")[0]
    r = mmlu.answer_row(model, tok, cfg, it, identity(cfg["layers"]), "immediate")
    assert {"id", "answer", "gt", "correct", "ans_conf", "program"} <= set(r) and r["gt"] == "Mars"
    e = mmlu.evidence_row(model, tok, cfg, mmlu.items("fit")[0], identity(cfg["layers"]))
    assert 0 < e["p_gold"] < 1 and isinstance(e["greedy_match"], bool)
