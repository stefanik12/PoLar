"""The stored outputs (dynroute/bank.py) and how they were exported (dynroute/bank_export.py).

Raw output directories are recreated in a temporary folder in the formats the experiment scripts wrote
(results.shard*.jsonl rows, one <subject>.json per search) and run through the exporter and the loaders."""
import gzip
import json

import pytest

from dynroute import bank, bank_export


def write_shards(d, rows_per_shard):
    d.mkdir(parents=True)
    for i, rows in enumerate(rows_per_shard):
        (d / f"results.shard{i}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows) + "\n")


def test_export_keeps_only_the_fields_the_tables_read(tmp_path):
    raw = tmp_path / "raw" / "lm8_mmlu_direct"
    write_shards(raw, [[{"id": "a-test0", "answer": "Mars", "gt": "Mars", "correct": True, "ans_conf": .9,
                         "resp": "long text", "n_exec": 32, "mode": "immediate"}]])
    out = tmp_path / "bank"
    out.mkdir()
    assert bank_export.export("lm8_mmlu_direct", str(raw), str(out)) == 1
    row = json.loads(gzip.open(out / "lm8_mmlu_direct.jsonl.gz", "rt").readline())
    assert row == {"id": "a-test0", "answer": "Mars", "gt": "Mars", "correct": True, "ans_conf": .9}


def test_export_keeps_the_last_row_of_a_query_across_shards(tmp_path):
    """Resumed runs can write a query twice; like every original scorer, the later row wins."""
    raw = tmp_path / "arm"
    write_shards(raw, [[{"id": "a-test0", "answer": "old"}], [{"id": "a-test0", "answer": "new"}]])
    (tmp_path / "bank").mkdir()
    assert bank_export.export("arm", str(raw), str(tmp_path / "bank")) == 1
    assert json.loads(gzip.open(tmp_path / "bank" / "arm.jsonl.gz", "rt").readline())["answer"] == "new"


def test_export_keeps_every_candidate_of_the_polar_predictor(tmp_path):
    """PoLar arms hold 5 decoded candidates per query (cand_rank 0-4); all are kept, keyed by (id, rank)."""
    raw = tmp_path / "polararm"
    write_shards(raw, [[{"id": "a-test0", "cand_rank": k, "answer": str(k)} for k in range(5)]])
    (tmp_path / "bank").mkdir()
    assert bank_export.export("polararm", str(raw), str(tmp_path / "bank")) == 5


def test_export_of_a_search_keeps_the_top_programs_with_their_fitness(tmp_path):
    raw = tmp_path / "lm8_mcts"
    raw.mkdir()
    top = [{"path": [0, 1, 1], "reward": .7, "n_repeat": 1, "p_gold_items": [.6, .8], "answer": "", "len": 3}]
    (raw / "anatomy.json").write_text(json.dumps({"task": "anatomy", "n_evals": 300, "top": top, "full_reward": .5}))
    (tmp_path / "bank").mkdir()
    assert bank_export.export("lm8_mcts", str(raw), str(tmp_path / "bank")) == 1
    saved = json.load(gzip.open(tmp_path / "bank" / "lm8_mcts.json.gz", "rt"))
    assert saved == {"anatomy": {"full_reward": .5, "top": [{"path": [0, 1, 1], "reward": .7, "n_repeat": 1,
                                                                "p_gold_items": [.6, .8]}]}}


def test_export_of_a_missing_directory_exports_nothing(tmp_path):
    assert bank_export.export("nothing", str(tmp_path / "missing"), str(tmp_path)) == 0


def test_sources_cover_every_table_input():
    """Every arm/search name the table scripts read is listed in the provenance record."""
    src = bank_export.sources()
    for name in ["ds7b_mmlu_direct_c", "q35_mmlu_ppsearch2", "min3_mcts_redo", "bagarm_q3_m14", "oobev_ds_m0",
                 "mskarm_gm31", "fs_polararm_gm26", "polararm_lm8", "ol_s1a_cand_k9", "bagarm_ol_rlvr_m14",
                 "smollm3_s50_mcts", "apertus_final_direct"]:
        assert name in src, name


# ---- loaders -----------------------------------------------------------------------------------------------------

def put(bank_dir, name, rows):
    with gzip.open(bank_dir / f"{name}.jsonl.gz", "wt") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)


def test_arm_is_keyed_by_query_id_and_can_filter_rows(bank_dir):
    put(bank_dir, "polar", [{"id": "a-test0", "cand_rank": k, "answer": str(k)} for k in range(3)])
    assert bank.arm("polar", keep=lambda r: r["cand_rank"] == 0)["a-test0"]["answer"] == "0"
    assert len(bank.rows("polar")) == 3


def test_missing_items_load_empty(bank_dir):
    assert bank.arm("nope") == {} and bank.searches("nope") == {} and not bank.exists("nope")


def test_held_pair_weights_average_the_two_held_out_demonstrations(bank_dir):
    """Bagging member m is weighted by its mean gold probability on its held-out pair PAIRS[m] only."""
    rows = [{"id": f"anatomy-fit{i}-ord0", "p_gold": i / 10} for i in range(10)]
    put(bank_dir, "oobev_x_m0", rows)
    put(bank_dir, "oobev_x_m1", rows)
    w = bank.held_pair_weights("oobev_x_m{m}", [(0, 1), (4, 9)])
    assert w["anatomy"][0] == pytest.approx(.05) and w["anatomy"][1] == pytest.approx(.65)


@pytest.mark.skipif(not bank.exists("lm8_mmlu_direct"), reason="needs the full bank")
def test_the_real_bank_has_the_mmlu_bed_and_complete_main_arms():
    test = bank.rows("mmlu_test")
    assert len(test) == 980 and len({r["pid"] for r in test}) == 49
    assert len(bank.rows("mmlu_fit")) == 490
    for name in ["ds7b_mmlu_direct_c", "lm8_mmlu_cot10k", "gm31_cand_k0"]:
        assert len(bank.arm(name)) == 980, name
