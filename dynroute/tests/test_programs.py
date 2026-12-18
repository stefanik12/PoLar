"""Programs of layers (dynroute/programs.py): building, describing and executing them.

The executor is checked against the per-family patches in llm_depth_router/patches (the code that produced
the paper's numbers): both must give bit-identical logits for the same program."""
import pytest

from dynroute.programs import build, describe, identity

D = 12


# ---- building and describing programs (pure Python) ---------------------------------------------------------

def test_no_actions_is_the_standard_pass():
    assert build(D, []) == identity(D) == list(range(12))


def test_skip_removes_the_block():
    assert build(D, [("skip", 2, 1)]) == [0, 1, 3, 4, 5, 6, 7, 8, 9, 10, 11]
    assert build(D, [("skip", 3, 3)]) == [0, 1, 2, 6, 7, 8, 9, 10, 11]


def test_cycle_runs_the_block_once_more_right_after_itself():
    """Figure 1 of the paper: cycle [4,6] with one extra pass."""
    assert build(D, [("rep", 4, 3, 1)]) == [0, 1, 2, 3, 4, 5, 6, 4, 5, 6, 7, 8, 9, 10, 11]


def test_cycle_with_two_extra_passes_runs_the_block_three_times():
    assert build(D, [("rep", 8, 2, 2)]).count(8) == 3


def test_skip_and_cycle_combine_left_to_right():
    """Figure 1: skip {2}, cycle [8,9]."""
    assert build(D, [("skip", 2, 1), ("rep", 8, 2, 1)]) == [0, 1, 3, 4, 5, 6, 7, 8, 9, 8, 9, 10, 11]


@pytest.mark.parametrize("actions, text", [
    ([], "standard pass"),
    ([("skip", 2, 1)], "skip {2}"),
    ([("rep", 4, 3, 1)], "cycle [4,6] x1"),
    ([("rep", 0, 1, 2)], "cycle [0,0] x2"),
    ([("skip", 2, 1), ("rep", 8, 2, 1)], "skip {2}, cycle [8,9] x1"),
])
def test_describe_names_skips_and_cycles(actions, text):
    assert describe(build(D, actions), D) == text


# ---- execution (tiny random models of several families, CPU) ------------------------------------------------

def run(model, ids, path=None):
    import torch
    from dynroute.programs import run_program
    with torch.no_grad():
        if path is None:
            return model(input_ids=ids, use_cache=False).logits[0, -1]
        with run_program(model, path):
            return model(input_ids=ids, use_cache=False).logits[0, -1]


def ids_for(tok):
    return tok("The final answer is \\boxed{", return_tensors="pt").input_ids


def test_standard_pass_under_run_program_equals_the_stock_forward(family_model):
    import torch
    fam, model, tok = family_model
    ids = ids_for(tok)
    assert torch.equal(run(model, ids), run(model, ids, identity(model.config.num_hidden_layers)))


@pytest.mark.parametrize("actions", [[("skip", 1, 2)], [("rep", 2, 2, 1)], [("rep", 0, 1, 2), ("skip", 4, 1)]])
def test_program_output_differs_from_the_standard_pass(family_model, actions):
    """Sanity: skipping or repeating layers actually changes the computation."""
    import torch
    fam, model, tok = family_model
    ids = ids_for(tok)
    assert not torch.allclose(run(model, ids), run(model, ids, build(model.config.num_hidden_layers, actions)))


def test_run_program_restores_the_model_afterwards(family_model):
    """After the context (also after an exception inside it) the model runs its standard pass again."""
    import torch
    from dynroute.programs import run_program, decoder_stack
    fam, model, tok = family_model
    ids, D_ = ids_for(tok), model.config.num_hidden_layers
    before = run(model, ids)
    with pytest.raises(RuntimeError):
        with run_program(model, build(D_, [("rep", 1, 3, 2)])):
            raise RuntimeError("interrupted")
    assert len(decoder_stack(model).layers) == D_ and model.config.num_hidden_layers == D_
    assert torch.equal(before, run(model, ids))


def test_layer_types_follow_the_layer_wherever_it_runs(family_model):
    """Hybrid stacks: a repeated layer keeps its own attention type (config.layer_types is remapped)."""
    from dynroute.programs import run_program, decoder_stack
    fam, model, tok = family_model
    cfg = decoder_stack(model).config
    if getattr(cfg, "layer_types", None) is None:
        pytest.skip("family without per-layer types")
    path = build(cfg.num_hidden_layers, [("rep", 1, 2, 1)])
    original = list(cfg.layer_types)
    with run_program(model, path):
        assert cfg.layer_types == [original[i] for i in path]
    assert cfg.layer_types == original


def test_program_referencing_a_missing_layer_is_rejected(family_model):
    from dynroute.programs import run_program
    fam, model, tok = family_model
    with pytest.raises(AssertionError):
        with run_program(model, [0, model.config.num_hidden_layers]):
            pass


@pytest.mark.parametrize("actions", [[], [("skip", 2, 1)], [("rep", 1, 2, 1)], [("rep", 0, 1, 2), ("skip", 4, 2)]])
def test_run_program_matches_the_original_patches(family_model, actions):
    """Bit-identical to llm_depth_router (the per-family forward patches every paper number was computed with).
    The patch replaces the decoder class's forward; it is installed for this test only and then removed."""
    import torch
    from dynroute.programs import decoder_stack
    llm_model = pytest.importorskip("llm_depth_router.model")
    fam, model, tok = family_model
    ids, path = ids_for(tok), build(model.config.num_hidden_layers, actions)
    new = run(model, ids, path)
    cls = type(decoder_stack(model))
    stock = cls.forward
    try:
        llm_model.apply_ulysses_patch(TOKENIZER_NAME[fam])
        llm_model.setup_custom_path(model, path)
        old = run(model, ids)
    finally:
        cls.forward = stock
        decoder_stack(model).custom_path = None
    assert torch.equal(new, old)


TOKENIZER_NAME = {"qwen2": "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B", "llama": "meta-llama/Llama-3.1-8B-Instruct",
                  "qwen3": "Qwen/Qwen3-8B"}


@pytest.mark.parametrize("actions", [[("skip", 2, 2)], [("rep", 1, 3, 1)], [("skip", 0, 1), ("rep", 3, 2, 2)]])
def test_run_program_equals_a_physically_rebuilt_model(family_model, actions):
    """Independent reference in the style of mergekit's 'passthrough' merges: build a NEW model whose layer
    list is deep copies of the original layers in program order (duplicated blocks = cycles, missing = skips),
    with a config of that many layers, and run its own unmodified forward. Logits must match run_program's."""
    import copy
    from transformers import AutoModelForCausalLM
    from dynroute.programs import decoder_stack
    fam, model, tok = family_model
    D = model.config.num_hidden_layers
    path = build(D, actions)
    cfg = copy.deepcopy(model.config)
    cfg.num_hidden_layers = len(path)
    if getattr(cfg, "layer_types", None):
        cfg.layer_types = [model.config.layer_types[i] for i in path]
    rebuilt = AutoModelForCausalLM.from_config(cfg, dtype=next(model.parameters()).dtype).eval()
    src, dst = decoder_stack(model), decoder_stack(rebuilt)
    dst.embed_tokens.load_state_dict(src.embed_tokens.state_dict())
    dst.norm.load_state_dict(src.norm.state_dict())
    rebuilt.lm_head.load_state_dict(model.lm_head.state_dict())
    for j, i in enumerate(path):
        dst.layers[j].load_state_dict(src.layers[i].state_dict())
    ids = ids_for(tok)
    assert torch_allclose(run(model, ids, path), run(rebuilt, ids))


def torch_allclose(a, b):
    import torch
    return torch.allclose(a, b, atol=1e-5, rtol=1e-5)
