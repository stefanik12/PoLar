"""Programs of layers (paper §3.1, Appendix A).

A *program* is the sequence of layer indices the model executes, e.g. for a 12-layer model

    standard pass   [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]
    cycle [4,6]     [0, 1, 2, 3, 4, 5, 6, 4, 5, 6, 7, 8, 9, 10, 11]     (one extra pass over layers 4-6)
    skip {2}        [0, 1, 3, 4, 5, 6, 7, 8, 9, 10, 11]

Programs are built from three block actions applied left to right (the search's action space):
keep a layer, skip k layers, or repeat a block of k layers r extra times.

Execution: every HF decoder stack we use loops `for i, layer in enumerate(self.layers[:config.num_hidden_layers])`
and reads per-layer settings as `config.layer_types[i]`. `run_program` temporarily swaps in the program's
layer sequence (and the matching layer types), so the unmodified library forward executes the program.
A layer keeps its own attention type (sliding / full / linear) wherever it runs.

Non-identity programs must run WITHOUT a KV cache (`use_cache=False`): a repeated layer would otherwise write
its keys/values into the same cache slot twice. All program arms and all fitness evaluations do that.
"""
from contextlib import contextmanager

import torch


def identity(D):
    """The standard pass of a D-layer model: [0, 1, ..., D-1]."""
    return list(range(D))


def build(D, actions):
    """Program from block actions, e.g. build(12, [("rep", 4, 3, 1)]) -> cycle over layers 4-6 once more.
    actions: ("skip", start, k) or ("rep", start, k, r); unlisted layers are kept."""
    path, i, acts = [], 0, {a[1]: a for a in actions}         # acts: start layer -> its action
    while i < D:                                               # walk the layers bottom-up; i = next layer to place
        a = acts.get(i)
        if a and a[0] == "skip":
            i += a[2]                                          # leave out layers i .. i+k-1
        elif a and a[0] == "rep":
            path += list(range(i, i + a[2])) * (a[3] + 1)      # block i .. i+k-1, run 1 + r times in a row
            i += a[2]
        else:
            path.append(i)                                     # keep layer i once
            i += 1
    return path


def describe(path, D):
    """Human-readable form of a program, e.g. 'skip {2}, cycle [8,9] x1'."""
    parts, i, n = [], 0, len(path)
    skipped = sorted(set(range(D)) - set(path))                # layers that never run
    if skipped:
        parts.append("skip {" + ",".join(map(str, skipped)) + "}")
    while i < n:                               # a cycle = the block path[j:i] executed again right after itself
        for k in range(1, 5):                  # block sizes 1-4, the search's limit
            # the k layers just executed are consecutive layers and are executed again starting at position i
            if i >= k and path[i - k:i] == path[i:i + k] and path[i - k:i] == list(range(path[i - k], path[i - k] + k)):
                r = 0
                while path[i + r * k:i + (r + 1) * k] == path[i - k:i]:   # count the extra passes
                    r += 1
                parts.append(f"cycle [{path[i - k]},{path[i - 1]}] x{r}")
                i += r * k                                     # continue after the last repetition
                break
        else:
            i += 1                                             # no cycle starts here
    return ", ".join(parts) or "standard pass"


def decoder_stack(model):
    """The module that owns the decoder layers (works for plain and multimodal wrappers)."""
    # the first submodule holding both `layers` and `embed_tokens`, e.g. model.model or model.model.language_model
    return next(m for m in model.modules() if hasattr(m, "layers") and hasattr(m, "embed_tokens"))


@contextmanager
def run_program(model, path):
    """Execute `path` instead of the standard layer order inside this context."""
    stack = decoder_stack(model)
    cfg, layers = stack.config, stack.layers                   # keep the originals to restore them
    D, types = cfg.num_hidden_layers, getattr(cfg, "layer_types", None)   # layer_types: e.g. sliding/full per layer
    assert max(path) < D, f"program uses layer {max(path)} but the model has {D} layers"
    stack.layers = torch.nn.ModuleList([layers[i] for i in path])   # the same layer objects (shared weights), in program order
    cfg.num_hidden_layers = len(path)                          # the forward loops over layers[:num_hidden_layers]
    if types is not None:
        cfg.layer_types = [types[i] for i in path]             # each executed layer keeps its own attention type
    try:
        yield
    finally:                                                   # restore even if the forward raised
        stack.layers, cfg.num_hidden_layers = layers, D
        if types is not None:
            cfg.layer_types = types


def n_layers(model):
    """Number of decoder layers D of the model (as currently configured)."""
    return decoder_stack(model).config.num_hidden_layers
