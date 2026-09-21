"""Dr.LLM (arXiv:2510.12773) baseline -- shared components.

Per-layer routers over a frozen LLM: for each decoder layer l an MLP reads a
windowed mean-pool of the incoming hidden states H^(l-1) and decides
skip(0) / execute(1) / repeat(2).  Router architecture, pooling, focal loss and
class-weighting follow the official release (github.com/parameterlab/dr-llm,
models/modeling_qwen3.py) verbatim; the EXECUTION side rides PoLar's
custom-path patches instead of their modeling files.

Booby traps in the released code that this implementation intentionally does
NOT reproduce (documented in docs/baselines/README.md):
  * qwen2 ``router_penalty=0.5`` -- their ``continuous_router_decision``
    interpolation is a no-op at p=0.5; we use PLAIN ARGMAX over the
    window-averaged logits.
  * llama modeling file reads an uninitialized penalty attribute.
  * per-step re-decision at decode -- their generate() re-routes on every new
    token.  Our eval decides ONCE on the prompt prefill (single-pass routing)
    and freezes the realized path for the whole generation.

Execution driver (`LayerRouterDriver`): instead of re-implementing each model
family's mask/rope machinery, the driver installs a shim on every decoder
layer's instance ``forward`` and runs the model's OWN custom-path forward
patch with the identity path -- the patch then calls each layer exactly once
in original order, and the shim executes it 0/1/2 times (teacher-forced counts
or router argmax) and optionally captures the pooled features of the layer's
input.  This inherits the per-family machinery (gemma4 per-layer inputs and
dual rope, qwen3.5 hybrid masks, ...) verified by the identity-equivalence
smokes.  Requirements: batch size 1 and ``use_cache=False`` forwards.
"""
import math
import re
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn

NUM_WINDOWS = 8
ROUTER_HIDDEN = 128
NUM_DECISIONS = 3  # 0 = skip, 1 = execute, 2 = repeat

# tuple-returning decoder layers; the shim's pass-through-on-skip would silently
# index a tensor instead of a tuple downstream -- refuse rather than corrupt.
_UNSUPPORTED_WRAP = {"qwen2_moe"}


# ---------------------------------------------------------------------------
# labels <-> paths (their train.py conversion:
#   layer_decisions = [layer_config.count(idx) for idx in range(L)])
# ---------------------------------------------------------------------------

def path_to_labels(path: Sequence[int], num_layers: int,
                   max_count: int = 2) -> Tuple[List[int], int]:
    """Per-layer execution counts of an (order-preserving) MCTS path.

    Returns (labels, n_clamped).  Their action space (repeat single entries,
    count<=1 per action) can stack repeats on one layer across tree depth, so a
    count>2 is legal in the search but unrepresentable in the 3-class head;
    their train.py would emit an out-of-range class.  We clamp to ``max_count``
    and report how many layers were clamped.
    """
    counts = [0] * num_layers
    for i in path:
        counts[int(i)] += 1
    n_clamped = sum(1 for c in counts if c > max_count)
    return [min(c, max_count) for c in counts], n_clamped


def labels_to_path(labels: Sequence[int]) -> List[int]:
    """Realized execution path of a per-layer decision vector."""
    out: List[int] = []
    for i, c in enumerate(labels):
        out.extend([i] * int(c))
    return out


# ---------------------------------------------------------------------------
# router architecture (verbatim: models/modeling_*.py RouterBlock + init_routers)
# ---------------------------------------------------------------------------

class RouterBlock(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = ROUTER_HIDDEN,
                 output_dim: int = NUM_DECISIONS):
        super().__init__()
        self.linear1 = nn.Linear(input_dim, hidden_dim)
        self.act = nn.GELU(approximate="tanh")
        self.linear2 = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        x = self.linear1(x)
        x = self.act(x)
        x = self.linear2(x)
        return x


def init_routers(routers: nn.ModuleList) -> None:
    for router in routers:
        nn.init.xavier_uniform_(router.linear1.weight)
        nn.init.zeros_(router.linear1.bias)
        nn.init.xavier_uniform_(router.linear2.weight)
        nn.init.zeros_(router.linear2.bias)


def make_routers(num_layers: int, hidden_size: int) -> nn.ModuleList:
    routers = nn.ModuleList([RouterBlock(hidden_size) for _ in range(num_layers)])
    init_routers(routers)
    return routers


# ---------------------------------------------------------------------------
# windowed mean pooling (verbatim semantics of their routing forward)
# ---------------------------------------------------------------------------

def window_pool(h: torch.Tensor, num_windows: int = NUM_WINDOWS,
                pad_to: Optional[int] = None) -> torch.Tensor:
    """(T, d) token states -> (W, d) window means, their exact recipe.

    W = min(num_windows, T); window_size = T // W; the first W*window_size
    tokens are used (their truncation).  ``pad_to`` repeats the last window so
    short sequences still yield a fixed-shape feature block (T < 8 never
    happens on real prompts; the pad keeps degenerate smokes shape-stable).
    """
    T = h.shape[0]
    W = min(int(num_windows), T)
    ws = T // W
    wm = h[: W * ws].reshape(W, ws, -1).mean(dim=1)
    if pad_to is not None and W < pad_to:
        wm = torch.cat([wm, wm[-1:].expand(pad_to - W, -1)], dim=0)
    return wm


def router_logits_for_windows(router: nn.Module, windows: torch.Tensor) -> torch.Tensor:
    """Per-window router logits averaged over windows -> (3,).

    Equals their loop (logits per window, stack, mean) since the MLP acts
    row-wise.
    """
    return router(windows).mean(dim=0)


# ---------------------------------------------------------------------------
# focal loss + effective-number class weights (verbatim: modeling_qwen3.py)
# ---------------------------------------------------------------------------

def focal_loss(logits: torch.Tensor, target: torch.Tensor,
               alpha: Optional[torch.Tensor] = None, gamma: float = 2.0,
               eps: float = 1e-8) -> torch.Tensor:
    logp = nn.functional.log_softmax(logits, dim=-1)
    p = logp.exp()
    pt = p[torch.arange(target.numel(), device=target.device), target]
    logpt = logp[torch.arange(target.numel(), device=target.device), target]
    if alpha is not None:
        at = alpha[target]
        loss = -at * (1 - pt) ** gamma * logpt
    else:
        loss = -(1 - pt) ** gamma * logpt
    return loss.mean()


def effective_number_weights(class_counts: Sequence[int],
                             beta: float = 0.999) -> torch.Tensor:
    """Class-balanced weights (Cui et al.), their formula, from OUR counts.

    Their release hardcodes n_c = (4399, 120956, 1457); per the frozen spec the
    counts must be recomputed per model from its own labels.  Zero counts are
    clamped to 1 (a class their MCTS never produced would otherwise yield an
    infinite weight).
    """
    counts = torch.tensor([max(1, int(c)) for c in class_counts], dtype=torch.float32)
    eff_num = (1 - beta ** counts) / (1 - beta)
    class_w = 1.0 / eff_num
    class_w = class_w / class_w.sum() * len(class_w)
    return class_w


# ---------------------------------------------------------------------------
# execution driver: teacher-forced / routed layer loop on top of our patches
# ---------------------------------------------------------------------------

def resolve_text_stack(model):
    from llm_depth_router.model import _resolve_text_stack
    return _resolve_text_stack(model)


class LayerRouterDriver:
    """Context manager that turns the identity-path forward into a Dr.LLM pass.

    mode="forced": each layer l executes exactly counts[l] in {0,1,2} times.
    mode="routed": each layer l pools its input into NUM_WINDOWS window means,
      runs routers[l], averages logits over windows, ARGMAX -> executes that
      many times; decisions/logits are recorded on the driver.
    capture=True: additionally stores the pooled (NUM_WINDOWS, d) fp16 feature
      block of every layer's INPUT H^(l-1) -- captured for ALL layers,
      including ones that then execute 0 or 2 times.

    Use with ONE forward per ``with`` block, batch size 1, use_cache=False.
    """

    def __init__(self, model, mode: str, counts: Optional[Sequence[int]] = None,
                 routers: Optional[nn.ModuleList] = None, capture: bool = False,
                 num_windows: int = NUM_WINDOWS):
        if mode not in ("forced", "routed"):
            raise ValueError(f"unknown driver mode {mode!r}")
        self.model = model
        self.mode = mode
        self.capture = bool(capture)
        self.num_windows = int(num_windows)
        self.stack = resolve_text_stack(model)
        mt = str(getattr(self.stack.config, "model_type", ""))
        if mt in _UNSUPPORTED_WRAP:
            raise NotImplementedError(
                f"model_type {mt!r} returns tuples from decoder layers; the "
                "Dr.LLM shim only supports tensor-returning layer stacks")
        self.layers = list(self.stack.layers)
        self.L = len(self.layers)
        if mode == "forced":
            if counts is None or len(counts) != self.L:
                raise ValueError(f"forced mode needs {self.L} per-layer counts")
            self.counts = [int(c) for c in counts]
        else:
            if routers is None or len(routers) != self.L:
                raise ValueError(f"routed mode needs {self.L} routers")
            self.routers = routers
        self._saved_forwards = None
        self.reset()

    def reset(self):
        self.decisions: List[Optional[int]] = [None] * self.L
        self.logits: List[Optional[List[float]]] = [None] * self.L
        self.features: List[Optional[torch.Tensor]] = [None] * self.L

    def _make_shim(self, l_idx: int, orig):
        driver = self

        def fwd(hidden_states, *args, **kwargs):
            if hidden_states.shape[0] != 1:
                raise ValueError("Dr.LLM driver requires batch size 1")
            h = hidden_states[0]
            wm = None
            if driver.capture or driver.mode == "routed":
                wm = window_pool(h, driver.num_windows, pad_to=driver.num_windows)
            if driver.capture:
                driver.features[l_idx] = wm.detach().to(torch.float16).cpu()
            if driver.mode == "forced":
                n = driver.counts[l_idx]
            else:
                router = driver.routers[l_idx]
                rdev = next(router.parameters()).device
                rdt = next(router.parameters()).dtype
                logits = router_logits_for_windows(
                    router, wm.detach().to(device=rdev, dtype=rdt))
                n = int(torch.argmax(logits).item())  # plain argmax, no penalty
                driver.decisions[l_idx] = n
                driver.logits[l_idx] = [float(x) for x in logits]
            out = hidden_states
            for _ in range(n):
                out = orig(out, *args, **kwargs)
                if isinstance(out, tuple):
                    raise NotImplementedError(
                        "tuple-returning decoder layer under Dr.LLM shim")
            return out

        return fwd

    def __enter__(self):
        from llm_depth_router.model import setup_custom_path
        setup_custom_path(self.model, list(range(self.L)))  # identity order
        self.reset()
        self._saved_forwards = []
        for l_idx, layer in enumerate(self.layers):
            orig = layer.forward
            self._saved_forwards.append(orig)
            layer.forward = self._make_shim(l_idx, orig)
        return self

    def __exit__(self, exc_type, exc, tb):
        if self._saved_forwards is not None:
            for layer, orig in zip(self.layers, self._saved_forwards):
                layer.forward = orig
            self._saved_forwards = None
        return False

    def feature_block(self) -> torch.Tensor:
        """(L, NUM_WINDOWS, d) fp16 tensor of the captured features."""
        if any(f is None for f in self.features):
            missing = [i for i, f in enumerate(self.features) if f is None]
            raise RuntimeError(f"no features captured for layers {missing}")
        return torch.stack([f for f in self.features], dim=0)


# ---------------------------------------------------------------------------
# rewards (their data_generation.py evaluate_path scoring, mathruler-optional)
# ---------------------------------------------------------------------------

# their regex, verbatim (the released code's dead `or pred_answer.group(2)`
# fallback references a group that does not exist and can never be evaluated
# when the match succeeds; dropped).
ARC_ANSWER_RE = re.compile(r"^(?:Answer:\s*)?([A-Da-d])\.?$")


def arc_letter_reward(raw_response: str, correct_answer: str) -> float:
    m = ARC_ANSWER_RE.match(raw_response.strip())
    if not m:
        return 0.0
    response = m.group(1).strip()[0]
    return float(str(correct_answer).lower().strip()[0] == response.lower())


def extract_boxed_content(text: str) -> str:
    """mathruler.grader.extract_boxed_content equivalent.

    Last balanced ``\\boxed{...}`` span; returns the literal string "None"
    when absent (mathruler's convention -- grading "None" against any gt is
    False).  Prefers the installed mathruler when available.
    """
    try:
        from mathruler.grader import extract_boxed_content as _ex
        return _ex(text)
    except ImportError:
        pass
    i = text.rfind("\\boxed{")
    while i != -1:
        depth, buf = 1, []
        for ch in text[i + 7:]:
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return "".join(buf)
            buf.append(ch)
        i = text.rfind("\\boxed{", 0, i)
    return "None"


_GRADE_EV = None


def _grade_worker(pred: str, gt: str) -> bool:
    """dart_math equivalence check; runs inside a Pebble worker (killable)."""
    global _GRADE_EV
    if _GRADE_EV is None:
        from dart_math.eval import EvaluatorMath
        _GRADE_EV = EvaluatorMath(strict_extract=False,
                                  use_orig_eq_for_olympiadbench=False)
    try:
        return bool(_GRADE_EV.eq(str(gt), str(pred)))
    except Exception:
        return False


class MathGrader:
    """grade_answer(pred, gt) with mathruler if installed, else dart_math.

    The dart_math fallback runs in a Pebble worker with a hard timeout:
    degenerate-route responses can livelock sympy at C level (the
    generate_mcts.py AnswerChecker lesson), and a killed check just scores
    incorrect.  Falls back to an in-process call when Pebble is unavailable.
    """

    def __init__(self, timeout_s: int = 15):
        self.timeout_s = int(timeout_s)
        self._use_mathruler = False
        try:
            from mathruler.grader import grade_answer as _g
            self._mathruler_grade = _g
            self._use_mathruler = True
        except ImportError:
            self._mathruler_grade = None
        self._pool = None
        if not self._use_mathruler:
            try:
                from pebble import ProcessPool
                self._pool = ProcessPool(max_workers=1)
            except ImportError:
                self._pool = None

    def grade(self, pred: str, gt: str) -> bool:
        if pred is None:
            return False
        if self._use_mathruler:
            try:
                return bool(self._mathruler_grade(str(pred), str(gt)))
            except Exception:
                return False
        if self._pool is not None:
            fut = self._pool.schedule(_grade_worker, args=(str(pred), str(gt)),
                                      timeout=self.timeout_s)
            try:
                return bool(fut.result())
            except Exception:  # TimeoutError, ProcessExpired, ...
                return False
        return _grade_worker(str(pred), str(gt))


# ---------------------------------------------------------------------------
# label-generation prompt scaffolding
# ---------------------------------------------------------------------------

def get_is_instruct(model_name: str) -> bool:
    """Their heuristic, verbatim (data_generation.py)."""
    m = str(model_name).lower()
    return "instruct" in m or ("qwen3" in m and "base" not in m)


# immediate-mode chat scaffolds for label generation: (prefill appended after
# the generation prompt, chat-template kwargs).  Their prepare_prompt covers
# only qwen3's enable_thinking; models whose template force-opens a reasoning
# block (R1-distill '<think>', Ministral '[THINK]') would never emit
# "Answer: X" within 10 tokens, so the prefill closes the block -- OUR
# extension, off under "none".
LABEL_SCAFFOLDS: Dict[str, Tuple[str, Dict]] = {
    "none": ("", {}),
    "r1": ("</think>\n\n", {}),
    "qwen3": ("", {"enable_thinking": False}),
    "qwen3_5": ("", {"enable_thinking": False}),
    "smollm3": ("", {"enable_thinking": False}),
    "gemma4": ("", {}),
    "ministral3": ("[THINK][/THINK]", {}),
}


def render_label_prompt(tokenizer, query: str, is_instruct: bool,
                        scaffold: str = "none") -> str:
    """Their prepare_prompt generalized: chat template + optional prefill."""
    if not is_instruct:
        return query
    prefill, kw = LABEL_SCAFFOLDS[scaffold]
    messages = [{"role": "user", "content": query}]
    try:
        text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, **kw)
    except (TypeError, ValueError, Exception):
        text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True)
    return text + prefill
