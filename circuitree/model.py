"""Interpretability computations on small language models, built on TransformerLens.

Every function here returns plain Python lists/dicts so the API layer can
serialize them directly. Conventions:
  * "heads" matrices are [n_layers][n_heads]
  * a "logit diff" is logit(answer) - logit(wrong) at the final position,
    the standard metric for "how strongly does the model prefer the answer".
"""

from __future__ import annotations

import contextlib
import functools
import gc
import os
import threading
from collections import OrderedDict

import torch
from transformer_lens.model_bridge import TransformerBridge

torch.set_grad_enabled(False)

MAX_TOKENS = 48
BATCH = 48  # max rows per forward pass when scanning many heads/positions
LOGITS_BUDGET = 150e6  # bytes of output logits per forward pass; big vocabularies get smaller batches

# Small, ungated models that TransformerLens 4 supports, chosen to cover
# different architectures. hf = Hugging Face id.
MODELS = [
    {
        "id": "gpt2",
        "hf": "gpt2",
        "label": "GPT-2 small",
        "params": "124M",
        "note": "The most-studied model in interpretability. Most published circuits (IOI, induction, greater-than) were found here.",
    },
    {
        "id": "distilgpt2",
        "hf": "distilgpt2",
        "label": "DistilGPT-2",
        "params": "82M",
        "note": "GPT-2 distilled to 6 layers. Do the same circuits survive compression?",
    },
    {
        "id": "gpt2-medium",
        "hf": "gpt2-medium",
        "label": "GPT-2 medium",
        "params": "355M",
        "note": "Twice as deep (24 layers × 16 heads). Compare where circuits sit relative to GPT-2 small.",
    },
    {
        "id": "pythia-70m",
        "hf": "EleutherAI/pythia-70m",
        "label": "Pythia 70M",
        "params": "70M",
        "note": "6 layers × 8 heads, rotary position embeddings, parallel attention and MLP. Small enough to inspect every head.",
    },
    {
        "id": "pythia-160m",
        "hf": "EleutherAI/pythia-160m",
        "label": "Pythia 160M",
        "params": "160M",
        "note": "Same shape as GPT-2 small (12 × 12) but trained on different data with a different architecture: a good comparison.",
    },
    {
        "id": "gpt-neo-125m",
        "hf": "EleutherAI/gpt-neo-125M",
        "label": "GPT-Neo 125M",
        "params": "125M",
        "note": "Alternates global attention with local attention that only sees nearby tokens. Which layers can host long-range circuits?",
    },
    {
        "id": "tinystories-2l",
        "hf": "roneneldan/TinyStories-2Layers-33M",
        "label": "TinyStories 2-layer",
        "params": "33M",
        "note": "Only 2 layers, trained on simple children's stories. The smallest model in which induction can form: easy to understand fully. Keep prompts story-like.",
    },
    {
        "id": "tinystories-33m",
        "hf": "roneneldan/TinyStories-33M",
        "label": "TinyStories 33M",
        "params": "33M",
        "note": "4 layers × 16 heads, trained on children's stories. Simple language, simple circuits.",
    },
    {
        "id": "qwen2.5-0.5b",
        "hf": "Qwen/Qwen2.5-0.5B",
        "label": "Qwen2.5 0.5B",
        "params": "494M",
        "note": "A modern architecture (RMSNorm, rotary, grouped-query attention: 14 query heads share 2 key/value heads). Slowest here; patching takes a while on CPU.",
    },
]
MODELS_BY_ID = {m["id"]: m for m in MODELS}

DEFAULT_MODEL = MODELS[0]["id"]
# Models kept in memory at once (least recently used is dropped). Set to 1 on small hosts.
MAX_LOADED = int(os.environ.get("CIRCUITREE_MAX_LOADED", "2"))

# All model work is serialized by one lock. Each request names its model; `using()`
# makes that model the active one for the duration of the request, so visitors who
# pick different models don't affect each other.
_lock = threading.RLock()
_loaded: OrderedDict[str, TransformerBridge] = OrderedDict()
_state: dict = {"id": None, "model": None}


def load_model(model_id: str) -> TransformerBridge:
    if model_id not in MODELS_BY_ID:
        raise ValueError(f"Unknown model {model_id!r}")
    with _lock:
        if model_id in _loaded:
            _loaded.move_to_end(model_id)
        else:
            while len(_loaded) >= MAX_LOADED:
                evicted, _ = _loaded.popitem(last=False)
                if _state["id"] == evicted:
                    _state.update(id=None, model=None)
                gc.collect()
            model = TransformerBridge.boot_transformers(MODELS_BY_ID[model_id]["hf"], device="cpu")
            # Fold LayerNorm and centre weights, as classic interpretability analyses
            # (logit lens, direct logit attribution) assume.
            model.enable_compatibility_mode(disable_warnings=True)
            model.eval()
            _loaded[model_id] = model
        _state.update(id=model_id, model=_loaded[model_id])
        return _state["model"]


@contextlib.contextmanager
def using(model_id: str | None):
    """Hold the lock and make `model_id` the active model for this block.

    Gradients are switched off here, not just at import: torch's grad mode is per
    thread, and the web server runs each request on a worker thread. Without this,
    every forward pass records an autograd graph and memory use balloons."""
    with _lock, torch.no_grad():
        load_model(model_id or DEFAULT_MODEL)
        yield


def get_model() -> TransformerBridge:
    return _state["model"] or load_model(DEFAULT_MODEL)


def current_id() -> str:
    get_model()
    return _state["id"]


def model_info() -> dict:
    cfg = get_model().cfg
    meta = MODELS_BY_ID[current_id()]
    return {
        **meta,
        "n_layers": cfg.n_layers,
        "n_heads": cfg.n_heads,
        "d_model": cfg.d_model,
        "n_kv_heads": getattr(cfg, "n_key_value_heads", None) or cfg.n_heads,
    }


def locked(fn):
    """Serialize model work, so a model switch can't happen mid-computation."""

    @functools.wraps(fn)
    def wrapper(*a, **kw):
        with _lock, torch.no_grad():
            return fn(*a, **kw)

    return wrapper


def _scan(toks: torch.Tensor, items: list[tuple[int, int]], hook_name, patch) -> torch.Tensor:
    """Run one copy of `toks` per item, each with a single intervention.

    items[i] = (layer, x): row i gets patch(act, row, x, layer) applied at hook_name(layer).
    Rows are processed in chunks sized so each pass's logits stay near LOGITS_BUDGET.
    Returns final-position logits [len(items), vocab]."""
    model = get_model()
    out = []
    seq, vocab = toks.shape[1], model.cfg.d_vocab
    batch = max(1, min(BATCH, int(LOGITS_BUDGET // (seq * vocab * 4))))
    for start in range(0, len(items), batch):
        chunk = items[start : start + batch]
        by_layer: dict[int, list[tuple[int, int]]] = {}
        for row, (layer, x) in enumerate(chunk):
            by_layer.setdefault(layer, []).append((row, x))

        def make(layer, rows):
            def hook(act, hook):
                for row, x in rows:
                    patch(act, row, x, layer)
                return act

            return hook

        hooks = [(hook_name(l), make(l, rows)) for l, rows in by_layer.items()]
        out.append(model.run_with_hooks(toks.repeat(len(chunk), 1), fwd_hooks=hooks)[:, -1])
    return torch.cat(out)


def _r(t: torch.Tensor, nd: int = 4):
    """Tensor -> nested lists, rounded to keep JSON small."""
    return torch.round(t.float() * 10**nd).div(10**nd).tolist()


def tokenize(prompt: str) -> torch.Tensor:
    model = get_model()
    toks = model.to_tokens(prompt)  # prepends <|endoftext|> as BOS
    if toks.shape[1] > MAX_TOKENS:
        raise ValueError(f"Prompt is {toks.shape[1]} tokens; keep it under {MAX_TOKENS}.")
    return toks


def str_tokens(toks: torch.Tensor) -> list[str]:
    return get_model().to_str_tokens(toks[0])


def single_token_id(s: str) -> int:
    """Answers must be exactly one token (e.g. ' Mary' with the leading space)."""
    model = get_model()
    ids = model.to_tokens(s, prepend_bos=False)[0]
    if len(ids) != 1:
        pieces = model.to_str_tokens(s, prepend_bos=False)
        raise ValueError(f"{s!r} is {len(ids)} tokens {pieces}; answers must be a single token.")
    return int(ids[0])


def _topk(logits_row: torch.Tensor, k: int = 10):
    model = get_model()
    probs = logits_row.softmax(-1)
    p, idx = probs.topk(k)
    return [
        {"token": model.to_string(int(i)), "prob": round(float(pp), 4)} for pp, i in zip(p, idx, strict=True)
    ]


# --------------------------------------------------------------------------
# 1. Inspect a prompt: predictions, logit lens, attention patterns
# --------------------------------------------------------------------------


@locked
def inspect(prompt: str):
    model = get_model()
    toks = tokenize(prompt)
    logits, cache = model.run_with_cache(toks)
    L = model.cfg.n_layers

    # Logit lens: decode the residual stream after each layer as if it were the final one.
    lens = []
    for layer in range(L + 1):
        # layer 0 = token + position embeddings, before any block has run
        resid = cache["resid_pre", 0] if layer == 0 else cache["resid_post", layer - 1]
        layer_logits = model.unembed(model.ln_final(resid))[0]  # [pos, vocab]
        probs = layer_logits.softmax(-1)
        p, idx = probs.max(-1)
        lens.append(
            [
                {"token": model.to_string(int(i)), "prob": round(float(pp), 3)}
                for pp, i in zip(p, idx, strict=True)
            ]
        )

    patterns = torch.stack([cache["pattern", l][0] for l in range(L)])  # [L, H, q, k]
    return {
        "tokens": str_tokens(toks),
        "top": _topk(logits[0, -1]),
        "logit_lens": lens,  # [L+1][pos]
        "lens_labels": ["embed"] + [f"L{l}" for l in range(L)],
        "attention": _r(patterns, 3),
    }


# --------------------------------------------------------------------------
# 2. Head atlas: classic "detectors" that score each head on a known behaviour
# --------------------------------------------------------------------------

_atlas_cache: dict = {}


@locked
def head_atlas(seq_len: int = 40, batch: int = 8, seed: int = 0):
    if current_id() in _atlas_cache:
        return _atlas_cache[current_id()]
    """Score every head on four well-known attention behaviours.

    Uses random tokens repeated twice ([BOS] A B C ... A B C ...), the standard
    probe for induction heads: on the second copy, an induction head at token X
    attends to the token *after* the previous occurrence of X.
    """
    model = get_model()
    g = torch.Generator().manual_seed(seed)
    rand = torch.randint(1000, 10000, (batch, seq_len), generator=g)
    tok = model.tokenizer
    start_id = tok.bos_token_id if tok.bos_token_id is not None else tok.eos_token_id
    bos = torch.full((batch, 1), start_id)
    toks = torch.cat([bos, rand, rand], dim=1)
    _, cache = model.run_with_cache(toks, names_filter=lambda n: n.endswith("hook_pattern"))

    L, H = model.cfg.n_layers, model.cfg.n_heads
    S = seq_len
    scores = {k: torch.zeros(L, H) for k in ("previous_token", "induction", "duplicate_token", "bos")}
    for l in range(L):
        pat = cache["pattern", l]  # [b, H, q, k]
        # previous-token: weight on the diagonal just below the main one
        scores["previous_token"][l] = pat.diagonal(offset=-1, dim1=-2, dim2=-1).mean((0, -1))
        # induction: query at second copy pos i attends to key i - S + 1
        scores["induction"][l] = pat.diagonal(offset=-(S - 1), dim1=-2, dim2=-1)[..., 1:].mean((0, -1))
        # duplicate-token: query in second copy attends to the same token in the first copy
        scores["duplicate_token"][l] = pat.diagonal(offset=-S, dim1=-2, dim2=-1).mean((0, -1))
        # attention sink: average weight on BOS (position 0)
        scores["bos"][l] = pat[..., 1:, 0].mean((0, -1))

    _atlas_cache[current_id()] = {k: _r(v, 3) for k, v in scores.items()}
    return _atlas_cache[current_id()]


# --------------------------------------------------------------------------
# 3. Attribution on one prompt: direct logit attribution + knockout scan
# --------------------------------------------------------------------------


@locked
def attribution(prompt: str, answer: str, wrong: str):
    model = get_model()
    toks = tokenize(prompt)
    a, w = single_token_id(answer), single_token_id(wrong)
    logits, cache = model.run_with_cache(toks)
    L, H = model.cfg.n_layers, model.cfg.n_heads
    base_diff = float(logits[0, -1, a] - logits[0, -1, w])

    # Direction in the residual stream that increases logit(answer) - logit(wrong).
    direction = model.W_U[:, a] - model.W_U[:, w]  # [d_model]
    scale = cache["ln_final.hook_scale"][0, -1]  # final LayerNorm, frozen (standard approximation)

    # Each head writes z @ W_O into the residual stream. Project that onto the direction.
    z = torch.stack([cache["z", l][0, -1] for l in range(L)])  # [L, H, d_head]
    head_out = torch.einsum("lhd,lhdm->lhm", z, model.W_O)  # [L, H, d_model]
    dla_heads = (head_out / scale) @ direction  # [L, H]
    mlp_out = torch.stack([cache["mlp_out", l][0, -1] for l in range(L)])
    dla_mlp = (mlp_out / scale) @ direction  # [L]

    # Knockout scan: zero-ablate each head, one batch row per head, and measure the change.
    def zero_head(z_act, row, h, layer):
        z_act[row, :, h, :] = 0.0

    heads = [(l, h) for l in range(L) for h in range(H)]
    ko_logits = _scan(toks, heads, lambda l: f"blocks.{l}.attn.hook_z", zero_head)
    ko_diff = (ko_logits[:, a] - ko_logits[:, w]).view(L, H) - base_diff

    return {
        "tokens": str_tokens(toks),
        "logit_diff": round(base_diff, 3),
        "dla_heads": _r(dla_heads, 3),
        "dla_mlp": _r(dla_mlp, 3),
        "knockout": _r(ko_diff, 3),
        "top": _topk(logits[0, -1]),
    }


# --------------------------------------------------------------------------
# 4. Activation patching between a clean and a corrupted prompt
# --------------------------------------------------------------------------


@locked
def patching(clean: str, corrupted: str, answer: str, wrong: str):
    """Run the corrupted prompt, but paste in one component's activation from the
    clean run. If the model's preference for `answer` comes back, that component
    carries the information that distinguishes the two prompts.

    Score = (patched - corrupted) / (clean - corrupted): 1 means fully restored.
    """
    model = get_model()
    ct, xt = tokenize(clean), tokenize(corrupted)
    if ct.shape != xt.shape:
        raise ValueError(
            f"Clean and corrupted prompts must have the same number of tokens "
            f"({ct.shape[1]} vs {xt.shape[1]}), so positions line up."
        )
    a, w = single_token_id(answer), single_token_id(wrong)
    L, H = model.cfg.n_layers, model.cfg.n_heads
    S = ct.shape[1]

    clean_logits, clean_cache = model.run_with_cache(ct)
    corr_logits = model(xt)
    diff = lambda lg: lg[..., -1, a] - lg[..., -1, w]
    clean_d, corr_d = float(diff(clean_logits[0])), float(diff(corr_logits[0]))
    denom = clean_d - corr_d
    if abs(denom) < 1e-3:
        raise ValueError("Clean and corrupted prompts give the same logit difference; nothing to explain.")
    norm = lambda d: (d - corr_d) / denom

    # (a) every head's output (all positions), one batch row per head
    def patch_head(z_act, row, h, layer):
        z_act[row, :, h, :] = clean_cache["z", layer][0, :, h, :]

    out = _scan(
        xt, [(l, h) for l in range(L) for h in range(H)], lambda l: f"blocks.{l}.attn.hook_z", patch_head
    )
    heads = norm(out[:, a] - out[:, w]).view(L, H)

    # (b) the residual stream at each (layer, position)
    def patch_resid(resid, row, p, layer):
        resid[row, p, :] = clean_cache["resid_pre", layer][0, p, :]

    out = _scan(
        xt, [(l, p) for l in range(L) for p in range(S)], lambda l: f"blocks.{l}.hook_resid_pre", patch_resid
    )
    resid = norm(out[:, a] - out[:, w]).view(L, S)

    return {
        "clean_tokens": str_tokens(ct),
        "corrupted_tokens": str_tokens(xt),
        "clean_diff": round(clean_d, 3),
        "corrupted_diff": round(corr_d, 3),
        "heads": _r(heads, 3),
        "resid": _r(resid, 3),
    }


# --------------------------------------------------------------------------
# 5. Ablate a chosen set of heads and compare predictions
# --------------------------------------------------------------------------


@locked
def ablate(
    prompt: str,
    heads: list[tuple[int, int]],
    mode: str = "zero",
    answer: str | None = None,
    wrong: str | None = None,
):
    model = get_model()
    toks = tokenize(prompt)
    by_layer: dict[int, list[int]] = {}
    for l, h in heads:
        by_layer.setdefault(int(l), []).append(int(h))

    means = {}
    if mode == "mean":
        # Mean over positions of this prompt: removes the head's position-specific info
        # while keeping its average contribution (less destructive than zeroing).
        _, cache = model.run_with_cache(toks, names_filter=lambda n: n.endswith("hook_z"))
        means = {l: cache["z", l][0].mean(0) for l in by_layer}

    def hook_for(layer):
        def hook(z_act, hook):
            for h in by_layer[layer]:
                z_act[:, :, h, :] = means[layer][h] if mode == "mean" else 0.0
            return z_act

        return hook

    before = model(toks)[0, -1]
    after = model.run_with_hooks(
        toks, fwd_hooks=[(f"blocks.{l}.attn.hook_z", hook_for(l)) for l in by_layer]
    )[0, -1]

    result = {"before": _topk(before), "after": _topk(after)}
    if answer and wrong:
        a, w = single_token_id(answer), single_token_id(wrong)
        result["diff_before"] = round(float(before[a] - before[w]), 3)
        result["diff_after"] = round(float(after[a] - after[w]), 3)
    return result
