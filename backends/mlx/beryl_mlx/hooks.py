"""Architecture-agnostic MLX model attachment and zero-fork mlx-lm / mlx-vlm hooks."""

from __future__ import annotations

from contextvars import ContextVar
import dataclasses
import inspect
import io
import json
import logging
import os
from pathlib import Path
from typing import Any, Callable, Optional, Sequence
import uuid
import weakref

import mlx.core as mx

from beryl.bundle import probe_artifact_geometry
from beryl.http_gate import GateProtocolError, resolve_http_gate
from .bop_sidecar import infer_mlx_in_think
from .sidecar import (
    ForwardStepContext,
    MLXBgaSidecar,
    _REQUEST_IN_THINK,
    env_bool,
    get_batch_row_in_think,
    get_forward_context_resolver,
    get_request_gate,
    is_bop_logits_processor_active,
    reset_batch_row_gates,
    reset_batch_row_in_think,
    reset_bop_logits_processor_active,
    reset_forward_context_resolver,
    reset_forward_fail_closed,
    reset_request_gate,
    reset_request_in_think,
    set_batch_row_gates,
    set_batch_row_in_think,
    set_bop_logits_processor_active,
    set_forward_context_resolver,
    set_forward_fail_closed,
    set_request_gate,
    set_request_in_think,
)

logger = logging.getLogger("beryl.mlx")

# Global registry: id(model) / model_name -> attached MLXBgaSidecar (used by oMLX cache salt).
# Note: mlx.nn.Module subclasses dict and is unhashable, so we key by id(model) + weakref.finalize.
# Hooked module lists MUST stay out of mlx.nn.Module attributes because Module.__setattr__ stores any
# list/dict/tuple directly in the parameter tree dict, creating a self-reference cycle in tree_reduce().
_ATTACHED_SIDECARS: dict[int, MLXBgaSidecar] = {}
_HOOKED_MODULES: dict[int, list[Any]] = {}
_SIDECARS_BY_NAME: dict[str, MLXBgaSidecar] = {}
_LAST_SIDECAR: Optional[MLXBgaSidecar] = None

# Cache of dynamically generated subclasses keyed by (orig_cls, kind).
_SUBCLASS_CACHE: dict[tuple[type, str], type] = {}

_ATTN_ATTRS = ("self_attn", "linear_attn", "attn", "attention", "mixer", "ssm")
_FFN_ATTRS = ("mlp", "block_sparse_moe", "moe", "feed_forward", "ffn")
_INT_DTYPES = frozenset(
    {mx.int8, mx.uint8, mx.int16, mx.uint16, mx.int32, mx.uint32, mx.int64, mx.uint64}
)
_FLOAT_DTYPES = frozenset({mx.float16, mx.bfloat16, mx.float32})
# Re-entrancy guard for VLM wrappers where `model(...)` delegates to `model.language_model(...)`.
_IN_MODEL_ROOT_CALL: ContextVar[bool] = ContextVar("beryl_mlx_in_model_root_call", default=False)
# Mutable box capturing expanded VLM `inputs_embeds` total length from `get_input_embeddings()`.
_VLM_EMBED_TOTAL_BOX: ContextVar[Optional[list[Optional[int]]]] = ContextVar(
    "beryl_mlx_vlm_embed_total_box", default=None
)
# Bounded fallback map for slotted cache objects that forbid `setattr`.
_SLOT_CACHE_HIST: dict[int, list[list[tuple[int, bool]]]] = {}


def _infer_model_dims(model: Any) -> tuple[Optional[int], Optional[int]]:
    """Infer (n_layers, n_embd) from an MLX model object without evaluating weights."""
    layers = find_decoder_layers(model)
    n_layers = len(layers) if layers is not None else None
    n_embd = None
    for owner in (model, getattr(model, "language_model", None), getattr(model, "model", None)):
        if owner is None:
            continue
        for cfg_attr in ("args", "config", "text_config"):
            cfg = getattr(owner, cfg_attr, None)
            if cfg is None:
                continue
            for dim_attr in ("hidden_size", "n_embd", "d_model", "dim"):
                val = getattr(cfg, dim_attr, None)
                if val is None and isinstance(cfg, dict):
                    val = cfg.get(dim_attr)
                if isinstance(val, int) and val > 0:
                    n_embd = val
                    break
            if n_embd is not None:
                break
        if n_embd is not None:
            break
    if n_embd is None and layers:
        # Fallback: inspect common RMSNorm weight shape on layer 0.
        l0 = layers[0]
        for norm_attr in ("input_layernorm", "attn_norm", "norm1"):
            norm = getattr(l0, norm_attr, None)
            w = getattr(norm, "weight", None)
            if w is not None and hasattr(w, "shape") and len(w.shape) == 1:
                n_embd = int(w.shape[0])
                break
    return n_layers, n_embd


def find_decoder_layers(model: Any) -> Optional[Sequence[Any]]:
    """Locate the transformer decoder layer list across mlx-lm and mlx-vlm architectures."""
    candidates = [model]
    for attr in ("language_model", "model", "transformer", "backbone"):
        cur = getattr(model, attr, None)
        if cur is not None:
            candidates.append(cur)
            inner = getattr(cur, "model", None)
            if inner is not None:
                candidates.append(inner)
    for obj in candidates:
        for layer_attr in ("layers", "h", "blocks"):
            layers = getattr(obj, layer_attr, None)
            if isinstance(layers, (list, tuple)) and len(layers) > 0:
                return layers
    return None


def _pick_sublayer_targets(layer: Any) -> tuple[Optional[Any], Optional[Any]]:
    """Choose post-sublayer, pre-residual-add modules for (attn_site, ffn_site)."""
    # Gemma 2/3/4 pattern: apply after post-attention / post-feedforward norm right before residual add.
    if hasattr(layer, "post_attention_layernorm") and hasattr(layer, "pre_feedforward_layernorm"):
        attn_mod = getattr(layer, "post_attention_layernorm", None)
        ffn_mod = getattr(layer, "post_feedforward_layernorm", None)
        if attn_mod is not None and ffn_mod is not None:
            return attn_mod, ffn_mod

    attn_mod = None
    for name in _ATTN_ATTRS:
        m = getattr(layer, name, None)
        if m is not None:
            attn_mod = m
            break

    ffn_mod = None
    for name in _FFN_ATTRS:
        m = getattr(layer, name, None)
        if m is not None:
            ffn_mod = m
            break

    return attn_mod, ffn_mod


def _wrap_instance_class(mod: Any, kind: str, call_fn: Callable) -> None:
    """Swap `mod.__class__` to a cached thin subclass preserving isinstance() & parameter tree keys."""
    orig_cls = type(mod)
    if getattr(orig_cls, "_beryl_wrapped_kind", None) == kind:
        return
    key = (orig_cls, kind)
    wrapped_cls = _SUBCLASS_CACHE.get(key)
    if wrapped_cls is None:
        wrapped_cls = type(
            f"_BerylMLX_{kind}_{orig_cls.__name__}",
            (orig_cls,),
            {
                "_beryl_wrapped_kind": kind,
                "_beryl_orig_cls": orig_cls,
                "__call__": call_fn,
            },
        )
        _SUBCLASS_CACHE[key] = wrapped_cls
    mod.__class__ = wrapped_cls


def _site_call(self, *args, **kwargs):
    out = super(type(self), self).__call__(*args, **kwargs)
    sidecar: Optional[MLXBgaSidecar] = getattr(self, "_beryl_sidecar", None)
    site: int = getattr(self, "_beryl_site", -1)
    if sidecar is None or site < 0:
        return out
    if isinstance(out, tuple) and len(out) > 0 and isinstance(out[0], mx.array):
        steered = sidecar.apply(out[0], site)
        if steered is out[0]:
            return out
        return (steered,) + out[1:]
    if isinstance(out, mx.array):
        return sidecar.apply(out, site)
    return out


def _extract_row_offsets(cache0: Any, bsz: int) -> list[int]:
    raw_off = getattr(cache0, "offset", 0)
    if isinstance(raw_off, int):
        return [max(0, raw_off)] * bsz
    if hasattr(raw_off, "tolist"):
        vals = raw_off.tolist()
        if isinstance(vals, list):
            if len(vals) == bsz:
                return [max(0, int(v)) for v in vals]
            if vals:
                return [max(0, int(vals[0]))] * bsz
        elif isinstance(vals, (int, float)):
            return [max(0, int(vals))] * bsz
    if isinstance(raw_off, (list, tuple)) and len(raw_off) == bsz:
        return [max(0, int(v)) for v in raw_off]
    return [0] * bsz


def _get_cache_row_hists(cache0: Any, bsz: int) -> list[list[tuple[int, bool]]]:
    hists = getattr(cache0, "_beryl_think_row_hists", None)
    if hists is None:
        hists = _SLOT_CACHE_HIST.get(id(cache0))
    if not isinstance(hists, list) or len(hists) != bsz:
        return [[] for _ in range(bsz)]
    return [list(row_h) for row_h in hists]


def _set_cache_row_hists(cache0: Any, hists: list[list[tuple[int, bool]]]) -> None:
    try:
        setattr(cache0, "_beryl_think_row_hists", hists)
    except Exception:
        if len(_SLOT_CACHE_HIST) >= 256 and id(cache0) not in _SLOT_CACHE_HIST:
            _SLOT_CACHE_HIST.pop(next(iter(_SLOT_CACHE_HIST)), None)
        _SLOT_CACHE_HIST[id(cache0)] = hists


def _update_cache_and_resolve_in_think(
    sidecar: MLXBgaSidecar,
    inputs: mx.array,
    cache: Any,
) -> tuple[Optional[bool], Optional[tuple[bool, ...]], bool]:
    """Resolve exact causal `<think>` flags at `model(inputs, cache=...)` entry (zero lookahead lag)."""
    t_start, t_end = sidecar.think_token_ids
    if t_end is None:
        return None, None, False

    raw_list = inputs.tolist()
    if inputs.ndim == 1:
        rows: list[list[int]] = [[int(v) for v in raw_list]]
    else:
        rows = [[int(v) for v in r] for r in raw_list]
    bsz = len(rows)
    if bsz == 0:
        return None, None, False

    cache0 = cache[0] if (isinstance(cache, (list, tuple)) and len(cache) > 0 and cache[0] is not None) else None
    if cache0 is not None:
        offsets = _extract_row_offsets(cache0, bsz)
        hists = _get_cache_row_hists(cache0, bsz)
        row_out: list[bool] = []
        base0 = False
        for bi in range(bsz):
            off_b = offsets[bi]
            # Truncate history strictly before `off_b` so `offset == 0` resets and `trim_prompt_cache` work!
            hist_b = [(pos, st) for (pos, st) in hists[bi] if pos < off_b]
            cur_th = hist_b[-1][1] if hist_b else False
            if bi == 0:
                base0 = cur_th
            for j, tok in enumerate(rows[bi]):
                if tok == t_end:
                    cur_th = False
                    hist_b.append((off_b + j, False))
                elif t_start is not None and tok == t_start:
                    cur_th = True
                    hist_b.append((off_b + j, True))
            hists[bi] = hist_b
            row_out.append(cur_th)
        _set_cache_row_hists(cache0, hists)
        return (row_out[0] if bsz == 1 else any(row_out)), (None if bsz == 1 else tuple(row_out)), base0

    prev_rows = get_batch_row_in_think()
    prev_single = bool(_REQUEST_IN_THINK.get())
    row_out = []
    for bi in range(bsz):
        seq_b = rows[bi]
        if prev_rows is not None and len(prev_rows) == bsz:
            cur_th = bool(prev_rows[bi])
        elif len(seq_b) == 1:
            cur_th = prev_single
        else:
            cur_th = False
        for tok in seq_b:
            if tok == t_end:
                cur_th = False
            elif t_start is not None and tok == t_start:
                cur_th = True
        row_out.append(cur_th)
    return (row_out[0] if bsz == 1 else any(row_out)), (None if bsz == 1 else tuple(row_out)), prev_single


def _resolve_ctx_row_gate(ctx: ForwardStepContext, bi: int, sidecar: MLXBgaSidecar) -> int:
    if not sidecar.per_request:
        if ctx.request_gate is not None:
            return 1 if ctx.request_gate else 0
        return 1 if sidecar.default_enabled else 0
    if ctx.batch_row_gates is not None:
        if bi < len(ctx.batch_row_gates):
            return 1 if ctx.batch_row_gates[bi] else 0
        return 0
    if ctx.request_gate is not None:
        return 1 if ctx.request_gate else 0
    return sidecar.effective_gate()


def _resolve_ctx_row_in_think(ctx: ForwardStepContext, bi: int) -> bool:
    if ctx.batch_row_in_think is not None and bi < len(ctx.batch_row_in_think):
        return bool(ctx.batch_row_in_think[bi])
    if ctx.request_in_think is not None:
        return bool(ctx.request_in_think)
    row_ths = get_batch_row_in_think()
    if row_ths is not None and bi < len(row_ths):
        return bool(row_ths[bi])
    return bool(_REQUEST_IN_THINK.get())


def _extract_output_logits(out: Any) -> tuple[Optional[mx.array], str]:
    if isinstance(out, mx.array):
        return out, "array"
    if isinstance(out, tuple) and len(out) > 0 and isinstance(out[0], mx.array):
        return out[0], "tuple"
    logits_attr = getattr(out, "logits", None)
    if isinstance(logits_attr, mx.array):
        return logits_attr, "attr"
    return None, "none"


def _replace_output_logits(out: Any, kind: str, new_logits: mx.array) -> Any:
    if kind == "array":
        return new_logits
    if kind == "tuple":
        return (new_logits,) + out[1:]
    if kind == "attr":
        try:
            setattr(out, "logits", new_logits)
            return out
        except Exception:
            if dataclasses.is_dataclass(out) and not isinstance(out, type):
                return dataclasses.replace(out, logits=new_logits)
    return out


def _apply_bop_to_model_output(out: Any, sidecar: MLXBgaSidecar, ctx: ForwardStepContext) -> Any:
    """Step BOP1 trackers and apply bounded `</think>` logit bias to valid batch items."""
    if ctx.fail_closed or sidecar.bop is None or ctx.batch_req_ids is None:
        return out
    think_end_id = sidecar.think_token_ids[1]
    if think_end_id is None:
        return out
    logits, kind = _extract_output_logits(out)
    if logits is None or logits.ndim not in (2, 3) or logits.dtype not in _FLOAT_DTYPES:
        return out
    vocab = int(logits.shape[-1])
    if think_end_id < 0 or think_end_id >= vocab:
        return out
    bsz = int(logits.shape[0])
    if bsz <= 0 or len(ctx.batch_req_ids) != bsz:
        return out
    seqlen = int(logits.shape[1]) if logits.ndim == 3 else 1
    if seqlen <= 0:
        return out

    active_rows: list[tuple[int, str]] = []
    for bi in range(bsz):
        sample_ok = (
            True
            if ctx.batch_sample_valid is None
            else (bi < len(ctx.batch_sample_valid) and bool(ctx.batch_sample_valid[bi]))
        )
        if not sample_ok:
            continue
        if _resolve_ctx_row_gate(ctx, bi, sidecar) == 0:
            continue
        if not _resolve_ctx_row_in_think(ctx, bi):
            continue
        active_rows.append((bi, ctx.batch_req_ids[bi]))

    if not active_rows:
        return out

    scores = sidecar.bop.last_scores()
    if scores.size == bsz * seqlen:
        stride = seqlen
        tail_off = seqlen - 1
    elif logits.ndim == 2 and scores.size >= bsz and (scores.size % bsz) == 0:
        stride = scores.size // bsz
        tail_off = stride - 1
    elif scores.size == bsz:
        stride = 1
        tail_off = 0
    else:
        return out

    biases = [0.0] * bsz
    for bi, rid in active_rows:
        score_i = float(scores[bi * stride + tail_off])
        biases[bi] = sidecar.bop.step_request(rid, score_i, in_think=True)

    new_logits = sidecar.bop.apply_logit_bias(logits, biases, think_end_id)
    if new_logits is logits:
        return out
    return _replace_output_logits(out, kind, new_logits)


def _configure_lowrank_for_ctx(
    sidecar: MLXBgaSidecar,
    ctx: ForwardStepContext,
    shape_src: Any,
) -> bool:
    if not sidecar.has_lowrank:
        return False
    shape = getattr(shape_src, "shape", None)
    if isinstance(shape, (tuple, list)) and len(shape) >= 2:
        bsz, seqlen = int(shape[0]), int(shape[1])
    elif isinstance(shape, (tuple, list)) and len(shape) == 1:
        bsz, seqlen = 1, int(shape[0])
    elif ctx.batch_req_ids is not None:
        bsz, seqlen = len(ctx.batch_req_ids), 1
    else:
        return False
    if bsz <= 0 or seqlen <= 0:
        return False
    if ctx.fail_closed or ctx.batch_req_ids is None or len(ctx.batch_req_ids) != bsz:
        sidecar.configure_lowrank_batch([None] * (bsz * seqlen), [False] * (bsz * seqlen))
        return True

    row_rids: list[Optional[str]] = []
    row_bnds: list[bool] = []
    is_pre = bool(ctx.is_prefill) or seqlen > 1
    for bi in range(bsz):
        g_i = _resolve_ctx_row_gate(ctx, bi, sidecar)
        rid_i = ctx.batch_req_ids[bi] if g_i != 0 else None
        is_bnd_i = (
            bool(ctx.batch_is_prompt_boundary[bi])
            if (ctx.batch_is_prompt_boundary is not None and bi < len(ctx.batch_is_prompt_boundary))
            else False
        )
        if rid_i is None:
            row_rids.extend([None] * seqlen)
            row_bnds.extend([False] * seqlen)
        elif is_pre:
            if not is_bnd_i:
                row_rids.extend([None] * seqlen)
                row_bnds.extend([False] * seqlen)
            else:
                if seqlen > 1:
                    row_rids.extend([None] * (seqlen - 1))
                    row_bnds.extend([False] * (seqlen - 1))
                row_rids.append(rid_i)
                row_bnds.append(True)
        else:
            row_rids.extend([rid_i] * seqlen)
            # Preserve per-row prompt boundary on seqlen == 1 (e.g., oMLX last_token inserted into BatchGenerator).
            if seqlen == 1:
                row_bnds.append(is_bnd_i)
            else:
                row_bnds.extend([False] * seqlen)

    sidecar.configure_lowrank_batch(row_rids, row_bnds)
    return True


def _model_root_call(self, *args, **kwargs):
    if _IN_MODEL_ROOT_CALL.get():
        return super(type(self), self).__call__(*args, **kwargs)

    tok_root = _IN_MODEL_ROOT_CALL.set(True)
    resets: list[tuple[Callable[[Any], None], Any]] = []
    brl_configured = False
    sidecar: Optional[MLXBgaSidecar] = getattr(self, "_beryl_sidecar", None)
    try:
        if args:
            inp = args[0]
        else:
            inp = kwargs.get("inputs")
            if inp is None:
                inp = kwargs.get("input_ids")
        inputs_embeds = kwargs.get("inputs_embeds")
        shape_src = inputs_embeds if inputs_embeds is not None else inp
        cache = kwargs.get("cache")
        if cache is None and len(args) >= 2 and isinstance(args[1], (list, tuple)):
            cache = args[1]

        ctx: Optional[ForwardStepContext] = None
        resolver = get_forward_context_resolver()
        if resolver is not None:
            if getattr(resolver, "_beryl_accepts_embeds", False):
                raw = resolver(inp, cache, inputs_embeds)
            elif getattr(resolver, "_beryl_accepts_cache", False):
                raw = resolver(shape_src, cache)
            else:
                raw = resolver(shape_src)
            if isinstance(raw, ForwardStepContext):
                ctx = raw
            elif raw is not None:
                ctx = ForwardStepContext(raw[0], raw[1], raw[2], raw[3])

        if ctx is not None:
            if ctx.fail_closed:
                resets.append((reset_forward_fail_closed, set_forward_fail_closed(True)))
            if ctx.request_gate is not None:
                resets.append((reset_request_gate, set_request_gate(ctx.request_gate)))
            if ctx.batch_row_gates is not None or ctx.request_gate is not None:
                resets.append((reset_batch_row_gates, set_batch_row_gates(ctx.batch_row_gates)))
            if ctx.request_in_think is not None:
                resets.append((reset_request_in_think, set_request_in_think(ctx.request_in_think)))
                resets.append((reset_batch_row_in_think, set_batch_row_in_think(ctx.batch_row_in_think)))

        if (
            (ctx is None or (not ctx.fail_closed and ctx.request_in_think is None))
            and sidecar is not None
            and sidecar.is_stage_sensitive
            and isinstance(inp, mx.array)
            and inp.dtype in _INT_DTYPES
            and inp.ndim in (1, 2)
        ):
            req_th, row_ths, base_th0 = _update_cache_and_resolve_in_think(sidecar, inp, cache)
            if req_th is not None:
                setattr(self, "_beryl_cache_base_in_think", base_th0)
                resets.append((reset_request_in_think, set_request_in_think(req_th)))
                resets.append((reset_batch_row_in_think, set_batch_row_in_think(row_ths)))

        if sidecar is not None and ctx is not None:
            brl_configured = _configure_lowrank_for_ctx(sidecar, ctx, shape_src)

        out = super(type(self), self).__call__(*args, **kwargs)

        if (
            sidecar is not None
            and sidecar.bop is not None
            and ctx is not None
            and not ctx.fail_closed
            and not is_bop_logits_processor_active()
        ):
            out = _apply_bop_to_model_output(out, sidecar, ctx)
        return out
    finally:
        if brl_configured and sidecar is not None:
            sidecar.clear_lowrank_batch()
        for reset_fn, tok in reversed(resets):
            reset_fn(tok)
        _IN_MODEL_ROOT_CALL.reset(tok_root)


def _layer0_call(self, *args, **kwargs):
    sidecar: Optional[MLXBgaSidecar] = getattr(self, "_beryl_l0_sidecar", None)
    if sidecar is not None:
        if getattr(self, "_beryl_hot_reload", False):
            try:
                sidecar.maybe_reload()
            except Exception as exc:
                logger.warning("beryl-mlx hot-reload skipped: %s", exc)
        sidecar.reset_forward()
    return super(type(self), self).__call__(*args, **kwargs)


def attach_mlx_model(
    model: Any,
    sidecar: MLXBgaSidecar,
    *,
    model_name: Optional[str] = None,
    hot_reload: Optional[bool] = None,
    strict_shape: bool = True,
) -> int:
    """Attach an MLXBgaSidecar to all active sublayer sites of an MLX decoder model.

    Uses dynamic subclassing so `isinstance()` checks and `model.parameters()` keys remain
    100% identical to the original model. Returns the number of hooked sublayer sites.
    """
    global _LAST_SIDECAR
    layers = find_decoder_layers(model)
    if layers is None:
        if strict_shape:
            raise ValueError("Could not locate decoder layers on MLX model")
        return 0

    n_layers, n_embd = _infer_model_dims(model)
    if n_layers != sidecar.n_layers or (n_embd is not None and n_embd != sidecar.n_embd):
        msg = (
            f"BGA sidecar geometry ({sidecar.n_layers}L x {sidecar.n_embd}D) does not match "
            f"MLX model ({n_layers}L x {n_embd}D)"
        )
        if strict_shape:
            raise ValueError(msg)
        logger.info("beryl-mlx: skipping attachment (%s)", msg)
        return 0

    do_hot_reload = env_bool("BERYL_BGA_HOT_RELOAD", False) if hot_reload is None else bool(hot_reload)
    hooked_mods: list[Any] = []

    # Wrap root model `__call__` for per-forward oMLX context resolution and exact causal `<think>` tracking.
    _wrap_instance_class(model, "model_root", _model_root_call)
    hooked_mods.append(model)

    # For VLMs (`mlx_vlm`), decode often calls `model.language_model(...)` directly; wrap it too.
    lm = getattr(model, "language_model", None)
    if lm is not None and lm is not model and find_decoder_layers(lm) is layers:
        setattr(lm, "_beryl_sidecar", sidecar)
        _wrap_instance_class(lm, "model_root", _model_root_call)
        hooked_mods.append(lm)

    # Intercept VLM `get_input_embeddings` to capture exact expanded vision+text embedding length.
    orig_get_emb = getattr(model, "get_input_embeddings", None)
    if callable(orig_get_emb) and not getattr(orig_get_emb, "_beryl_emb_wrapped", False):
        def _wrapped_get_emb(*e_args, _orig=orig_get_emb, **e_kwargs):
            res = _orig(*e_args, **e_kwargs)
            box = _VLM_EMBED_TOTAL_BOX.get()
            if box is not None:
                emb = getattr(res, "inputs_embeds", None)
                if emb is None and isinstance(res, mx.array):
                    emb = res
                shape = getattr(emb, "shape", None)
                if isinstance(shape, (tuple, list)) and len(shape) >= 2 and int(shape[1]) > 0:
                    box[0] = int(shape[1])
            return res

        _wrapped_get_emb._beryl_emb_wrapped = True
        setattr(model, "_beryl_orig_get_input_embeddings", orig_get_emb)
        setattr(model, "get_input_embeddings", _wrapped_get_emb)

    # Wrap layer 0 to reset cross-layer BGX3 consensus state at the start of every forward pass.
    l0 = layers[0]
    setattr(l0, "_beryl_l0_sidecar", sidecar)
    setattr(l0, "_beryl_hot_reload", do_hot_reload)
    _wrap_instance_class(l0, "layer0", _layer0_call)
    hooked_mods.append(l0)

    n_sites_hooked = 0
    for layer_idx, layer in enumerate(layers):
        attn_mod, ffn_mod = _pick_sublayer_targets(layer)
        for sub_idx, mod in ((0, attn_mod), (1, ffn_mod)):
            site = 2 * layer_idx + sub_idx
            if mod is None:
                if strict_shape and sidecar.site_active(site):
                    raise ValueError(
                        f"Could not locate sublayer target for active site {site} on {type(layer).__name__}"
                    )
                continue
            # Hook every site when hot_reload is active so newly activated sites take effect immediately.
            if not do_hot_reload and not sidecar.site_active(site):
                continue
            setattr(mod, "_beryl_sidecar", sidecar)
            setattr(mod, "_beryl_site", site)
            _wrap_instance_class(mod, "site", _site_call)
            hooked_mods.append(mod)
            n_sites_hooked += 1

    setattr(model, "_beryl_sidecar", sidecar)
    mid = id(model)
    _ATTACHED_SIDECARS[mid] = sidecar
    _HOOKED_MODULES[mid] = hooked_mods
    try:
        weakref.finalize(model, _ATTACHED_SIDECARS.pop, mid, None)
        weakref.finalize(model, _HOOKED_MODULES.pop, mid, None)
    except TypeError:
        pass
    if model_name:
        _SIDECARS_BY_NAME[str(model_name)] = sidecar
        _SIDECARS_BY_NAME[Path(str(model_name)).name] = sidecar
    _LAST_SIDECAR = sidecar

    logger.info(
        "beryl-mlx: attached v%d sidecar (%dL x %dD, %d axes, bop=%d, brl=%d, %d/%d active sites) to %s",
        sidecar.version,
        sidecar.n_layers,
        sidecar.n_embd,
        sidecar.n_axes,
        int(sidecar.has_bop),
        int(sidecar.has_lowrank),
        n_sites_hooked,
        sidecar.n_sites,
        model_name or type(model).__name__,
    )
    return n_sites_hooked


def detach_mlx_model(model: Any) -> None:
    """Restore original MLX module classes and remove attached Beryl sidecar state."""
    global _LAST_SIDECAR
    detached_sc = getattr(model, "_beryl_sidecar", None)
    mid = id(model)
    hooked = _HOOKED_MODULES.pop(mid, None)
    if hooked is None and hasattr(model, "_beryl_hooked_modules"):
        hooked = getattr(model, "_beryl_hooked_modules", None)
        delattr(model, "_beryl_hooked_modules")
    if hooked:
        for mod in hooked:
            orig_cls = getattr(type(mod), "_beryl_orig_cls", None)
            if orig_cls is not None:
                mod.__class__ = orig_cls
            for attr in (
                "_beryl_sidecar",
                "_beryl_site",
                "_beryl_l0_sidecar",
                "_beryl_hot_reload",
                "_beryl_cache_base_in_think",
            ):
                if hasattr(mod, attr):
                    delattr(mod, attr)
    if hasattr(model, "_beryl_orig_get_input_embeddings"):
        orig_emb = getattr(model, "_beryl_orig_get_input_embeddings")
        delattr(model, "_beryl_orig_get_input_embeddings")
        if "get_input_embeddings" in getattr(model, "__dict__", {}):
            delattr(model, "get_input_embeddings")
        elif callable(orig_emb):
            setattr(model, "get_input_embeddings", orig_emb)
    if hasattr(model, "_beryl_sidecar"):
        delattr(model, "_beryl_sidecar")
    _ATTACHED_SIDECARS.pop(id(model), None)
    if detached_sc is not None and detached_sc not in _ATTACHED_SIDECARS.values():
        for k in [k for k, v in _SIDECARS_BY_NAME.items() if v is detached_sc]:
            _SIDECARS_BY_NAME.pop(k, None)
        if _LAST_SIDECAR is detached_sc:
            _LAST_SIDECAR = next(reversed(list(_ATTACHED_SIDECARS.values())), None)


def parse_bga_map(raw: Optional[str]) -> dict[str, str]:
    """Parse BERYL_BGA_MAP from a JSON file path, JSON object string, or `key=path,key2=path2`."""
    if not raw or not raw.strip():
        return {}
    s = raw.strip()
    p = Path(s)
    if p.is_file():
        data = json.loads(p.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError(f"BERYL_BGA_MAP JSON file must map model patterns to .bga paths: {s}")
        return {str(k): str(v) for k, v in data.items()}
    if s.startswith("{"):
        data = json.loads(s)
        return {str(k): str(v) for k, v in data.items()}
    mapping: dict[str, str] = {}
    for entry in s.split(","):
        entry = entry.strip()
        if not entry or "=" not in entry:
            continue
        k, v = entry.split("=", 1)
        mapping[k.strip()] = v.strip()
    return mapping


def resolve_sidecar_for_model(
    model: Any,
    model_name: Optional[str] = None,
    *,
    bga_path: Optional[str] = None,
    bga_map: Optional[dict[str, str]] = None,
) -> Optional[Path]:
    """Resolve the matching `.bga` sidecar path for a loaded MLX model (multi-model safe)."""
    mapping = bga_map if bga_map is not None else parse_bga_map(os.environ.get("BERYL_BGA_MAP"))
    name_str = str(model_name or "")
    name_base = Path(name_str).name if name_str else ""

    # 1. Explicit model-name / substring match in BERYL_BGA_MAP.
    for pat, candidate in mapping.items():
        if pat == "*" or (name_str and (pat == name_str or pat == name_base or pat.lower() in name_str.lower())):
            cp = Path(candidate).expanduser()
            if cp.exists():
                return cp

    # 2. Single-model BERYL_BGA_PATH (file or bundle dir) with automatic geometry compatibility check.
    single = bga_path if bga_path is not None else os.environ.get("BERYL_BGA_PATH")
    if single and single.strip():
        cp = Path(single.strip()).expanduser()
        if cp.exists():
            n_layers, n_embd = _infer_model_dims(model)
            if n_layers is not None:
                dims = probe_artifact_geometry(cp)
                if dims is not None:
                    sc_l, sc_n = dims
                    if sc_l == n_layers and (n_embd is None or sc_n == n_embd):
                        return cp
                    logger.info(
                        "beryl-mlx: BERYL_BGA_PATH (%dL x %dD) skipped for non-matching model %s (%sL x %sD)",
                        sc_l,
                        sc_n,
                        name_str or type(model).__name__,
                        n_layers,
                        n_embd,
                    )
                    return None
            return cp
    return None


def auto_attach_loaded_model(
    model: Any,
    model_name: Optional[str] = None,
    *,
    tokenizer: Any = None,
) -> Optional[MLXBgaSidecar]:
    """Resolve sidecar from environment and attach to `model` if geometry matches."""
    if getattr(model, "_beryl_sidecar", None) is not None:
        sc = getattr(model, "_beryl_sidecar")
        if tokenizer is not None and hasattr(sc, "set_tokenizer"):
            sc.set_tokenizer(tokenizer)
        return sc
    path = resolve_sidecar_for_model(model, model_name=model_name)
    if path is None:
        return None
    per_req = env_bool("BERYL_PER_REQUEST", False)
    default_on = env_bool("BERYL_DEFAULT_GATE", not per_req)
    sidecar = MLXBgaSidecar.from_file(path, default_enabled=default_on, per_request=per_req)
    if tokenizer is not None:
        sidecar.set_tokenizer(tokenizer)
    attach_mlx_model(model, sidecar, model_name=model_name, strict_shape=False)
    return sidecar


def get_sidecar_for_cache(model_name: Optional[str] = None) -> Optional[MLXBgaSidecar]:
    """Lookup attached sidecar by model name (multi-model safe: never pollutes unmatched named models)."""
    if model_name:
        sc = _SIDECARS_BY_NAME.get(str(model_name))
        if sc is not None:
            return sc
        sc = _SIDECARS_BY_NAME.get(Path(str(model_name)).name)
        if sc is not None:
            return sc
        if _SIDECARS_BY_NAME:
            return None
    return _LAST_SIDECAR


def _wrap_loader_fn(fn: Callable) -> Callable:
    if getattr(fn, "_beryl_wrapped", False):
        return fn

    def _wrapped(*args, **kwargs):
        res = fn(*args, **kwargs)
        model_ref = args[0] if args else kwargs.get("path_or_hf_repo") or kwargs.get("model_path")
        model = res[0] if isinstance(res, tuple) and len(res) > 0 else res
        tok = res[1] if isinstance(res, tuple) and len(res) > 1 else None
        if model is not None:
            try:
                auto_attach_loaded_model(
                    model,
                    model_name=str(model_ref) if model_ref else None,
                    tokenizer=tok,
                )
            except Exception as exc:
                logger.warning("beryl-mlx: failed to auto-attach on loader %s: %s", fn.__name__, exc)
        return res

    _wrapped._beryl_wrapped = True
    _wrapped._beryl_orig = fn
    return _wrapped


def wrap_mlx_lm_api_handler(handler_cls: Any) -> bool:
    """Wrap `mlx_lm.server.APIHandler.do_POST` with unified fail-closed Header-OR-Body gating."""
    if handler_cls is None or getattr(handler_cls, "_beryl_post_wrapped", False):
        return False
    orig_do_post = handler_cls.do_POST

    def _beryl_do_post(self, *args, **kwargs):
        hdrs_obj = getattr(self, "headers", None)
        raw_hdrs: list[tuple[bytes, bytes]] = []
        content_len = 0
        if hdrs_obj is not None:
            items = hdrs_obj.items() if hasattr(hdrs_obj, "items") else ()
            for k, v in items:
                raw_hdrs.append((str(k).encode("latin-1", "ignore"), str(v).encode("latin-1", "ignore")))
                if str(k).lower() == "content-length":
                    try:
                        content_len = max(0, int(str(v).strip()))
                    except ValueError:
                        content_len = 0

        raw_body = b""
        payload: Optional[dict[str, Any]] = None
        rfile = getattr(self, "rfile", None)
        if rfile is not None and content_len > 0:
            raw_body = rfile.read(content_len)
            try:
                dec = json.loads(raw_body.decode("utf-8"))
                if isinstance(dec, dict):
                    payload = dec
            except Exception:
                payload = None

        try:
            gate, mutated = resolve_http_gate(
                raw_hdrs,
                payload,
                strip_control_fields=True,
            )
        except GateProtocolError as exc:
            err_bytes = json.dumps(
                {"error": {"message": str(exc), "type": "invalid_request_error"}}
            ).encode("utf-8")
            self.send_response(400)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(err_bytes)))
            self.end_headers()
            self.wfile.write(err_bytes)
            return None

        if rfile is not None and content_len > 0:
            out_bytes = (
                json.dumps(payload, ensure_ascii=False).encode("utf-8")
                if (mutated and payload is not None)
                else raw_body
            )
            self.rfile = io.BytesIO(out_bytes)
            if mutated and hdrs_obj is not None and hasattr(hdrs_obj, "replace_header"):
                try:
                    hdrs_obj.replace_header("Content-Length", str(len(out_bytes)))
                except Exception:
                    pass
            elif mutated and isinstance(hdrs_obj, dict):
                for hk in list(hdrs_obj.keys()):
                    if str(hk).lower() == "content-length":
                        hdrs_obj[hk] = str(len(out_bytes))

        tok = set_request_gate(gate)
        try:
            return orig_do_post(self, *args, **kwargs)
        finally:
            reset_request_gate(tok)

    handler_cls.do_POST = _beryl_do_post
    handler_cls._beryl_post_wrapped = True
    return True


def wrap_mlx_lm_response_generator(rg_cls: Any) -> bool:
    """Propagate per-request gates across `mlx_lm.server.ResponseGenerator`'s queue to `_generation_thread`."""
    if rg_cls is None or getattr(rg_cls, "_beryl_rg_wrapped", False):
        return False
    orig_gen = getattr(rg_cls, "generate", None)
    if not callable(orig_gen):
        return False

    def _beryl_rg_generate(self, request, generation_args, progress_callback=None):
        try:
            setattr(request, "_beryl_gate", get_request_gate())
        except Exception:
            pass
        return orig_gen(self, request, generation_args, progress_callback)

    orig_next = getattr(rg_cls, "_next_request", None)
    if callable(orig_next):
        def _beryl_next_request(self, timeout=None):
            item = orig_next(self, timeout)
            if item is not None and isinstance(item, tuple) and len(item) >= 2:
                req = item[1]
                set_request_gate(getattr(req, "_beryl_gate", None))
            return item

        rg_cls._next_request = _beryl_next_request

    orig_is_batchable = getattr(rg_cls, "_is_batchable", None)
    if callable(orig_is_batchable):
        def _beryl_is_batchable(self, *b_args, **b_kwargs):
            if env_bool("BERYL_PER_REQUEST", False):
                return False
            if any(sc.per_request or sc.has_bop or sc.has_lowrank for sc in _ATTACHED_SIDECARS.values()):
                return False
            return orig_is_batchable(self, *b_args, **b_kwargs)

        rg_cls._is_batchable = _beryl_is_batchable

    rg_cls.generate = _beryl_rg_generate
    rg_cls._beryl_rg_wrapped = True
    return True


def _fn_accepts_kwarg(fn: Callable, name: str) -> bool:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return True
    for param in sig.parameters.values():
        if param.kind == inspect.Parameter.VAR_KEYWORD or param.name == name:
            return True
    return False


def _fn_default_int_param(fn: Callable, name: str) -> Optional[int]:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return None
    param = sig.parameters.get(name)
    if param is not None and isinstance(param.default, int) and not isinstance(param.default, bool):
        return int(param.default)
    return None


def _extract_generate_step_prompt_and_model(
    args: tuple[Any, ...], kwargs: dict[str, Any]
) -> tuple[Any, Any]:
    if len(args) >= 2:
        return args[0], args[1]
    if len(args) == 1:
        return args[0], kwargs.get("model")
    prompt = kwargs.get("prompt")
    if prompt is None:
        prompt = kwargs.get("input_ids")
    return prompt, kwargs.get("model")


def patch_mlx_lm_generate(mod: Any) -> list[str]:
    """Wrap `mlx_lm.generate` / `mlx_vlm.generate` `generate_step` for `<think>`, `BOP1`, and `BRL1`."""
    mod_name = getattr(mod, "__name__", "mlx_lm.generate")
    patched: list[str] = []
    batch_gen_cls = getattr(mod, "BatchGenerator", None)
    if batch_gen_cls is not None and not getattr(batch_gen_cls, "_beryl_bg_wrapped", False):
        orig_bg_init = getattr(batch_gen_cls, "__init__", None)
        if callable(orig_bg_init):
            def _beryl_bg_init(self, model, *b_args, **b_kwargs):
                sc: Optional[MLXBgaSidecar] = getattr(model, "_beryl_sidecar", None)
                if sc is not None and sc.has_bop and sc.effective_gate() != 0:
                    raise RuntimeError(
                        "beryl-mlx stateful BOP1 probes require single-stream generate_step or oMLX; "
                        "mlx_lm.generate.BatchGenerator does not expose per-uid BOP1 logits_processors."
                    )
                return orig_bg_init(self, model, *b_args, **b_kwargs)

            batch_gen_cls.__init__ = _beryl_bg_init
            batch_gen_cls._beryl_bg_wrapped = True
            patched.append(f"{mod_name}.BatchGenerator")

    orig_gen_step = getattr(mod, "generate_step", None)
    if not callable(orig_gen_step) or getattr(orig_gen_step, "_beryl_wrapped", False):
        return patched

    accepts_lp = _fn_accepts_kwarg(orig_gen_step, "logits_processors")
    default_prefill_step = _fn_default_int_param(orig_gen_step, "prefill_step_size")

    def _beryl_generate_step(*args, **kwargs):
        prompt, model = _extract_generate_step_prompt_and_model(args, kwargs)
        lm = getattr(model, "language_model", None) if model is not None else None
        sidecar: Optional[MLXBgaSidecar] = (
            getattr(model, "_beryl_sidecar", None)
            if model is not None
            else None
        )
        if sidecar is None and lm is not None:
            sidecar = getattr(lm, "_beryl_sidecar", None)
        if sidecar is None or sidecar.effective_gate() == 0:
            yield from orig_gen_step(*args, **kwargs)
            return

        if model is not None:
            setattr(model, "_beryl_cache_base_in_think", False)
        if lm is not None:
            setattr(lm, "_beryl_cache_base_in_think", False)

        t_start, t_end = sidecar.think_token_ids
        req_id = f"mlx_{uuid.uuid4().hex[:12]}"
        use_bop_lp = False
        if sidecar.bop is not None and t_end is not None and accepts_lp:
            procs = list(kwargs.get("logits_processors") or ())
            procs.append(
                sidecar.bop.make_logits_processor(
                    t_end,
                    req_id=req_id,
                    think_start_id=t_start,
                    assume_in_think=lambda: bool(
                        (model is not None and getattr(model, "_beryl_cache_base_in_think", False))
                        or (lm is not None and getattr(lm, "_beryl_cache_base_in_think", False))
                    ),
                )
            )
            kwargs = dict(kwargs)
            kwargs["logits_processors"] = procs
            use_bop_lp = True

        prompt_list: list[int] = []
        if prompt is not None:
            raw_p = prompt.tolist() if hasattr(prompt, "tolist") else list(prompt)
            if raw_p and isinstance(raw_p[0], list):
                raw_p = raw_p[0]
            prompt_list = [int(v) for v in raw_p]
        prompt_len = len(prompt_list)
        cur_in_think = infer_mlx_in_think(prompt_list, t_start, t_end, assume_in_think=False)

        raw_step = kwargs.get("prefill_step_size", default_prefill_step)
        prefill_step_size: Optional[int] = (
            int(raw_step) if (isinstance(raw_step, int) and not isinstance(raw_step, bool) and raw_step > 0) else None
        )
        init_embeds = kwargs.get("inputs_embeds")
        vlm_embed_box: list[Optional[int]] = [None]
        if init_embeds is not None:
            e_shape = getattr(init_embeds, "shape", None)
            if isinstance(e_shape, (tuple, list)) and len(e_shape) >= 2 and int(e_shape[1]) > 0:
                vlm_embed_box[0] = int(e_shape[1])

        need_step_resolver = sidecar.has_lowrank or (
            sidecar.bop is not None and t_end is not None and not use_bop_lp
        )
        prefill_consumed = [0]
        emb_consumed = [0]
        init_cache_off: list[Optional[int]] = [None]
        first_fwd = [True]
        prefill_done = [False]
        yielded_any = [False]

        def _gen_step_resolver(
            inp: Any,
            cache: Any = None,
            inputs_embeds: Any = None,
        ) -> ForwardStepContext:
            is_embed_call = inputs_embeds is not None
            shape_src = inputs_embeds if is_embed_call else inp
            shape = getattr(shape_src, "shape", None)
            seqlen = 1
            if isinstance(shape, (tuple, list)):
                if len(shape) >= 2:
                    seqlen = int(shape[1])
                elif len(shape) == 1:
                    seqlen = int(shape[0])

            cache_off: Optional[int] = None
            if cache is not None:
                c0 = cache[0] if (isinstance(cache, (list, tuple)) and len(cache) > 0) else cache
                if c0 is not None and hasattr(c0, "offset"):
                    cache_off = _extract_row_offsets(c0, 1)[0]
            if first_fwd[0]:
                init_cache_off[0] = cache_off
                first_fwd[0] = False

            if yielded_any[0] or prefill_done[0]:
                return ForwardStepContext(
                    request_gate=None,
                    batch_row_gates=None,
                    request_in_think=None,
                    batch_row_in_think=None,
                    batch_req_ids=(req_id,),
                    batch_is_prompt_boundary=(False,),
                    batch_sample_valid=(True,),
                    is_prefill=False,
                )

            total_emb = vlm_embed_box[0]
            vision_expanded = is_embed_call or (prompt_len > 0 and seqlen > prompt_len)
            if total_emb is not None and total_emb > 0:
                # Exact expanded embedding length is known (via `get_input_embeddings` or explicit `inputs_embeds`).
                cache_delta = (
                    max(0, cache_off - init_cache_off[0])
                    if (cache_off is not None and init_cache_off[0] is not None)
                    else 0
                )
                consumed_before = max(cache_delta, emb_consumed[0])
                is_bnd = (consumed_before + seqlen) >= total_emb
                emb_consumed[0] = consumed_before + max(1, seqlen)
                if is_bnd:
                    prefill_done[0] = True
            elif vision_expanded:
                # Vision-expanded chunk without known total length: never compare against raw text `prompt_len`!
                cache_delta = (
                    max(0, cache_off - init_cache_off[0])
                    if (cache_off is not None and init_cache_off[0] is not None)
                    else 0
                )
                emb_consumed[0] = max(cache_delta, emb_consumed[0]) + max(1, seqlen)
                if prefill_step_size is not None:
                    # Intermediate chunks have `seqlen >= prefill_step_size`; only tail chunk `< prefill_step_size` is final.
                    is_bnd = seqlen < prefill_step_size
                    if is_bnd:
                        prefill_done[0] = True
                else:
                    # Cannot confirm non-intermediate chunk -> fail closed on boundary to prevent premature latch.
                    is_bnd = False
            else:
                if prompt_len <= 0 or prefill_consumed[0] + seqlen >= prompt_len:
                    prefill_done[0] = True
                    is_bnd = True
                else:
                    is_bnd = False
                prefill_consumed[0] += max(1, seqlen)

            return ForwardStepContext(
                request_gate=None,
                batch_row_gates=None,
                request_in_think=None,
                batch_row_in_think=None,
                batch_req_ids=(req_id,),
                batch_is_prompt_boundary=(is_bnd,),
                batch_sample_valid=(is_bnd,),
                is_prefill=True,
            )

        _gen_step_resolver._beryl_accepts_cache = True  # type: ignore[attr-defined]
        _gen_step_resolver._beryl_accepts_embeds = True  # type: ignore[attr-defined]

        gen_iter = orig_gen_step(*args, **kwargs)
        try:
            while True:
                tok_th = set_request_in_think(cur_in_think)
                tok_emb = _VLM_EMBED_TOTAL_BOX.set(vlm_embed_box)
                tok_lp = set_bop_logits_processor_active(use_bop_lp) if use_bop_lp else None
                tok_res = (
                    set_forward_context_resolver(_gen_step_resolver)
                    if (need_step_resolver and get_forward_context_resolver() is None)
                    else None
                )
                try:
                    item = next(gen_iter)
                except StopIteration:
                    break
                finally:
                    if tok_res is not None:
                        reset_forward_context_resolver(tok_res)
                    if tok_lp is not None:
                        reset_bop_logits_processor_active(tok_lp)
                    _VLM_EMBED_TOTAL_BOX.reset(tok_emb)
                    reset_request_in_think(tok_th)

                yielded_any[0] = True
                tok_val = item[0] if isinstance(item, tuple) else item
                tid = int(tok_val.item()) if hasattr(tok_val, "item") else int(tok_val)
                if t_end is not None and tid == t_end:
                    cur_in_think = False
                elif t_start is not None and tid == t_start:
                    cur_in_think = True
                yield item
        finally:
            sidecar.clear_lowrank_batch()
            sidecar.finish_request(req_id)

    _beryl_generate_step._beryl_wrapped = True
    _beryl_generate_step._beryl_orig = orig_gen_step
    mod.generate_step = _beryl_generate_step
    patched.append(f"{mod_name}.generate_step")
    return patched


patch_mlx_vlm_generate = patch_mlx_lm_generate


def install_mlx_hooks() -> list[str]:
    """Install zero-fork load, generation, and HTTP server hooks into `mlx_lm` and `mlx_vlm`."""
    installed: list[str] = []

    for mod_name, attrs in (
        ("mlx_lm", ("load",)),
        ("mlx_lm.utils", ("load", "load_model")),
        ("mlx_vlm", ("load",)),
        ("mlx_vlm.utils", ("load", "load_model")),
    ):
        try:
            mod = __import__(mod_name, fromlist=["*"])
        except Exception:
            continue
        for attr in attrs:
            fn = getattr(mod, attr, None)
            if callable(fn) and not getattr(fn, "_beryl_wrapped", False):
                setattr(mod, attr, _wrap_loader_fn(fn))
                installed.append(f"{mod_name}.{attr}")

    for gen_mod_name in ("mlx_lm.generate", "mlx_vlm.generate"):
        try:
            gen_mod = __import__(gen_mod_name, fromlist=["*"])
            installed.extend(patch_mlx_lm_generate(gen_mod))
        except Exception:
            pass

    try:
        import mlx_lm.server as mlx_srv

        if env_bool("BERYL_PER_REQUEST", False):
            if wrap_mlx_lm_api_handler(getattr(mlx_srv, "APIHandler", None)):
                installed.append("mlx_lm.server.APIHandler.do_POST")
        if wrap_mlx_lm_response_generator(getattr(mlx_srv, "ResponseGenerator", None)):
            installed.append("mlx_lm.server.ResponseGenerator")
    except Exception:
        pass

    return installed
