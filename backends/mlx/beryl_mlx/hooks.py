"""Architecture-agnostic MLX model attachment and zero-fork mlx-lm / mlx-vlm hooks."""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any, Callable, Optional, Sequence
import weakref

import mlx.core as mx

from beryl.bundle import probe_artifact_geometry
from .sidecar import (
    MLXBgaSidecar,
    env_bool,
    reset_request_gate,
    set_request_gate,
)

logger = logging.getLogger("beryl.mlx")

# Global registry: id(model) / model_name -> attached MLXBgaSidecar (used by oMLX cache salt).
# Note: mlx.nn.Module subclasses dict and is unhashable, so we key by id(model) + weakref.finalize.
_ATTACHED_SIDECARS: dict[int, MLXBgaSidecar] = {}
_SIDECARS_BY_NAME: dict[str, MLXBgaSidecar] = {}
_LAST_SIDECAR: Optional[MLXBgaSidecar] = None

# Cache of dynamically generated subclasses keyed by (orig_cls, kind).
_SUBCLASS_CACHE: dict[tuple[type, str], type] = {}

_ATTN_ATTRS = ("self_attn", "linear_attn", "attn", "attention", "mixer", "ssm")
_FFN_ATTRS = ("mlp", "block_sparse_moe", "moe", "feed_forward", "ffn")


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
            if mod is None:
                continue
            site = 2 * layer_idx + sub_idx
            # Hook every site when hot_reload is active so newly activated sites take effect immediately.
            if not do_hot_reload and not sidecar.site_active(site):
                continue
            setattr(mod, "_beryl_sidecar", sidecar)
            setattr(mod, "_beryl_site", site)
            _wrap_instance_class(mod, "site", _site_call)
            hooked_mods.append(mod)
            n_sites_hooked += 1

    setattr(model, "_beryl_hooked_modules", hooked_mods)
    setattr(model, "_beryl_sidecar", sidecar)
    mid = id(model)
    _ATTACHED_SIDECARS[mid] = sidecar
    try:
        weakref.finalize(model, _ATTACHED_SIDECARS.pop, mid, None)
    except TypeError:
        pass
    if model_name:
        _SIDECARS_BY_NAME[str(model_name)] = sidecar
        _SIDECARS_BY_NAME[Path(str(model_name)).name] = sidecar
    _LAST_SIDECAR = sidecar

    logger.info(
        "beryl-mlx: attached v%d sidecar (%dL x %dD, %d axes, %d/%d active sites) to %s",
        sidecar.version,
        sidecar.n_layers,
        sidecar.n_embd,
        sidecar.n_axes,
        n_sites_hooked,
        sidecar.n_sites,
        model_name or type(model).__name__,
    )
    return n_sites_hooked


def detach_mlx_model(model: Any) -> None:
    """Restore original MLX module classes and remove attached Beryl sidecar state."""
    hooked = getattr(model, "_beryl_hooked_modules", None)
    if hooked:
        for mod in hooked:
            orig_cls = getattr(type(mod), "_beryl_orig_cls", None)
            if orig_cls is not None:
                mod.__class__ = orig_cls
            for attr in ("_beryl_sidecar", "_beryl_site", "_beryl_l0_sidecar", "_beryl_hot_reload"):
                if hasattr(mod, attr):
                    delattr(mod, attr)
        delattr(model, "_beryl_hooked_modules")
    if hasattr(model, "_beryl_sidecar"):
        delattr(model, "_beryl_sidecar")
    _ATTACHED_SIDECARS.pop(id(model), None)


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
    """Lookup attached sidecar by model name (used for KV / prefix cache salting)."""
    if model_name:
        sc = _SIDECARS_BY_NAME.get(str(model_name))
        if sc is not None:
            return sc
        sc = _SIDECARS_BY_NAME.get(Path(str(model_name)).name)
        if sc is not None:
            return sc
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


def install_mlx_hooks() -> list[str]:
    """Install zero-fork load hooks into `mlx_lm` and `mlx_vlm` if installed."""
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

    # Optional per-request gate hook on mlx_lm.server.APIHandler.do_POST.
    if env_bool("BERYL_PER_REQUEST", False):
        try:
            import mlx_lm.server as mlx_srv

            handler_cls = getattr(mlx_srv, "APIHandler", None)
            if handler_cls is not None and not getattr(handler_cls, "_beryl_post_wrapped", False):
                orig_do_post = handler_cls.do_POST

                def _beryl_do_post(self, *args, **kwargs):
                    hdr = self.headers.get("X-Beryl-Gate") if getattr(self, "headers", None) else None
                    gate: Optional[int] = None
                    if hdr is not None:
                        v = hdr.strip()
                        if v in ("0", "1"):
                            gate = int(v)
                    tok = set_request_gate(gate)
                    try:
                        return orig_do_post(self, *args, **kwargs)
                    finally:
                        reset_request_gate(tok)

                handler_cls.do_POST = _beryl_do_post
                handler_cls._beryl_post_wrapped = True
                installed.append("mlx_lm.server.APIHandler.do_POST")
        except Exception:
            pass

    return installed
