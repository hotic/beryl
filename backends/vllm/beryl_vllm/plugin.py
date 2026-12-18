"""Out-of-tree vLLM v1 plugin for Beryl `.bga` runtime sidecars.

Integration requires ZERO modification to vLLM source files:
  - Auto-discovered via the official ``vllm.general_plugins`` entry point
    (``beryl = "beryl_vllm:register"``) whenever ``BERYL_BGA_PATH`` is set.
  - Loads a single `.bga` container (directional axes and/or embedded read-only probe)
    through the single `BERYL_BGA_PATH` variable.
  - Registers ``torch.ops.beryl.apply_site`` via ``torch.library.custom_op`` (with
    ``register_fake``) so ``torch.compile`` / Inductor and vLLM Piecewise/Full CUDA
    Graphs execute Beryl's fixed-address Triton ``BGX3`` kernel with zero graph breaks.
  - Hooks ``GPUModelRunner.load_model`` to attach per-layer Attention (site ``2*l``)
    and MLP/FFN (site ``2*l + 1``) post-AllReduce, pre-residual-add hooks across
    Llama, Qwen2/3/3.5, Gemma, DeepSeek, Mistral, and Mixtral architectures.
  - Hooks ``GPUModelRunner._prepare_inputs`` to compute exact per-token ``TokenGate``
    bitmasks and clean up per-request probe trackers on finished requests.
  - Stamps content-hashed ``cache_salt`` (``__beryl_gate:1:<residual_digest>__``)
    and supports unified HTTP Header-OR-Body gating (HTTP 400 on conflict).
"""

from __future__ import annotations

import contextvars
import hashlib
import json
import os
from pathlib import Path
import socket
import sys
import threading
from typing import Any, Callable, Mapping, Sequence

import torch
import torch.nn as nn

try:
    from beryl.bundle import load_bundle
    from beryl.format import StageMask, TokenGate
    from beryl.http_gate import (
        CACHE_SALT_GATE0 as CACHE_SALT_GATE0,
        CACHE_SALT_GATE1 as CACHE_SALT_GATE1,
        DEFAULT_GATE_FIELD,
        DEFAULT_GATE_HEADER,
        PROVENANCE_CHAT_TEMPLATE,
        PROVENANCE_UNKNOWN,
        GateProtocolError,
        compose_cache_salt,
        compute_prompt_identity_hash,
        make_cache_salt as make_cache_salt,
        parse_cache_salt_gate,
        parse_cache_salt_tail_tokens,
        parse_prefill_tail_spec,
        resolve_http_gate,
        resolve_prefill_tail_tokens,
    )
    from beryl_triton.bop_sidecar import resolve_think_close_seq, resolve_think_token_ids
    from beryl_triton.sglang_protocol import (
        env_bga_map,
        env_has_bga_config,
        infer_in_think_reverse,
        parse_bga_map,
        resolve_bga_path_for_model,
        truncate_spec_tokens_at_think_close,
    )
    from beryl_triton.sidecar import BGARuntimeSidecar, _canonical_device
except ImportError:
    # Editable monorepo fallback when running directly from source tree without pip install.
    _THIS = Path(__file__).resolve()
    if len(_THIS.parents) > 3 and (_THIS.parents[3] / "python" / "beryl").is_dir():
        for _rel in ("python", "backends/triton"):
            _cand = _THIS.parents[3] / _rel
            if _cand.is_dir() and str(_cand) not in sys.path:
                sys.path.insert(0, str(_cand))
    from beryl.bundle import load_bundle
    from beryl.format import StageMask, TokenGate
    from beryl.http_gate import (
        CACHE_SALT_GATE0 as CACHE_SALT_GATE0,
        CACHE_SALT_GATE1 as CACHE_SALT_GATE1,
        DEFAULT_GATE_FIELD,
        DEFAULT_GATE_HEADER,
        PROVENANCE_CHAT_TEMPLATE,
        PROVENANCE_UNKNOWN,
        GateProtocolError,
        compose_cache_salt,
        compute_prompt_identity_hash,
        make_cache_salt as make_cache_salt,
        parse_cache_salt_gate,
        parse_cache_salt_tail_tokens,
        parse_prefill_tail_spec,
        resolve_http_gate,
        resolve_prefill_tail_tokens,
    )
    from beryl_triton.bop_sidecar import resolve_think_close_seq, resolve_think_token_ids
    from beryl_triton.sglang_protocol import (
        env_bga_map,
        env_has_bga_config,
        infer_in_think_reverse,
        parse_bga_map,
        resolve_bga_path_for_model,
        truncate_spec_tokens_at_think_close,
    )
    from beryl_triton.sidecar import BGARuntimeSidecar, _canonical_device

_TRUE_STRS = frozenset({"1", "true", "yes", "on"})
_PER_REQ_MODES = frozenset({"per_request", "per-request", "request"})
_GENERATION_SUFFIXES = ("/chat/completions", "/completions", "/messages", "/responses")

_ATTN_ATTRS = ("self_attn", "linear_attn", "attn", "mixer", "attention")
_MLP_ATTRS = ("mlp", "feed_forward", "block_sparse_moe", "ffn")
_NON_DECODER_PATH_TOKENS = frozenset({
    "encoder",
    "vision_tower",
    "vision_model",
    "visual",
    "audio_tower",
    "projector",
    "multi_modal_projector",
})

_CURRENT_REQ_GATE: contextvars.ContextVar[int | None] = contextvars.ContextVar(
    "beryl_vllm_req_gate", default=None
)
_CURRENT_REQ_PROVENANCE: contextvars.ContextVar[str] = contextvars.ContextVar(
    "beryl_vllm_req_provenance", default=PROVENANCE_UNKNOWN
)

_STATE: dict[str, Any] = {
    "registered": False,
    "custom_op_registered": False,
    "sidecars": {},          # canonical device str -> BGARuntimeSidecar
    "model_name": None,
    "bound_bga_path": None,  # path bound to the currently loaded model (never pre-populated from MAP precheck)
    "digest_by_path": {},    # path_str -> residual_digest | None
    "meta_by_path": {},      # path_str -> (is_stage_sensitive, has_lowrank)
    "sites_sig_by_path": {},  # path_str -> deterministic active-site topology key for torch.compile cache
    "telemetry_started": False,
    "req_gate_by_id": {},    # req_id -> 0 | 1
    "req_tail_k_by_id": {},  # req_id -> int
    "kmp_matched_by_req": {},  # req_id -> int KMP prefix state for multi-token </think>
    "v2_req_tokens": {},     # req_id -> list[int] CPU token mirror for GPUModelRunnerV2
    "active_v2_runner": None,
    "engine_tokenizer": None,
    "resolved_think_ids": None,        # (think_start_id, think_end_id) | None
    "resolved_think_close_seq": None,  # tuple[int, ...] | None
    "last_batch_req_ids": [],
    "last_batch_score_rows": [],
    "last_batch_in_think": None,
    "last_batch_sample_valid": None,
    "bop_applied_for_logits_id": None,
    "kmp_applied_for_output_id": None,
    "patched_runner": False,
    "patched_runner_v2": False,
    "patched_compile_hash": False,
    "patched_processor": False,
    "patched_api_server": False,
}


def _env_lower(name: str) -> str:
    return os.environ.get(name, "").strip().lower()


def env_bga_path() -> str:
    return os.environ.get("BERYL_BGA_PATH", "").strip()


def env_per_request() -> bool:
    return _env_lower("BERYL_PER_REQUEST") in _TRUE_STRS or _env_lower("BERYL_MODE") in _PER_REQ_MODES


def env_default_gate() -> int:
    raw = _env_lower("BERYL_DEFAULT_GATE")
    if raw in ("0", "false", "off", "no", "stock"):
        return 0
    if raw in ("1", "true", "on", "yes", "beryl"):
        return 1
    return 0 if env_per_request() else 1


def env_tp_sync_mode() -> str:
    return _env_lower("BERYL_TP_SYNC") or "rank0_coeff"


def env_telemetry_sock() -> str:
    return os.environ.get("BERYL_TELEMETRY_SOCK", "").strip()


def env_header_name() -> str:
    return _env_lower("BERYL_GATE_HEADER") or DEFAULT_GATE_HEADER


def env_body_field() -> str:
    return os.environ.get("BERYL_GATE_FIELD", "").strip() or DEFAULT_GATE_FIELD


def _infer_vllm_model_name(obj: Any) -> str | None:
    if obj is None:
        return None
    m_cfg = getattr(obj, "model_config", None) or getattr(
        getattr(obj, "vllm_config", None), "model_config", None
    )
    for cand in (
        getattr(m_cfg, "served_model_name", None) if m_cfg is not None else None,
        getattr(m_cfg, "model", None) if m_cfg is not None else None,
        getattr(getattr(getattr(obj, "model", None), "config", None), "_name_or_path", None),
        getattr(getattr(obj, "config", None), "_name_or_path", None),
    ):
        if isinstance(cand, str) and cand.strip():
            return cand.strip()
    return None


def _active_bga_path(
    model_name: str | None = None,
    *,
    n_layers: int | None = None,
    n_embd: int | None = None,
    strict_map: bool = False,
) -> str | None:
    """Resolve the `.bga` path bound to the active model without falling back to unrelated MAP entries."""
    eff_name = model_name or _STATE.get("model_name")
    if eff_name is not None:
        path = resolve_bga_path_for_model(model_name=eff_name)
        if path:
            _STATE["bound_bga_path"] = path
            return path
        _STATE["bound_bga_path"] = None
        if strict_map and env_per_request() and env_bga_map():
            raise RuntimeError(
                f"[beryl-vllm] Model {eff_name!r} did not match any entry in BERYL_BGA_MAP "
                "under BERYL_PER_REQUEST=1."
            )
        return None

    bound = _STATE.get("bound_bga_path")
    if isinstance(bound, str) and bound:
        return bound

    path = resolve_bga_path_for_model(model_name=None, n_layers=n_layers, n_embd=n_embd)
    if path:
        _STATE["bound_bga_path"] = path
    return path


def _load_bundle_meta(bga_path: str | None = None) -> tuple[str | None, bool, bool]:
    path = bga_path if bga_path is not None else (_active_bga_path() or "")
    if not path:
        return None, False, False
    if path in _STATE["digest_by_path"] and path in _STATE["meta_by_path"]:
        st_sens, has_lr = _STATE["meta_by_path"][path]
        return _STATE["digest_by_path"][path], st_sens, has_lr
    for sc in _STATE["sidecars"].values():
        if str(sc.path) == path:
            _STATE["digest_by_path"][path] = sc.residual_digest
            _STATE["meta_by_path"][path] = (sc.is_stage_sensitive, sc.has_lowrank)
            return sc.residual_digest, sc.is_stage_sensitive, sc.has_lowrank
    try:
        bundle = load_bundle(path, require_stateless=True)
        _STATE["digest_by_path"][path] = bundle.residual_digest
        _STATE["meta_by_path"][path] = (bundle.is_stage_sensitive, bundle.has_lowrank)
        return bundle.residual_digest, bundle.is_stage_sensitive, bundle.has_lowrank
    except Exception:
        return None, True, False


def current_residual_digest(bga_path: str | None = None) -> str | None:
    """Return cached 12-hex residual-only digest for the active Beryl artifact (None for probe-only)."""
    digest, _, _ = _load_bundle_meta(bga_path)
    return digest


def _resolve_tp_info() -> tuple[int, int, Any]:
    try:
        from vllm.distributed import (
            get_tensor_model_parallel_group,
            get_tensor_model_parallel_rank,
            get_tensor_model_parallel_world_size,
        )

        tp_size = int(get_tensor_model_parallel_world_size())
        if tp_size > 1:
            grp = get_tensor_model_parallel_group()
            pg = getattr(grp, "device_group", grp)
            return tp_size, int(get_tensor_model_parallel_rank()), pg
    except Exception:
        pass
    return 1, 0, None


def _bundle_uses_think_or_bop(bga_path: str | None = None) -> bool:
    path = bga_path if bga_path is not None else (_active_bga_path() or "")
    if not path:
        return False
    for sc in _STATE["sidecars"].values():
        if str(sc.path) == path:
            if sc.has_bop:
                return True
            tbl = sc.table
            if tbl is None:
                return False
            if any(am.think_only for am in (tbl.axis_modes or ())):
                return True
            return any(
                (int(m) & int(StageMask.THINK)) != (int(m) & int(StageMask.ANSWER))
                for m in (tbl.axis_stage_masks or ())
            )
    try:
        bundle = load_bundle(path, require_stateless=True)
    except Exception:
        return True
    if bundle.bop is not None:
        return True
    if bundle.sidecar is None:
        return False
    if any(am.think_only for am in (bundle.sidecar.axis_modes or ())):
        return True
    return any(
        (int(m) & int(StageMask.THINK)) != (int(m) & int(StageMask.ANSWER))
        for m in (bundle.sidecar.axis_stage_masks or ())
    )


def _assert_vllm_supported_parallelism(runner: Any = None) -> None:
    try:
        from vllm.distributed import get_pp_group

        pp_size = int(get_pp_group().world_size)
        if pp_size > 1:
            raise RuntimeError(
                f"[beryl-vllm] Pipeline Parallelism (pp_size={pp_size} > 1) is unsupported; "
                "BGX3 cross-layer consensus, BOP1, and BRL1 require all 2*L sites on one worker."
            )
    except RuntimeError:
        raise
    except Exception:
        pass
    vllm_cfg = getattr(runner, "vllm_config", None)
    p_cfg = getattr(runner, "parallel_config", None) or getattr(vllm_cfg, "parallel_config", None)
    if p_cfg is not None:
        pp_cfg = int(getattr(p_cfg, "pipeline_parallel_size", 1) or 1)
        if pp_cfg > 1:
            raise RuntimeError(
                f"[beryl-vllm] Pipeline Parallelism (pipeline_parallel_size={pp_cfg} > 1) is unsupported."
            )
        if bool(getattr(p_cfg, "enable_sequence_parallelism", False)):
            raise RuntimeError(
                "[beryl-vllm] Sequence Parallelism (enable_sequence_parallelism=True) is unsupported."
            )
    c_cfg = getattr(vllm_cfg, "compilation_config", None)
    pass_cfg = getattr(c_cfg, "pass_config", None) if c_cfg is not None else None
    if pass_cfg is not None and (
        bool(getattr(pass_cfg, "enable_sequence_parallelism", False))
        or bool(getattr(pass_cfg, "enable_sp", False))
    ):
        raise RuntimeError(
            "[beryl-vllm] Sequence Parallelism (PassConfig enable_sp / enable_sequence_parallelism) is unsupported."
        )
    sched_cfg = getattr(runner, "scheduler_config", None) or getattr(vllm_cfg, "scheduler_config", None)
    if (
        sched_cfg is not None
        and bool(getattr(sched_cfg, "async_scheduling", False))
        and _bundle_uses_think_or_bop()
    ):
        raise RuntimeError(
            "[beryl-vllm] async_scheduling is unsupported with <think>-stage or BOP1 artifacts; "
            "launch vLLM with --no-async-scheduling."
        )


def _resolve_runner_think_ids(runner: Any) -> tuple[int | None, int | None]:
    tok = getattr(runner, "tokenizer", None)
    if tok is None:
        tok = _STATE.get("engine_tokenizer")
    t_start, t_end = resolve_think_token_ids(tok)
    if t_end is not None:
        return t_start, t_end
    cached = _STATE.get("resolved_think_ids")
    if cached is not None:
        return cached
    m_cfg = getattr(runner, "model_config", None) or getattr(
        getattr(runner, "vllm_config", None), "model_config", None
    )
    tok_name = getattr(m_cfg, "tokenizer", None) or getattr(m_cfg, "model", None)
    if tok_name:
        try:
            from transformers import AutoTokenizer  # type: ignore[import-untyped]

            trust = bool(getattr(m_cfg, "trust_remote_code", False))
            loaded = AutoTokenizer.from_pretrained(
                tok_name, local_files_only=True, trust_remote_code=trust
            )
            _STATE["engine_tokenizer"] = loaded
            res = resolve_think_token_ids(loaded)
            _STATE["resolved_think_ids"] = res
            return res
        except Exception:
            pass
    _STATE["resolved_think_ids"] = (None, None)
    return None, None


def _resolve_runner_think_close_seq(runner: Any) -> tuple[int, ...] | None:
    tok = getattr(runner, "tokenizer", None)
    if tok is None:
        tok = _STATE.get("engine_tokenizer")
    seq = resolve_think_close_seq(tok)
    if seq is not None:
        _STATE["resolved_think_close_seq"] = seq
        return seq
    cached = _STATE.get("resolved_think_close_seq")
    return cached if isinstance(cached, tuple) else None


def _start_telemetry_server_once() -> None:
    sock_path = env_telemetry_sock()
    if not sock_path or _STATE["telemetry_started"]:
        return
    _STATE["telemetry_started"] = True

    def _serve() -> None:
        try:
            Path(sock_path).unlink(missing_ok=True)
        except OSError:
            pass
        srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            srv.bind(sock_path)
            srv.listen(8)
        except OSError as exc:
            print(f"[beryl-vllm] telemetry bind failed ({sock_path}): {exc}", flush=True)
            return
        while True:
            try:
                conn, _ = srv.accept()
            except OSError:
                break
            try:
                cmd = conn.recv(64).decode("utf-8", errors="ignore").strip().upper()
                scs = list(_STATE["sidecars"].values())
                if cmd == "RESET":
                    for sc in scs:
                        sc.reset_telemetry()
                    resp = {"ok": True}
                else:
                    resp = {"ok": True, "devices": {k: sc.get_telemetry() for k, sc in _STATE["sidecars"].items()}}
                conn.sendall((json.dumps(resp) + "\n").encode("utf-8"))
            except Exception as exc:
                try:
                    conn.sendall((json.dumps({"ok": False, "error": str(exc)}) + "\n").encode("utf-8"))
                except Exception:
                    pass
            finally:
                conn.close()

    threading.Thread(target=_serve, daemon=True, name="beryl-vllm-telemetry").start()


def get_or_create_sidecar(
    device: torch.device | str,
    *,
    bga_path: str | None = None,
    model_name: str | None = None,
    per_request_gate: bool | None = None,
) -> BGARuntimeSidecar | None:
    """Return or lazily initialize the persistent device-resident BGA/BOP sidecar."""
    path = bga_path if bga_path is not None else _active_bga_path(model_name=model_name)
    if not path:
        return None
    dev = _canonical_device(device)
    key = str(dev)
    sc = _STATE["sidecars"].get(key)
    if sc is None:
        # Always allocate per-token gate mask when BGX3 stage gating or per-request mode is active.
        use_token_gate = True if per_request_gate is None else bool(per_request_gate)
        sc = BGARuntimeSidecar(
            path,
            device=dev,
            per_request_gate=use_token_gate,
            telemetry=(_env_lower("BERYL_TELEMETRY") in _TRUE_STRS or bool(env_telemetry_sock())),
            hot_reload=None,
        )
        _STATE["sidecars"][key] = sc
        _STATE["digest_by_path"][path] = sc.residual_digest
        _STATE["meta_by_path"][path] = (sc.is_stage_sensitive, sc.has_lowrank)
        _start_telemetry_server_once()
    return sc


def _ensure_custom_op_registered() -> None:
    """Register `torch.ops.beryl.apply_site` for zero-graph-break torch.compile & CUDA Graph."""
    if _STATE["custom_op_registered"]:
        return
    if hasattr(torch.ops, "beryl") and hasattr(torch.ops.beryl, "apply_site"):
        _STATE["custom_op_registered"] = True
        return

    @torch.library.custom_op("beryl::apply_site", mutates_args=("hidden_states",))
    def _apply_site_op(hidden_states: torch.Tensor, site: int) -> None:
        sc = _STATE["sidecars"].get(str(_canonical_device(hidden_states.device)))
        if sc is None:
            sc = get_or_create_sidecar(hidden_states.device)
        if sc is None or not sc.enabled:
            return
        tp_size, tp_rank, tp_grp = _resolve_tp_info()
        sc.apply_site(
            hidden_states,
            int(site),
            tp_size=tp_size,
            tp_rank=tp_rank,
            tp_group=tp_grp,
            tp_sync_mode=env_tp_sync_mode(),
        )

    @_apply_site_op.register_fake
    def _apply_site_fake(hidden_states: torch.Tensor, site: int) -> None:
        return None

    _STATE["custom_op_registered"] = True


def _extract_hidden_tensor(output: Any) -> torch.Tensor | None:
    if isinstance(output, torch.Tensor):
        return output
    if isinstance(output, (tuple, list)) and len(output) > 0 and isinstance(output[0], torch.Tensor):
        return output[0]
    return None


def discover_decoder_layers(model: nn.Module) -> list[nn.Module]:
    """Locate the ordered list of transformer decoder layers across common vLLM model layouts."""
    cfg = getattr(model, "config", None)
    if cfg is not None and bool(getattr(cfg, "is_encoder_decoder", False)):
        raise ValueError(
            f"[beryl-vllm] Encoder-decoder architecture {type(model).__name__} is unsupported."
        )
    if getattr(model, "language_model", None) is None:
        if getattr(model, "encoder", None) is not None and getattr(model, "decoder", None) is not None:
            raise ValueError(
                f"[beryl-vllm] Encoder-decoder architecture {type(model).__name__} is unsupported."
            )
        inner = getattr(model, "model", None)
        if (
            inner is not None
            and getattr(inner, "encoder", None) is not None
            and getattr(inner, "decoder", None) is not None
        ):
            raise ValueError(
                f"[beryl-vllm] Encoder-decoder architecture {type(model).__name__} is unsupported."
            )

    candidates = [
        ("model", "layers"),
        ("language_model", "model", "layers"),
        ("language_model", "layers"),
        ("transformer", "h"),
        ("transformer", "layers"),
        ("gpt_neox", "layers"),
        ("layers",),
    ]
    for path in candidates:
        cur: Any = model
        ok = True
        for attr in path:
            cur = getattr(cur, attr, None)
            if cur is None:
                ok = False
                break
        if ok and isinstance(cur, (nn.ModuleList, list, tuple)) and len(cur) > 0:
            return list(cur)

    best: list[nn.Module] = []
    for mod_name, mod in model.named_modules():
        parts = {p.lower() for p in mod_name.split(".") if p}
        if parts & _NON_DECODER_PATH_TOKENS:
            continue
        if isinstance(mod, nn.ModuleList) and len(mod) > len(best):
            first = mod[0]
            if any(hasattr(first, a) for a in _ATTN_ATTRS) or any(hasattr(first, m) for m in _MLP_ATTRS):
                best = list(mod)
    return best


def _find_child(layer: nn.Module, names: Sequence[str]) -> nn.Module | None:
    for name in names:
        sub = getattr(layer, name, None)
        if isinstance(sub, nn.Module):
            return sub
    return None


def _sublayer_defers_tp_allreduce(submod: nn.Module) -> bool:
    if getattr(submod, "reduce_results", True) is False:
        return True
    for proj_name in ("o_proj", "out_proj", "down_proj", "c_proj", "dense_4h_to_h"):
        proj = getattr(submod, proj_name, None)
        if proj is not None and getattr(proj, "reduce_results", True) is False:
            return True
    return False


def attach_beryl_to_model(
    model: nn.Module,
    sidecar: BGARuntimeSidecar,
    *,
    use_custom_op: bool = True,
) -> list[Any]:
    """Attach zero-fork Attention (``2*l``) and MLP (``2*l+1``) hooks to ``model``.

    Covers directional `.bga` sites, read-only `BOP1` sites, and `BRL1` low-rank sites.
    Prioritizes Gemma 2/3 sandwich post-norms (`post_attention_layernorm` / `post_feedforward_layernorm`)
    so interventions always sit after sublayer AllReduce and right before residual addition.
    """
    if getattr(model, "_beryl_hooks_attached", False):
        return list(getattr(model, "_beryl_hook_handles", []))

    layers = discover_decoder_layers(model)
    if not layers:
        raise RuntimeError(f"[beryl-vllm] Could not discover decoder layers on {type(model).__name__}")
    if len(layers) != sidecar.n_layers:
        raise RuntimeError(
            f"[beryl-vllm] Layer count mismatch on {type(model).__name__}: "
            f"model has {len(layers)} layers, artifact expects {sidecar.n_layers} "
            "(note: Pipeline Parallelism pp_size > 1 is unsupported)."
        )

    _STATE["sidecars"][str(_canonical_device(sidecar.device))] = sidecar
    if use_custom_op:
        _ensure_custom_op_registered()

    tp_size, _, _ = _resolve_tp_info()
    handles: list[Any] = []
    n_sites = sidecar.n_sites

    def _make_hook(site_id: int):
        def _hook(_mod: nn.Module, _inp: Any, out: Any) -> Any:
            h = _extract_hidden_tensor(out)
            if h is not None and h.ndim >= 2 and h.shape[0] > 0:
                if use_custom_op:
                    torch.ops.beryl.apply_site(h, site_id)
                else:
                    sidecar.apply_site(h, site_id)
            return out

        return _hook

    for layer_idx, layer in enumerate(layers):
        attn_site = 2 * layer_idx
        mlp_site = 2 * layer_idx + 1
        is_sandwich = isinstance(
            getattr(layer, "post_attention_layernorm", None), nn.Module
        ) and isinstance(getattr(layer, "pre_feedforward_layernorm", None), nn.Module)
        raw_attn = _find_child(layer, _ATTN_ATTRS)
        raw_mlp = _find_child(layer, _MLP_ATTRS)
        attn_mod = getattr(layer, "post_attention_layernorm", None) if is_sandwich else raw_attn
        post_ffn = getattr(layer, "post_feedforward_layernorm", None)
        mlp_mod = post_ffn if (is_sandwich and isinstance(post_ffn, nn.Module)) else raw_mlp

        if attn_site < n_sites and sidecar.site_active(attn_site):
            if attn_mod is None:
                raise RuntimeError(
                    f"[beryl-vllm] Could not resolve attention submodule for active site {attn_site} "
                    f"on {type(layer).__name__}."
                )
            if tp_size > 1 and attn_mod is raw_attn and raw_attn is not None and _sublayer_defers_tp_allreduce(raw_attn):
                raise RuntimeError(
                    f"[beryl-vllm] Refused to hook {type(layer).__name__} site {attn_site}: "
                    "attention sublayer sets reduce_results=False under TP > 1."
                )
            handles.append(attn_mod.register_forward_hook(_make_hook(attn_site)))

        if mlp_site < n_sites and sidecar.site_active(mlp_site):
            if mlp_mod is None:
                raise RuntimeError(
                    f"[beryl-vllm] Could not resolve MLP/MoE submodule for active site {mlp_site} "
                    f"on {type(layer).__name__}."
                )
            if tp_size > 1 and mlp_mod is raw_mlp and raw_mlp is not None and _sublayer_defers_tp_allreduce(raw_mlp):
                raise RuntimeError(
                    f"[beryl-vllm] Refused to hook {type(layer).__name__} site {mlp_site}: "
                    "MLP/MoE sublayer sets reduce_results=False under TP > 1."
                )
            handles.append(mlp_mod.register_forward_hook(_make_hook(mlp_site)))

    if any(sidecar.active_sites) and len(handles) == 0:
        raise RuntimeError(
            f"[beryl-vllm] Attached 0 hooks on {type(model).__name__} despite active artifact sites."
        )

    model._beryl_hooks_attached = True  # type: ignore[attr-defined]
    model._beryl_hook_handles = handles  # type: ignore[attr-defined]
    return handles


def _infer_in_think_from_ids(
    token_ids: Sequence[int],
    think_start_id: int | None,
    think_end_id: int | None,
    think_close_seq: Sequence[int] | None = None,
) -> bool:
    return infer_in_think_reverse((), token_ids, think_start_id, think_end_id, think_close_seq)


def _resolve_vllm_in_think_flags(
    input_batch: Any,
    req_ids: Sequence[str],
    think_start_id: int | None,
    think_end_id: int | None,
    think_close_seq: Sequence[int] | None = None,
) -> list[bool]:
    """Infer per-request `<think>` active state from vLLM's `input_batch` (single-token or KMP)."""
    if input_batch is None or not req_ids:
        return [False] * len(req_ids)

    req_out_map = getattr(input_batch, "req_output_token_ids", None)
    idx_map = getattr(input_batch, "req_id_to_index", None)
    tok_cpu = getattr(input_batch, "token_ids_cpu", None)
    n_prompt_arr = getattr(input_batch, "num_prompt_tokens", None)
    n_tok_arr = getattr(input_batch, "num_tokens_no_spec", None)
    if n_tok_arr is None:
        n_tok_arr = getattr(input_batch, "num_tokens", None)

    flags: list[bool] = []
    for idx, rid in enumerate(req_ids):
        out_ids: Sequence[int] | None = None
        prompt_seq: Sequence[int] = ()
        if tok_cpu is not None and n_prompt_arr is not None:
            r_idx = idx_map[rid] if isinstance(idx_map, Mapping) and rid in idx_map else idx
            try:
                p_len = int(n_prompt_arr[r_idx])
                if p_len > 0:
                    prompt_seq = tok_cpu[r_idx, :p_len]
            except Exception:
                prompt_seq = ()

        if isinstance(req_out_map, Mapping) and rid in req_out_map:
            cand = req_out_map[rid]
            if isinstance(cand, (list, tuple)):
                out_ids = cand
        elif (
            tok_cpu is not None
            and n_prompt_arr is not None
            and n_tok_arr is not None
        ):
            r_idx = idx_map[rid] if isinstance(idx_map, Mapping) and rid in idx_map else idx
            try:
                p_len = int(n_prompt_arr[r_idx])
                t_len = int(n_tok_arr[r_idx])
                if t_len > p_len:
                    out_ids = tok_cpu[r_idx, p_len:t_len]
                elif t_len == p_len:
                    out_ids = ()
            except Exception:
                out_ids = None

        if out_ids is None:
            flags.append(False)
        else:
            flags.append(
                infer_in_think_reverse(prompt_seq, out_ids, think_start_id, think_end_id, think_close_seq)
            )
    return flags


def apply_bop_to_logits(
    sidecar: BGARuntimeSidecar,
    logits: torch.Tensor,
    req_ids: Sequence[str],
    *,
    think_end_id: int,
    in_think_flags: Sequence[bool] | None = None,
    req_gates: Mapping[str, int] | Sequence[int] | None = None,
    default_gate: int = 1,
    score_row_indices: Sequence[int] | None = None,
    sample_valid_flags: Sequence[bool] | None = None,
) -> torch.Tensor:
    """Apply per-request `.bop` soft `</think>` logit nudging to batch logits (`0-ULP` when 0).

    Supports mixed prefill+decode continuous batches via `score_row_indices` (mapping each
    request's logit row to its final scheduled token row in `hidden_states`), skips intermediate
    prefill chunks via `sample_valid_flags`, and respects per-request `gate == 0` bypass.
    """
    if sidecar.bop is None or not sidecar.enabled:
        return logits
    if not req_ids or logits.ndim != 2 or int(logits.shape[0]) != len(req_ids):
        return logits
    if in_think_flags is None or len(in_think_flags) != len(req_ids):
        return logits

    if score_row_indices is not None:
        if len(score_row_indices) != len(req_ids):
            return logits
        need_rows = max((int(r) for r in score_row_indices), default=-1) + 1
    else:
        need_rows = len(req_ids)

    scores = sidecar.bop.last_scores(need_rows)
    if scores.size < need_rows:
        return logits

    biases: list[float] = []
    for idx, rid in enumerate(req_ids):
        if (
            sample_valid_flags is not None
            and idx < len(sample_valid_flags)
            and not bool(sample_valid_flags[idx])
        ):
            biases.append(0.0)
            continue
        if isinstance(req_gates, Mapping):
            g = int(req_gates.get(rid, default_gate))
        elif isinstance(req_gates, Sequence):
            g = int(req_gates[idx]) if idx < len(req_gates) else int(default_gate)
        else:
            g = int(default_gate)
        if g == 0:
            biases.append(0.0)
            continue
        s_row = int(score_row_indices[idx]) if score_row_indices is not None else idx
        if s_row < 0 or s_row >= scores.size:
            return logits
        biases.append(
            sidecar.bop.step_request(
                rid,
                float(scores[s_row]),
                in_think=bool(in_think_flags[idx]),
            )
        )
    return sidecar.bop.apply_logit_bias(logits, biases, think_end_id)


def _parse_gate_from_request_data(req_data: Any, default_gate: int) -> int:
    sp = getattr(req_data, "sampling_params", None)
    extra = getattr(sp, "extra_args", None) if sp is not None else None
    if isinstance(extra, dict) and "beryl_gate" in extra:
        return 1 if int(extra["beryl_gate"]) != 0 else 0
    salt = getattr(req_data, "cache_salt", None)
    if isinstance(salt, str):
        return parse_cache_salt_gate(salt, default_gate=default_gate)
    return default_gate


def build_vllm_token_gates(
    req_ids: Sequence[str],
    num_scheduled_tokens: Mapping[str, int] | Sequence[int],
    num_prompt_tokens: Sequence[int],
    num_computed_tokens: Sequence[int],
    *,
    req_gates: Mapping[str, int] | None = None,
    default_gate: int = 1,
    prefill_tail_tokens: int | Sequence[int] | Mapping[str, int] | None = None,
    in_think_flags: Sequence[bool] | Mapping[str, bool] | None = None,
    req_token_ids: Sequence[Sequence[int] | None] | Mapping[str, Sequence[int]] | None = None,
    think_start_id: int | None = None,
    think_end_id: int | None = None,
    think_close_seq: Sequence[int] | None = None,
) -> list[int]:
    """Build per-token ``TokenGate`` bitmasks for a vLLM v1 continuous-batching step.

    Stage rules (matching SGLang & Basalt BGX3 semantics):
      - Request disabled (``gate == 0``): ``0`` (strict 0-ULP bypass).
      - Prompt context token (``pos < num_prompt - tail_k``): ``ENABLE | IN_PREFILL``.
      - Trailing semantic boundary tokens (``num_prompt - tail_k <= pos < num_prompt``):
        ``ENABLE | IN_THINK`` when inside an unclosed prompt ``<think>``, else ``ENABLE | IN_ANSWER``.
      - Decode / verification token (``pos >= num_prompt``): ``ENABLE | IN_THINK`` when inside an
        unclosed ``<think>`` block (resolved causally per position ``pos`` across multi-token
        speculative verification when ``req_token_ids`` is supplied), else ``ENABLE | IN_ANSWER``.
    """
    tok_gates: list[int] = []
    pre_flag = int(TokenGate.ENABLE | TokenGate.IN_PREFILL)
    ans_flag = int(TokenGate.ENABLE | TokenGate.IN_ANSWER)
    think_flag = int(TokenGate.ENABLE | TokenGate.IN_THINK)
    default_tail_k = (
        int(prefill_tail_tokens)
        if isinstance(prefill_tail_tokens, int)
        else resolve_prefill_tail_tokens(None)
    )

    for idx, rid in enumerate(req_ids):
        n_sched = (
            int(num_scheduled_tokens[rid])
            if isinstance(num_scheduled_tokens, Mapping)
            else int(num_scheduled_tokens[idx])
        )
        gate = int(req_gates.get(rid, default_gate)) if req_gates is not None else int(default_gate)
        if gate == 0:
            tok_gates.extend([0] * n_sched)
            continue

        if isinstance(prefill_tail_tokens, Mapping):
            tail_k = int(prefill_tail_tokens.get(rid, default_tail_k))
        elif isinstance(prefill_tail_tokens, Sequence) and not isinstance(prefill_tail_tokens, (str, bytes)):
            tail_k = int(prefill_tail_tokens[idx])
        else:
            tail_k = default_tail_k
        tail_k = max(0, tail_k)

        if isinstance(in_think_flags, Mapping):
            is_think = bool(in_think_flags.get(rid, False))
        elif isinstance(in_think_flags, Sequence):
            is_think = bool(in_think_flags[idx]) if idx < len(in_think_flags) else False
        else:
            is_think = False
        gen_flag = think_flag if is_think else ans_flag

        seq_ids: Sequence[int] | None = None
        if isinstance(req_token_ids, Mapping):
            seq_ids = req_token_ids.get(rid)
        elif isinstance(req_token_ids, Sequence):
            seq_ids = req_token_ids[idx] if idx < len(req_token_ids) else None

        n_prompt = int(num_prompt_tokens[idx])
        n_comp = int(num_computed_tokens[idx])
        boundary = max(0, n_prompt - tail_k)
        has_think_delim = think_end_id is not None or bool(think_close_seq)
        for j in range(n_sched):
            pos = n_comp + j
            if pos < n_prompt:
                if tail_k == 0 or pos < boundary:
                    tok_gates.append(pre_flag)
                elif has_think_delim and seq_ids is not None and pos < len(seq_ids):
                    in_th_p = infer_in_think_reverse(
                        seq_ids[: pos + 1], (), think_start_id, think_end_id, think_close_seq
                    )
                    tok_gates.append(think_flag if in_th_p else ans_flag)
                else:
                    tok_gates.append(ans_flag)
            elif has_think_delim and seq_ids is not None and pos < len(seq_ids):
                in_th_p = infer_in_think_reverse(
                    seq_ids[: pos + 1], (), think_start_id, think_end_id, think_close_seq
                )
                tok_gates.append(think_flag if in_th_p else ans_flag)
            else:
                tok_gates.append(gen_flag)
    return tok_gates


def build_vllm_lowrank_rows(
    req_ids: Sequence[str],
    num_scheduled_tokens: Mapping[str, int] | Sequence[int],
    num_prompt_tokens: Sequence[int],
    num_computed_tokens: Sequence[int],
    *,
    req_gates: Mapping[str, int] | None = None,
    default_gate: int = 1,
) -> tuple[list[str | None], list[bool]]:
    """Build `(row_req_ids, row_is_prompt_boundary)` for vLLM v1 continuous-batching `BRL1`."""
    row_rids: list[str | None] = []
    row_bnds: list[bool] = []
    for idx, rid in enumerate(req_ids):
        n_sched = (
            int(num_scheduled_tokens[rid])
            if isinstance(num_scheduled_tokens, Mapping)
            else int(num_scheduled_tokens[idx])
        )
        gate = int(req_gates.get(rid, default_gate)) if req_gates is not None else int(default_gate)
        if gate == 0 or n_sched <= 0:
            row_rids.extend([None] * max(0, n_sched))
            row_bnds.extend([False] * max(0, n_sched))
            continue

        n_prompt = int(num_prompt_tokens[idx])
        n_comp = int(num_computed_tokens[idx])
        bnd_pos = max(0, n_prompt - 1)
        for j in range(n_sched):
            pos = n_comp + j
            if pos < bnd_pos:
                row_rids.append(None)
                row_bnds.append(False)
            elif pos == bnd_pos:
                row_rids.append(rid)
                row_bnds.append(True)
            else:
                row_rids.append(rid)
                row_bnds.append(False)
    return row_rids, row_bnds


async def _send_json_error(send: Callable, status: int, detail: str) -> None:
    body = json.dumps({"error": {"message": detail, "type": "invalid_request_error"}}).encode("utf-8")
    await send(
        {
            "type": "http.response.start",
            "status": status,
            "headers": [
                (b"content-type", b"application/json"),
                (b"content-length", str(len(body)).encode("ascii")),
            ],
        }
    )
    await send({"type": "http.response.body", "body": body})


class BerylVLLMAsgiMiddleware:
    """Fail-closed ASGI middleware for vLLM's OpenAI FastAPI server (unified Header-OR-Body protocol)."""

    def __init__(self, app: Any) -> None:
        self.app = app

    async def __call__(self, scope: dict[str, Any], receive: Callable, send: Callable):
        if scope.get("type") != "http":
            return await self.app(scope, receive, send)
        method = str(scope.get("method", "")).upper()
        path = str(scope.get("path", "")).rstrip("/")
        if method != "POST" or not any(path.endswith(sfx) for sfx in _GENERATION_SUFFIXES):
            return await self.app(scope, receive, send)

        chunks: list[bytes] = []
        while True:
            msg = await receive()
            if msg.get("type") == "http.disconnect":
                return await self.app(scope, receive, send)
            chunks.append(msg.get("body", b""))
            if not msg.get("more_body", False):
                break
        raw_body = b"".join(chunks)
        out_body = raw_body
        parsed: dict[str, Any] | None = None
        if raw_body:
            try:
                dec = json.loads(raw_body.decode("utf-8"))
                if isinstance(dec, dict):
                    parsed = dec
            except Exception:
                parsed = None

        try:
            gate, mutated = resolve_http_gate(
                scope.get("headers") or (),
                parsed,
                header_name=env_header_name(),
                body_field=env_body_field(),
                strip_control_fields=True,
            )
            if mutated and parsed is not None:
                out_body = json.dumps(parsed, ensure_ascii=False).encode("utf-8")
        except GateProtocolError as exc:
            await _send_json_error(send, 400, str(exc))
            return

        sent_body = False

        async def _replay_receive():
            nonlocal sent_body
            if not sent_body:
                sent_body = True
                return {"type": "http.request", "body": out_body, "more_body": False}
            return await receive()

        prov = PROVENANCE_CHAT_TEMPLATE if path.endswith("/chat/completions") else PROVENANCE_UNKNOWN
        tok = _CURRENT_REQ_GATE.set(gate)
        tok_prov = _CURRENT_REQ_PROVENANCE.set(prov)
        try:
            return await self.app(scope, _replay_receive, send)
        finally:
            _CURRENT_REQ_PROVENANCE.reset(tok_prov)
            _CURRENT_REQ_GATE.reset(tok)


def _cleanup_finished_requests(scheduler_output: Any, sidecar: BGARuntimeSidecar | None = None) -> None:
    done_ids = list(getattr(scheduler_output, "finished_req_ids", []) or [])
    preempted = getattr(scheduler_output, "preempted_req_ids", None)
    if preempted:
        done_ids.extend(preempted)
    for rid in done_ids:
        _STATE["req_gate_by_id"].pop(rid, None)
        _STATE["req_tail_k_by_id"].pop(rid, None)
        _STATE["kmp_matched_by_req"].pop(str(rid), None)
        _STATE["v2_req_tokens"].pop(str(rid), None)
        if sidecar is not None:
            sidecar.finish_request(str(rid))
        for sc_item in list(_STATE["sidecars"].values()):
            if sc_item is not None and sc_item is not sidecar:
                sc_item.finish_request(str(rid))


def _vllm_has_inflight_requests(runner: Any, sc: BGARuntimeSidecar) -> bool:
    if len(_STATE["req_gate_by_id"]) > 0:
        return True
    ib = getattr(runner, "input_batch", None)
    if ib is not None and bool(getattr(ib, "req_ids", None)):
        return True
    rs = getattr(runner, "req_states", None)
    if rs is not None and bool(getattr(rs, "req_id_to_index", None)):
        return True
    if sc.bop is not None and bool(sc.bop._trackers):
        return True
    if sc.lowrank is not None and bool(sc.lowrank._req_to_slot):
        return True
    return False


def _try_reload_vllm_sidecar(runner: Any, sc: BGARuntimeSidecar) -> bool:
    if not sc.hot_reload:
        return False
    allow_res = not _vllm_has_inflight_requests(runner, sc)
    if sc.maybe_reload(allow_residual_change=allow_res):
        _STATE["digest_by_path"][str(sc.path)] = sc.residual_digest
        _STATE["meta_by_path"][str(sc.path)] = (sc.is_stage_sensitive, sc.has_lowrank)
        return True
    return False


def sync_vllm_request_lifecycle(
    scheduler_output: Any,
    sidecar: BGARuntimeSidecar | None = None,
    *,
    default_gate: int | None = None,
) -> None:
    """Idempotently register `scheduled_new_reqs` and clean up `finished_req_ids` across sidecars.

    Called from both `GPUModelRunner._update_states` (which executes even on 0-token finish/abort
    batches where `_prepare_inputs` is bypassed!) and `_prepare_inputs`.
    """
    def_gate = env_default_gate() if default_gate is None else int(default_gate)
    explicit_env_k = parse_prefill_tail_spec(os.environ.get("BERYL_PREFILL_TAIL_TOKENS"))
    has_lr = bool(sidecar is not None and sidecar.has_lowrank) or any(
        sc is not None and sc.has_lowrank for sc in _STATE["sidecars"].values()
    )
    fallback_tk = int(explicit_env_k) if explicit_env_k is not None else (1 if has_lr else 0)

    for req_data in getattr(scheduler_output, "scheduled_new_reqs", []) or []:
        rid = getattr(req_data, "req_id", None)
        if rid is not None:
            _STATE["req_gate_by_id"][rid] = _parse_gate_from_request_data(req_data, def_gate)
            sp = getattr(req_data, "sampling_params", None)
            extra = getattr(sp, "extra_args", None) if sp is not None else None
            frozen_k: int | None = None
            if isinstance(extra, dict) and extra.get("beryl_tail_k") is not None:
                try:
                    frozen_k = int(extra["beryl_tail_k"])
                except (TypeError, ValueError):
                    frozen_k = None
            if frozen_k is None:
                frozen_k = parse_cache_salt_tail_tokens(getattr(req_data, "cache_salt", None))
            _STATE["req_tail_k_by_id"][rid] = (
                int(frozen_k) if frozen_k is not None else fallback_tk
            )

    _cleanup_finished_requests(scheduler_output, sidecar)


def truncate_vllm_spec_output(
    output: Any,
    req_in_think: Sequence[bool] | None,
    think_end_id: int | None,
    think_close_seq: Sequence[int] | None = None,
    *,
    stage_or_bop_active: bool = True,
    req_ids: Sequence[str] | None = None,
    kmp_state: dict[str, int] | None = None,
    input_batch: Any = None,
) -> Any:
    """Truncate speculative multi-token outputs past `</think>` when `in_think` is active.

    Covers vLLM v1 `SamplerOutput` / `ModelRunnerOutput` (`sampled_token_ids` and `spec_token_ids`),
    supporting both 2D `torch.Tensor` (`-1` padded) and nested `list[list[int]]`, persists
    cross-step KMP prefix state per `req_id`, and synchronizes `input_batch.num_accepted_tokens_cpu`
    when hybrid models update accepted lengths inside `_sample()`.
    """
    if not stage_or_bop_active or not req_in_think:
        return output
    if think_end_id is None and not think_close_seq:
        return output

    def _req_key(b: int) -> str:
        return str(req_ids[b]) if (req_ids is not None and b < len(req_ids)) else f"__row_{b}"

    def _sync_num_accepted(b: int, new_count: int) -> None:
        if input_batch is None:
            return
        num_acc = getattr(input_batch, "num_accepted_tokens_cpu", None)
        if num_acc is None:
            return
        idx_map = getattr(input_batch, "req_id_to_index", None)
        rid = req_ids[b] if (req_ids is not None and b < len(req_ids)) else None
        r_idx = (
            idx_map[rid]
            if (rid is not None and isinstance(idx_map, Mapping) and rid in idx_map)
            else b
        )
        try:
            num_acc[r_idx] = int(new_count)
        except Exception:
            pass

    def _trunc_tensor_2d(toks: torch.Tensor, *, sync_accepted: bool, update_kmp: bool) -> torch.Tensor:
        if toks.ndim != 2:
            return toks
        rows = min(int(toks.shape[0]), len(req_in_think))
        cpu_rows = toks[:rows].detach().cpu().tolist()
        for b in range(rows):
            rk = _req_key(b)
            if not req_in_think[b]:
                if update_kmp and kmp_state is not None:
                    kmp_state[rk] = 0
                continue
            valid_cols = [(col, int(t)) for col, t in enumerate(cpu_rows[b]) if int(t) >= 0]
            if not valid_cols:
                continue
            valid = [t for _, t in valid_cols]
            prev_m = int(kmp_state.get(rk, 0)) if kmp_state is not None else 0
            trunc, new_m, _ = truncate_spec_tokens_at_think_close(
                valid, True, think_end_id, think_close_seq, prev_matched=prev_m
            )
            if update_kmp and kmp_state is not None:
                kmp_state[rk] = new_m
            if len(trunc) < len(valid):
                for col, _ in valid_cols[len(trunc) :]:
                    toks[b, col] = -1
                if sync_accepted:
                    _sync_num_accepted(b, len(trunc))
        return toks

    def _trunc_nested_list(rows_list: list[Any], *, sync_accepted: bool, update_kmp: bool) -> list[Any]:
        out_rows: list[Any] = []
        for b, row in enumerate(rows_list):
            rk = _req_key(b)
            if isinstance(row, list) and b < len(req_in_think):
                if not req_in_think[b]:
                    if update_kmp and kmp_state is not None:
                        kmp_state[rk] = 0
                    out_rows.append(row)
                    continue
                valid = [int(t) for t in row if int(t) >= 0]
                prev_m = int(kmp_state.get(rk, 0)) if kmp_state is not None else 0
                trunc, new_m, _ = truncate_spec_tokens_at_think_close(
                    valid, True, think_end_id, think_close_seq, prev_matched=prev_m
                )
                if update_kmp and kmp_state is not None:
                    kmp_state[rk] = new_m
                if len(trunc) < len(valid):
                    out_rows.append(trunc)
                    if sync_accepted:
                        _sync_num_accepted(b, len(trunc))
                else:
                    out_rows.append(row)
            else:
                out_rows.append(row)
        return out_rows

    if isinstance(output, torch.Tensor):
        return _trunc_tensor_2d(output, sync_accepted=True, update_kmp=True)
    if isinstance(output, list) and output and isinstance(output[0], list):
        return _trunc_nested_list(output, sync_accepted=True, update_kmp=True)

    updated_kmp = False
    for attr in ("sampled_token_ids", "spec_token_ids"):
        val = getattr(output, attr, None)
        is_primary = attr == "sampled_token_ids"
        do_kmp = not updated_kmp
        if isinstance(val, torch.Tensor) and val.ndim == 2:
            _trunc_tensor_2d(val, sync_accepted=is_primary, update_kmp=do_kmp)
            updated_kmp = True
        elif isinstance(val, list) and val and isinstance(val[0], list):
            setattr(output, attr, _trunc_nested_list(val, sync_accepted=is_primary, update_kmp=do_kmp))
            updated_kmp = True
    return output


def _apply_bop_for_runner(runner: Any, logits: Any) -> None:
    if not isinstance(logits, torch.Tensor) or logits.ndim != 2:
        return
    logits_id = id(logits)
    if _STATE.get("bop_applied_for_logits_id") == logits_id:
        return
    sc = _STATE["sidecars"].get(str(_canonical_device(runner.device)))
    if sc is None or sc.bop is None or not sc.enabled:
        return
    t_start, t_end = _resolve_runner_think_ids(runner)
    t_seq = _resolve_runner_think_close_seq(runner)
    ib = getattr(runner, "input_batch", None)
    active_ids = _STATE.get("last_batch_req_ids") or (
        [str(r) for r in getattr(ib, "req_ids", [])] if ib is not None else []
    )
    if t_end is not None and active_ids and int(logits.shape[0]) == len(active_ids):
        in_think_flags = _STATE.get("last_batch_in_think")
        if in_think_flags is None or len(in_think_flags) != len(active_ids):
            in_think_flags = _resolve_vllm_in_think_flags(ib, active_ids, t_start, t_end, t_seq)
        score_rows = _STATE.get("last_batch_score_rows")
        if not score_rows or len(score_rows) != len(active_ids):
            score_rows = None
        sample_valid = _STATE.get("last_batch_sample_valid")
        if not sample_valid or len(sample_valid) != len(active_ids):
            sample_valid = None
        apply_bop_to_logits(
            sc,
            logits,
            active_ids,
            think_end_id=t_end,
            in_think_flags=in_think_flags,
            req_gates=_STATE["req_gate_by_id"],
            default_gate=env_default_gate(),
            score_row_indices=score_rows,
            sample_valid_flags=sample_valid,
        )
        _STATE["bop_applied_for_logits_id"] = logits_id


def _maybe_truncate_runner_spec_output(runner: Any, output: Any) -> Any:
    if output is None:
        return output
    out_id = id(output)
    if _STATE.get("kmp_applied_for_output_id") == out_id:
        return output
    sc = _STATE["sidecars"].get(str(_canonical_device(runner.device)))
    if sc is None or not sc.enabled or not (sc.is_stage_sensitive or sc.has_bop):
        return output
    in_think_flags = _STATE.get("last_batch_in_think")
    if not in_think_flags:
        return output
    _, t_end = _resolve_runner_think_ids(runner)
    t_seq = _resolve_runner_think_close_seq(runner)
    if t_end is None and not t_seq:
        return output
    _STATE["kmp_applied_for_output_id"] = out_id
    return truncate_vllm_spec_output(
        output,
        in_think_flags,
        t_end,
        t_seq,
        stage_or_bop_active=True,
        req_ids=_STATE.get("last_batch_req_ids"),
        kmp_state=_STATE["kmp_matched_by_req"],
        input_batch=getattr(runner, "input_batch", None),
    )


def _wrap_runner_sampler_instance(runner: Any) -> bool:
    """Fallback hook wrapping `runner.sampler.forward` when `GPUModelRunner._sample` is absent."""
    sampler = getattr(runner, "sampler", None)
    if sampler is None:
        return False
    orig_fwd = getattr(sampler, "forward", None)
    if not callable(orig_fwd) or getattr(orig_fwd, "_beryl_wrapped", False):
        return bool(getattr(orig_fwd, "_beryl_wrapped", False))

    def _wrapped_sampler_forward(*args: Any, **kwargs: Any) -> Any:
        logits = kwargs.get("logits")
        if logits is None and args:
            logits = args[0]
        _apply_bop_for_runner(runner, logits)
        res = orig_fwd(*args, **kwargs)
        return _maybe_truncate_runner_spec_output(runner, res)

    _wrapped_sampler_forward._beryl_wrapped = True  # type: ignore[attr-defined]
    sampler.forward = _wrapped_sampler_forward
    return True


def _patch_gpu_model_runner() -> bool:
    if _STATE["patched_runner"]:
        return True
    try:
        from vllm.v1.worker.gpu_model_runner import GPUModelRunner
    except Exception:
        return False

    orig_load_model = GPUModelRunner.load_model
    orig_prepare_inputs = GPUModelRunner._prepare_inputs
    orig_update_states = getattr(GPUModelRunner, "_update_states", None)
    orig_sample = getattr(GPUModelRunner, "_sample", None)
    orig_sample_tokens = getattr(GPUModelRunner, "sample_tokens", None)
    orig_execute_model = getattr(GPUModelRunner, "execute_model", None)
    has_orig_sample = callable(orig_sample)

    def _wrapped_load_model(self, *args, **kwargs):
        m_name = _infer_vllm_model_name(self)
        if m_name:
            _STATE["model_name"] = m_name
        _assert_vllm_supported_parallelism(self)
        res = orig_load_model(self, *args, **kwargs)
        if not m_name:
            m_name = _infer_vllm_model_name(self)
            if m_name:
                _STATE["model_name"] = m_name
        path = _active_bga_path(model_name=m_name, strict_map=True)
        if path and getattr(self, "model", None) is not None:
            sc = get_or_create_sidecar(self.device, bga_path=path, model_name=m_name)
            if sc is not None:
                handles = attach_beryl_to_model(self.model, sc, use_custom_op=True)
                ver_str = f"v{sc.table.version}" if sc.table is not None else "probe_only"
                print(
                    f"[beryl-vllm] Attached {len(handles)} active hooks on {self.device} "
                    f"({ver_str}, bop={int(sc.has_bop)}, brl={int(sc.has_lowrank)}, "
                    f"digest={sc.residual_digest or 'none'}, per_req={env_per_request()})",
                    flush=True,
                )
        if not has_orig_sample:
            _wrap_runner_sampler_instance(self)
        return res

    if callable(orig_update_states):
        def _wrapped_update_states(self, scheduler_output, *args, **kwargs):
            res = orig_update_states(self, scheduler_output, *args, **kwargs)
            if env_has_bga_config():
                sc = _STATE["sidecars"].get(str(_canonical_device(self.device)))
                _cleanup_finished_requests(scheduler_output, sc)
                if sc is not None and sc.hot_reload:
                    _try_reload_vllm_sidecar(self, sc)
                sync_vllm_request_lifecycle(scheduler_output, sc)
            return res

        GPUModelRunner._update_states = _wrapped_update_states

    def _wrapped_prepare_inputs(self, scheduler_output, *args, **kwargs):
        _STATE["bop_applied_for_logits_id"] = None
        _STATE["kmp_applied_for_output_id"] = None
        if not has_orig_sample:
            _wrap_runner_sampler_instance(self)
        if env_has_bga_config():
            sc = _STATE["sidecars"].get(str(_canonical_device(self.device)))
            if sc is not None:
                def_gate = env_default_gate()
                explicit_env_k = parse_prefill_tail_spec(os.environ.get("BERYL_PREFILL_TAIL_TOKENS"))
                fallback_tk = int(explicit_env_k) if explicit_env_k is not None else (1 if sc.has_lowrank else 0)
                # Clean up finished requests before checking drain boundary for residual hot-reload.
                _cleanup_finished_requests(scheduler_output, sc)
                if sc.hot_reload:
                    _try_reload_vllm_sidecar(self, sc)
                sync_vllm_request_lifecycle(scheduler_output, sc, default_gate=def_gate)

                _STATE["last_batch_req_ids"] = []
                _STATE["last_batch_score_rows"] = []
                _STATE["last_batch_in_think"] = None
                _STATE["last_batch_sample_valid"] = None

                ib = getattr(self, "input_batch", None)
                req_ids = [str(r) for r in getattr(ib, "req_ids", [])] if ib is not None else []
                num_sched_map = getattr(scheduler_output, "num_scheduled_tokens", {}) or {}
                if req_ids and num_sched_map:
                    n_prompt_arr = getattr(ib, "num_prompt_tokens", None)
                    n_comp_arr = getattr(ib, "num_computed_tokens_cpu", None)
                    if n_prompt_arr is not None and n_comp_arr is not None:
                        active_ids = [r for r in req_ids if r in num_sched_map and int(num_sched_map[r]) > 0]
                        if active_ids:
                            idx_map = getattr(ib, "req_id_to_index", {})
                            p_list = [int(n_prompt_arr[idx_map[r]]) for r in active_ids]
                            c_list = [int(n_comp_arr[idx_map[r]]) for r in active_ids]
                            tk_list = [
                                int(_STATE["req_tail_k_by_id"].get(r, fallback_tk)) for r in active_ids
                            ]
                            in_think_flags: list[bool] | None = None
                            t_start: int | None = None
                            t_end: int | None = None
                            t_seq: tuple[int, ...] | None = None
                            req_tok_seqs: list[Sequence[int] | None] | None = None
                            if sc.is_stage_sensitive or sc.has_bop:
                                t_start, t_end = _resolve_runner_think_ids(self)
                                t_seq = _resolve_runner_think_close_seq(self)
                                if t_end is not None or t_seq:
                                    in_think_flags = _resolve_vllm_in_think_flags(
                                        ib, active_ids, t_start, t_end, t_seq
                                    )
                                    tok_cpu = getattr(ib, "token_ids_cpu", None)
                                    if tok_cpu is not None:
                                        req_tok_seqs = []
                                        for i, r in enumerate(active_ids):
                                            end_pos = c_list[i] + int(num_sched_map[r])
                                            try:
                                                req_tok_seqs.append(tok_cpu[idx_map[r], :end_pos])
                                            except Exception:
                                                req_tok_seqs.append(None)
                            tok_gates = build_vllm_token_gates(
                                active_ids,
                                num_sched_map,
                                p_list,
                                c_list,
                                req_gates=_STATE["req_gate_by_id"],
                                default_gate=def_gate,
                                prefill_tail_tokens=tk_list,
                                in_think_flags=in_think_flags,
                                req_token_ids=req_tok_seqs,
                                think_start_id=t_start,
                                think_end_id=t_end,
                                think_close_seq=t_seq,
                            )
                            cum = 0
                            score_rows: list[int] = []
                            sample_valid: list[bool] = []
                            for i, r in enumerate(active_ids):
                                n_s = int(num_sched_map[r])
                                cum += n_s
                                score_rows.append(cum - 1)
                                sample_valid.append((c_list[i] + n_s) >= p_list[i])
                            _STATE["last_batch_req_ids"] = active_ids
                            _STATE["last_batch_score_rows"] = score_rows
                            _STATE["last_batch_in_think"] = in_think_flags
                            _STATE["last_batch_sample_valid"] = sample_valid

                            total_tok = int(getattr(scheduler_output, "total_num_scheduled_tokens", len(tok_gates)))
                            if sc.bop is not None:
                                sc.bop.validate_capacity(max(total_tok, len(tok_gates)))
                            pad_to = max(total_tok, len(tok_gates))
                            if pad_to <= 512:
                                pad_to = max(pad_to, 512)
                            sc.update_token_gate(tok_gates, total_rows=pad_to)
                            if sc.has_lowrank:
                                brl_rids, brl_bnds = build_vllm_lowrank_rows(
                                    active_ids,
                                    num_sched_map,
                                    p_list,
                                    c_list,
                                    req_gates=_STATE["req_gate_by_id"],
                                    default_gate=def_gate,
                                )
                                sc.configure_lowrank_batch(brl_rids, brl_bnds, total_rows=pad_to)
        return orig_prepare_inputs(self, scheduler_output, *args, **kwargs)

    if has_orig_sample:
        def _wrapped_sample(self, logits, *args, **kwargs):
            _apply_bop_for_runner(self, logits)
            res = orig_sample(self, logits, *args, **kwargs)
            return _maybe_truncate_runner_spec_output(self, res)

        GPUModelRunner._sample = _wrapped_sample
    elif callable(orig_sample_tokens):
        def _wrapped_sample_tokens(self, *args, **kwargs):
            _wrap_runner_sampler_instance(self)
            logits_cand = kwargs.get("logits")
            if logits_cand is None:
                for a in args:
                    if isinstance(a, torch.Tensor) and a.ndim == 2:
                        logits_cand = a
                        break
            if logits_cand is not None:
                _apply_bop_for_runner(self, logits_cand)
            res = orig_sample_tokens(self, *args, **kwargs)
            return _maybe_truncate_runner_spec_output(self, res)

        GPUModelRunner.sample_tokens = _wrapped_sample_tokens

    if callable(orig_execute_model):
        def _wrapped_execute_model(self, *args, **kwargs):
            if not has_orig_sample:
                _wrap_runner_sampler_instance(self)
            res = orig_execute_model(self, *args, **kwargs)
            return _maybe_truncate_runner_spec_output(self, res)

        GPUModelRunner.execute_model = _wrapped_execute_model

    GPUModelRunner.load_model = _wrapped_load_model
    GPUModelRunner._prepare_inputs = _wrapped_prepare_inputs
    _STATE["patched_runner"] = True
    return True


def _patch_v2_samplers() -> None:
    """Wrap vLLM GPUModelRunnerV2 Sampler & RejectionSampler __call__ for BOP1 logit nudging."""
    candidates: list[tuple[str, str]] = [
        ("vllm.v1.worker.gpu.sample.sampler", "Sampler"),
        ("vllm.v1.worker.gpu.spec_decode.rejection_sampler", "RejectionSampler"),
    ]
    import importlib

    for mod_name, cls_name in candidates:
        try:
            mod = importlib.import_module(mod_name)
            cls = getattr(mod, cls_name, None)
        except Exception:
            continue
        if cls is None:
            continue
        orig_call = getattr(cls, "__call__", None)
        if not callable(orig_call) or getattr(orig_call, "_beryl_v2_wrapped", False):
            continue

        def _make_v2_sampler_call(_orig=orig_call):
            def _wrapped_v2_sampler_call(self, logits, *args, **kwargs):
                runner = _STATE.get("active_v2_runner")
                if runner is not None:
                    _apply_bop_for_runner(runner, logits)
                return _orig(self, logits, *args, **kwargs)

            _wrapped_v2_sampler_call._beryl_v2_wrapped = True  # type: ignore[attr-defined]
            return _wrapped_v2_sampler_call

        cls.__call__ = _make_v2_sampler_call()


def _patch_gpu_model_runner_v2() -> bool:
    """Patch vLLM v1 GPUModelRunnerV2 (`vllm.v1.worker.gpu.model_runner`, default in vLLM >= 0.22)."""
    if _STATE["patched_runner_v2"]:
        return True
    try:
        from vllm.v1.worker.gpu.model_runner import GPUModelRunner as GPUModelRunnerV2
    except Exception:
        return False

    orig_load_model = getattr(GPUModelRunnerV2, "load_model", None)
    orig_prepare_inputs = getattr(GPUModelRunnerV2, "prepare_inputs", None)
    orig_finish_requests = getattr(GPUModelRunnerV2, "finish_requests", None)
    orig_add_requests = getattr(GPUModelRunnerV2, "add_requests", None)
    orig_execute_model = getattr(GPUModelRunnerV2, "execute_model", None)
    orig_sample = getattr(GPUModelRunnerV2, "sample", None)
    orig_sample_tokens = getattr(GPUModelRunnerV2, "sample_tokens", None)
    if not (callable(orig_load_model) and callable(orig_prepare_inputs)):
        return False

    _patch_v2_samplers()

    def _wrapped_v2_load_model(self, *args, **kwargs):
        m_name = _infer_vllm_model_name(self)
        if m_name:
            _STATE["model_name"] = m_name
        _assert_vllm_supported_parallelism(self)
        res = orig_load_model(self, *args, **kwargs)
        if not m_name:
            m_name = _infer_vllm_model_name(self)
            if m_name:
                _STATE["model_name"] = m_name
        path = _active_bga_path(model_name=m_name, strict_map=True)
        if path and getattr(self, "model", None) is not None:
            sc = get_or_create_sidecar(self.device, bga_path=path, model_name=m_name)
            if sc is not None:
                handles = attach_beryl_to_model(self.model, sc, use_custom_op=True)
                ver_str = f"v{sc.table.version}" if sc.table is not None else "probe_only"
                print(
                    f"[beryl-vllm] Attached {len(handles)} active hooks on {self.device} "
                    f"(runner=v2, {ver_str}, bop={int(sc.has_bop)}, brl={int(sc.has_lowrank)}, "
                    f"digest={sc.residual_digest or 'none'}, per_req={env_per_request()})",
                    flush=True,
                )
        return res

    if callable(orig_finish_requests):
        def _wrapped_v2_finish_requests(self, scheduler_output, *args, **kwargs):
            res = orig_finish_requests(self, scheduler_output, *args, **kwargs)
            if env_has_bga_config():
                sc = _STATE["sidecars"].get(str(_canonical_device(self.device)))
                _cleanup_finished_requests(scheduler_output, sc)
                if sc is not None and sc.hot_reload:
                    _try_reload_vllm_sidecar(self, sc)
            return res

        GPUModelRunnerV2.finish_requests = _wrapped_v2_finish_requests

    if callable(orig_add_requests):
        def _wrapped_v2_add_requests(self, scheduler_output, *args, **kwargs):
            res = orig_add_requests(self, scheduler_output, *args, **kwargs)
            if env_has_bga_config():
                sc = _STATE["sidecars"].get(str(_canonical_device(self.device)))
                sync_vllm_request_lifecycle(scheduler_output, sc)
                for req_data in getattr(scheduler_output, "scheduled_new_reqs", []) or []:
                    rid = getattr(req_data, "req_id", None)
                    if rid is None:
                        continue
                    prefill_ids = getattr(req_data, "prefill_token_ids", None)
                    if prefill_ids is None:
                        prefill_ids = getattr(req_data, "prompt_token_ids", None)
                    if prefill_ids is not None:
                        _STATE["v2_req_tokens"][str(rid)] = [int(t) for t in prefill_ids]
            return res

        GPUModelRunnerV2.add_requests = _wrapped_v2_add_requests

    def _wrapped_v2_prepare_inputs(self, scheduler_output, batch_desc, *args, **kwargs):
        _STATE["bop_applied_for_logits_id"] = None
        _STATE["kmp_applied_for_output_id"] = None
        input_batch = orig_prepare_inputs(self, scheduler_output, batch_desc, *args, **kwargs)
        if not env_has_bga_config():
            return input_batch

        sc = _STATE["sidecars"].get(str(_canonical_device(self.device)))
        if sc is None:
            return input_batch

        def_gate = env_default_gate()
        explicit_env_k = parse_prefill_tail_spec(os.environ.get("BERYL_PREFILL_TAIL_TOKENS"))
        fallback_tk = int(explicit_env_k) if explicit_env_k is not None else (1 if sc.has_lowrank else 0)
        if sc.hot_reload:
            _try_reload_vllm_sidecar(self, sc)

        _STATE["last_batch_req_ids"] = []
        _STATE["last_batch_score_rows"] = []
        _STATE["last_batch_in_think"] = None
        _STATE["last_batch_sample_valid"] = None

        req_ids = [str(r) for r in getattr(input_batch, "req_ids", [])]
        rs = getattr(self, "req_states", None)
        idx_map_np = getattr(input_batch, "idx_mapping_np", None)
        n_sched_np = getattr(input_batch, "num_scheduled_tokens", None)
        if req_ids and rs is not None and idx_map_np is not None and n_sched_np is not None:
            p_arr = getattr(getattr(rs, "prompt_len", None), "np", None)
            pf_arr = getattr(getattr(rs, "prefill_len", None), "np", None)
            c_arr = getattr(rs, "num_computed_tokens_np", None)
            if p_arr is not None and c_arr is not None:
                n_reqs = len(req_ids)
                p_list = [int(p_arr[int(idx_map_np[i])]) for i in range(n_reqs)]
                pf_list = [
                    int(pf_arr[int(idx_map_np[i])]) if pf_arr is not None else p_list[i]
                    for i in range(n_reqs)
                ]
                c_list = [int(c_arr[int(idx_map_np[i])]) for i in range(n_reqs)]
                n_sched_list = [int(n_sched_np[i]) for i in range(n_reqs)]
                tk_list = [int(_STATE["req_tail_k_by_id"].get(r, fallback_tk)) for r in req_ids]

                in_think_flags: list[bool] | None = None
                t_start: int | None = None
                t_end: int | None = None
                t_seq: tuple[int, ...] | None = None
                req_tok_seqs: list[Sequence[int] | None] | None = None
                if sc.is_stage_sensitive or sc.has_bop:
                    t_start, t_end = _resolve_runner_think_ids(self)
                    t_seq = _resolve_runner_think_close_seq(self)
                    if t_end is not None or t_seq:
                        draft_map = getattr(scheduler_output, "scheduled_spec_decode_tokens", None) or {}
                        in_think_flags = []
                        req_tok_seqs = []
                        for i, rid in enumerate(req_ids):
                            toks = _STATE["v2_req_tokens"].get(rid)
                            if toks is not None:
                                p_len = p_list[i]
                                in_think_flags.append(
                                    infer_in_think_reverse(
                                        toks[:p_len], toks[p_len:], t_start, t_end, t_seq
                                    )
                                )
                                drafts = draft_map.get(rid)
                                if drafts:
                                    req_tok_seqs.append(toks + [int(t) for t in drafts])
                                else:
                                    req_tok_seqs.append(toks)
                            else:
                                in_think_flags.append(False)
                                req_tok_seqs.append(None)

                tok_gates = build_vllm_token_gates(
                    req_ids,
                    n_sched_list,
                    p_list,
                    c_list,
                    req_gates=_STATE["req_gate_by_id"],
                    default_gate=def_gate,
                    prefill_tail_tokens=tk_list,
                    in_think_flags=in_think_flags,
                    req_token_ids=req_tok_seqs,
                    think_start_id=t_start,
                    think_end_id=t_end,
                    think_close_seq=t_seq,
                )

                q_loc = getattr(input_batch, "query_start_loc_np", None)
                score_rows: list[int] = []
                sample_valid: list[bool] = []
                cum = 0
                for i in range(n_reqs):
                    n_s = n_sched_list[i]
                    cum += n_s
                    row_idx = int(q_loc[i + 1]) - 1 if (q_loc is not None and i + 1 < len(q_loc)) else (cum - 1)
                    score_rows.append(row_idx)
                    sample_valid.append((c_list[i] + n_s) >= pf_list[i])

                _STATE["last_batch_req_ids"] = req_ids
                _STATE["last_batch_score_rows"] = score_rows
                _STATE["last_batch_in_think"] = in_think_flags
                _STATE["last_batch_sample_valid"] = sample_valid

                pad_to = max(
                    int(getattr(input_batch, "num_tokens_after_padding", len(tok_gates)) or len(tok_gates)),
                    len(tok_gates),
                )
                if sc.bop is not None:
                    sc.bop.validate_capacity(pad_to)
                if pad_to <= 512:
                    pad_to = max(pad_to, 512)
                sc.update_token_gate(tok_gates, total_rows=pad_to)
                if sc.has_lowrank:
                    brl_rids, brl_bnds = build_vllm_lowrank_rows(
                        req_ids,
                        n_sched_list,
                        p_list,
                        c_list,
                        req_gates=_STATE["req_gate_by_id"],
                        default_gate=def_gate,
                    )
                    sc.configure_lowrank_batch(brl_rids, brl_bnds, total_rows=pad_to)
        return input_batch

    if callable(orig_execute_model):
        def _wrapped_v2_execute_model(self, scheduler_output, *args, **kwargs):
            dummy_run = bool(kwargs.get("dummy_run", False))
            if not dummy_run and len(args) >= 2:
                dummy_run = bool(args[1])
            if dummy_run and env_has_bga_config():
                sc = _STATE["sidecars"].get(str(_canonical_device(self.device)))
                if sc is not None and not (
                    torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()
                ):
                    n_tok = int(getattr(scheduler_output, "total_num_scheduled_tokens", 0) or 0)
                    pad_to = max(n_tok, 512)
                    sc.update_token_gate([0] * pad_to, total_rows=pad_to)
                    if sc.has_lowrank:
                        sc.configure_lowrank_batch([None] * pad_to, [False] * pad_to, total_rows=pad_to)
            return orig_execute_model(self, scheduler_output, *args, **kwargs)

        GPUModelRunnerV2.execute_model = _wrapped_v2_execute_model

    if callable(orig_sample):
        def _wrapped_v2_sample(self, hidden_states, input_batch, grammar_output, *args, **kwargs):
            prev_runner = _STATE.get("active_v2_runner")
            _STATE["active_v2_runner"] = self
            try:
                out = orig_sample(self, hidden_states, input_batch, grammar_output, *args, **kwargs)
            finally:
                _STATE["active_v2_runner"] = prev_runner
            if isinstance(out, tuple) and len(out) == 3:
                sampler_output, num_sampled, num_rejected = out
                before_toks = getattr(sampler_output, "sampled_token_ids", None)
                is_spec = isinstance(before_toks, torch.Tensor) and before_toks.ndim == 2 and before_toks.shape[1] > 1
                _maybe_truncate_runner_spec_output(self, sampler_output)
                if is_spec and isinstance(num_sampled, torch.Tensor) and isinstance(num_rejected, torch.Tensor):
                    valid_counts = (before_toks >= 0).sum(dim=1).to(dtype=num_sampled.dtype, device=num_sampled.device)
                    orig_sampled = num_sampled
                    new_sampled = torch.minimum(orig_sampled, valid_counts)
                    delta = orig_sampled - new_sampled
                    if bool((delta > 0).any()):
                        num_sampled = new_sampled
                        num_rejected = num_rejected + delta
                return sampler_output, num_sampled, num_rejected
            return out

        GPUModelRunnerV2.sample = _wrapped_v2_sample

    if callable(orig_sample_tokens):
        def _wrapped_v2_sample_tokens(self, grammar_output, *args, **kwargs):
            res = orig_sample_tokens(self, grammar_output, *args, **kwargs)
            if env_has_bga_config() and res is not None:
                req_ids = getattr(res, "req_ids", None)
                sampled_rows = getattr(res, "sampled_token_ids", None)
                if isinstance(req_ids, (list, tuple)) and isinstance(sampled_rows, list):
                    for rid, toks in zip(req_ids, sampled_rows):
                        key = str(rid)
                        hist = _STATE["v2_req_tokens"].get(key)
                        if hist is not None and isinstance(toks, list):
                            for t in toks:
                                if int(t) >= 0:
                                    hist.append(int(t))
            return res

        GPUModelRunnerV2.sample_tokens = _wrapped_v2_sample_tokens

    GPUModelRunnerV2.load_model = _wrapped_v2_load_model
    GPUModelRunnerV2.prepare_inputs = _wrapped_v2_prepare_inputs
    _STATE["patched_runner_v2"] = True
    return True


def _bundle_active_sites_sig(bundle: Any) -> str:
    """Compute a stable topology signature of hooked sites for vLLM's torch.compile cache key."""
    n_sites = 2 * int(bundle.n_layers)
    active: set[int] = set()
    if bundle.sidecar is not None:
        for s, is_act in enumerate(bundle.sidecar.active_sites):
            if is_act:
                active.add(s)
    if bundle.bop is not None:
        for sp in bundle.bop.specs:
            active.add(2 * int(sp.layer) + int(sp.half))
    if bundle.lowrank is not None:
        for blk in bundle.lowrank.blocks:
            active.add(int(blk.site))
        rp = bundle.lowrank.route_probe
        if rp is not None:
            for s in rp.sites:
                active.add(int(s))
    ordered = ",".join(str(s) for s in sorted(active))
    return f"beryl_v1:{n_sites}:{ordered}"


def _active_sites_sig_for_path(bga_path: str | None = None) -> str | None:
    path = bga_path if bga_path is not None else (_active_bga_path() or "")
    if not path:
        return None
    cached = _STATE["sites_sig_by_path"].get(path)
    if isinstance(cached, str):
        return cached
    try:
        bundle = load_bundle(path, require_stateless=True)
    except Exception:
        return None
    sig = _bundle_active_sites_sig(bundle)
    _STATE["sites_sig_by_path"][path] = sig
    return sig


def _patch_vllm_compile_cache_hash() -> bool:
    """Salt `VllmConfig.compute_hash()` with Beryl's hooked-site topology.

    Prevents vLLM's persistent `~/.cache/vllm/torch_compile_cache` from loading a stale
    vanilla compiled graph that bypasses `register_forward_hook` (`torch.ops.beryl.apply_site`),
    and prevents Beryl-compiled graphs from polluting vanilla vLLM runs.
    """
    if _STATE["patched_compile_hash"]:
        return True
    try:
        from vllm.config import VllmConfig
    except Exception:
        return False
    orig_compute_hash = getattr(VllmConfig, "compute_hash", None)
    if not callable(orig_compute_hash):
        return False
    if getattr(orig_compute_hash, "_beryl_wrapped", False):
        _STATE["patched_compile_hash"] = True
        return True

    def _wrapped_compute_hash(self, *args, **kwargs) -> str:
        base_hash = orig_compute_hash(self, *args, **kwargs)
        if not env_has_bga_config():
            return base_hash
        m_name = _infer_vllm_model_name(self)
        path = _active_bga_path(model_name=m_name)
        sig = _active_sites_sig_for_path(path)
        if not sig:
            return base_hash
        return hashlib.sha256(f"{base_hash}:{sig}".encode("utf-8")).hexdigest()[: len(str(base_hash))]

    _wrapped_compute_hash._beryl_wrapped = True  # type: ignore[attr-defined]
    VllmConfig.compute_hash = _wrapped_compute_hash
    _STATE["patched_compile_hash"] = True
    return True


def _patch_prefix_cache_salt() -> bool:
    """Stamp content-hashed `cache_salt` for per-request and prompt-tail KV isolation."""
    digest_now, _, has_lr_now = _load_bundle_meta()
    if _STATE["patched_processor"] or not (
        env_per_request() or bool(digest_now) or has_lr_now or bool(env_bga_map())
    ):
        return False
    try:
        from vllm.v1.engine.input_processor import InputProcessor
    except Exception:
        return False

    orig_process = getattr(InputProcessor, "process_inputs", None)
    if orig_process is None:
        return False

    def _wrapped_process_inputs(self, request_id, prompt, params, *args, **kwargs):
        extra = getattr(params, "extra_args", None)
        ctx_gate = _CURRENT_REQ_GATE.get()
        prov = _CURRENT_REQ_PROVENANCE.get()
        gate = env_default_gate() if ctx_gate is None else ctx_gate
        if isinstance(extra, dict) and "beryl_gate" in extra:
            gate = 1 if int(extra["beryl_gate"]) != 0 else 0
        m_name = _infer_vllm_model_name(self)
        if m_name and _STATE["model_name"] is None:
            _STATE["model_name"] = m_name
        active_path = _active_bga_path(model_name=m_name, strict_map=True)
        digest, st_sens, has_lr = _load_bundle_meta(bga_path=active_path or "")
        eff_digest = digest or ("brl100000000" if has_lr else None)
        existing_salt = (
            prompt.get("cache_salt")
            if isinstance(prompt, dict) and isinstance(prompt.get("cache_salt"), str)
            else None
        )
        res = orig_process(self, request_id, prompt, params, *args, **kwargs)
        p_ids = getattr(res, "prompt_token_ids", None)
        if p_ids is None and isinstance(prompt, dict):
            p_ids = prompt.get("prompt_token_ids")
        tok_obj = getattr(self, "tokenizer", None)
        if hasattr(tok_obj, "get_lora_tokenizer") and not hasattr(tok_obj, "apply_chat_template"):
            try:
                tok_obj = tok_obj.get_lora_tokenizer(None)
            except Exception:
                pass
        if tok_obj is not None and _STATE["engine_tokenizer"] is None:
            _STATE["engine_tokenizer"] = tok_obj
        tail_k: int | None = None
        if int(gate) == 0 or not eff_digest:
            salt = compose_cache_salt(gate, digest=None, existing_salt=existing_salt)
        elif not st_sens and not has_lr:
            tail_k = 0
            salt = compose_cache_salt(
                gate,
                digest=eff_digest,
                existing_salt=existing_salt,
                prefill_tail_tokens=0,
                prompt_hash=None,
            )
        else:
            tail_k = resolve_prefill_tail_tokens(
                tok_obj, prompt_token_ids=p_ids, provenance=prov
            )
            if has_lr and tail_k < 1:
                tail_k = 1
            p_hash = compute_prompt_identity_hash(p_ids) if (tail_k > 0 and p_ids is not None) else None
            salt = compose_cache_salt(
                gate,
                digest=eff_digest,
                existing_salt=existing_salt,
                prefill_tail_tokens=tail_k,
                prompt_hash=p_hash,
            )
        if hasattr(res, "cache_salt"):
            res.cache_salt = salt
        # Propagate gate and prefill-tail count through `sampling_params.extra_args` because vLLM v1
        # Scheduler keeps `cache_salt` for prefix hashing and forwards `sampling_params` (not `cache_salt`)
        # inside `NewRequestData` to GPUModelRunner workers.
        sp = getattr(res, "sampling_params", None)
        if sp is None:
            sp = getattr(res, "params", None)
        if sp is not None and hasattr(sp, "extra_args"):
            extra_copy = dict(sp.extra_args) if isinstance(sp.extra_args, dict) else {}
            extra_copy["beryl_gate"] = 1 if int(gate) != 0 else 0
            if tail_k is not None:
                extra_copy["beryl_tail_k"] = int(tail_k)
            sp.extra_args = extra_copy
        return res

    InputProcessor.process_inputs = _wrapped_process_inputs
    _STATE["patched_processor"] = True
    return True


def _patch_api_server() -> bool:
    """Attach fail-closed HTTP gate middleware to vLLM's OpenAI FastAPI app when available."""
    if _STATE["patched_api_server"] or not env_per_request():
        return False
    targets: list[Any] = []
    try:
        import vllm.entrypoints.openai.api_server as api_srv

        targets.append(api_srv)
    except Exception:
        pass
    # Also patch `__main__` when launched via `python -m vllm.entrypoints.openai.api_server`,
    # where `api_server.py` executes as `__main__` rather than `sys.modules["vllm.entrypoints.openai.api_server"]`.
    main_mod = sys.modules.get("__main__")
    if main_mod is not None and main_mod not in targets:
        main_file = str(getattr(main_mod, "__file__", "") or "")
        if main_file.endswith("api_server.py") and callable(getattr(main_mod, "build_app", None)):
            targets.append(main_mod)

    patched_any = False
    for mod in targets:
        orig_build_app = getattr(mod, "build_app", None)
        if callable(orig_build_app) and not getattr(orig_build_app, "_beryl_wrapped", False):
            def _make_wrapped_build_app(_orig=orig_build_app):
                def _wrapped_build_app(*args, **kwargs):
                    app = _orig(*args, **kwargs)
                    if app is not None and hasattr(app, "add_middleware") and not getattr(app, "_beryl_mw", False):
                        # Newer vLLM builds eagerly materialize `app.middleware_stack` inside `build_app()`,
                        # which causes Starlette's `add_middleware()` to raise unless cleared and rebuilt.
                        was_built = getattr(app, "middleware_stack", None) is not None
                        if was_built:
                            app.middleware_stack = None
                        app.add_middleware(BerylVLLMAsgiMiddleware)
                        if was_built and callable(getattr(app, "build_middleware_stack", None)):
                            app.middleware_stack = app.build_middleware_stack()
                        app._beryl_mw = True
                    return app

                _wrapped_build_app._beryl_wrapped = True  # type: ignore[attr-defined]
                return _wrapped_build_app

            mod.build_app = _make_wrapped_build_app()
            patched_any = True
    if patched_any:
        _STATE["patched_api_server"] = True
    return patched_any


def register() -> None:
    """Official ``vllm.general_plugins`` entry point (idempotent, fail-closed on invalid `.bga`)."""
    if _STATE["registered"]:
        return
    path_str = env_bga_path()
    map_raw = env_bga_map()
    per_req = env_per_request()
    if not path_str and not map_raw:
        if per_req:
            raise RuntimeError(
                "[beryl-vllm] BERYL_PER_REQUEST=1 requires BERYL_BGA_PATH or BERYL_BGA_MAP to be set."
            )
        return

    validated_any = False
    if path_str:
        try:
            bundle = load_bundle(path_str, require_stateless=True)
        except Exception as exc:
            raise RuntimeError(f"[beryl-vllm] Failed to load Beryl artifact {path_str}: {exc}") from exc
        _STATE["digest_by_path"][path_str] = bundle.residual_digest
        _STATE["meta_by_path"][path_str] = (bundle.is_stage_sensitive, bundle.has_lowrank)
        validated_any = True

    if map_raw:
        try:
            mapping = parse_bga_map(map_raw)
        except Exception as exc:
            raise RuntimeError(f"[beryl-vllm] Invalid BERYL_BGA_MAP: {exc}") from exc
        if not mapping and not validated_any and per_req:
            raise RuntimeError("[beryl-vllm] BERYL_BGA_MAP is empty under BERYL_PER_REQUEST=1.")
        for cand in mapping.values():
            cp = str(Path(cand).expanduser())
            try:
                bundle_m = load_bundle(cp, require_stateless=True)
            except FileNotFoundError as exc:
                if per_req:
                    raise RuntimeError(f"[beryl-vllm] BERYL_BGA_MAP artifact not found: {cp}") from exc
                continue
            except Exception as exc:
                raise RuntimeError(f"[beryl-vllm] Failed to load BERYL_BGA_MAP artifact {cp}: {exc}") from exc
            _STATE["digest_by_path"][cp] = bundle_m.residual_digest
            _STATE["meta_by_path"][cp] = (bundle_m.is_stage_sensitive, bundle_m.has_lowrank)
            validated_any = True

    if not validated_any:
        if per_req:
            raise RuntimeError("[beryl-vllm] No valid .bga artifact resolved from BERYL_BGA_PATH / BERYL_BGA_MAP.")
        return

    parse_prefill_tail_spec(os.environ.get("BERYL_PREFILL_TAIL_TOKENS"))
    _STATE["registered"] = True
    _ensure_custom_op_registered()
    _patch_vllm_compile_cache_hash()
    ok_runner_v1 = _patch_gpu_model_runner()
    ok_runner_v2 = _patch_gpu_model_runner_v2()
    ok_runner = ok_runner_v1 or ok_runner_v2
    ok_proc = _patch_prefix_cache_salt()
    _patch_api_server()
    import importlib.util

    if per_req and importlib.util.find_spec("vllm") is not None and not (ok_runner and ok_proc):
        raise RuntimeError(
            f"[beryl-vllm] Fail-closed upstream vLLM symbol drift under BERYL_PER_REQUEST=1 "
            f"(patched_runner={ok_runner}, patched_processor={ok_proc})."
        )
