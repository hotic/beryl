"""SGLang per-request 0/1 BGA soft-gate, RadixCache isolation, and BOP1 hook.

Features:
- Zero-fork integration via `sys.meta_path` import hook (`sitecustomize.py`).
- Strict fail-closed startup validation when per-request mode is enabled.
- Explicit upstream compatibility contracts (`_PATCH_CONTRACTS`) with structured
  version/symbol drift diagnostics (`get_sglang_hook_diagnostics()`).
- Single-point frozen `K` and prompt-identity RadixCache isolation via
  `TokenizerManager._create_tokenized_object`.
- CUDA Graph safety: fixed-address `token_gate_mask` updated in-place before replay
  with automatic padding-tail zeroing.
- TP > 1 layer-boundary interception supporting AllReduce-before-BGA placement.
"""

from __future__ import annotations

import contextlib
from dataclasses import dataclass
import importlib
import importlib.abc
import importlib.metadata
import importlib.util
import sys
from typing import Any, Callable

import torch

from beryl.bundle import probe_artifact_geometry
from beryl.format import TokenGate
from beryl_triton.bop_sidecar import resolve_think_close_seq, resolve_think_token_ids
from beryl_triton.sglang_protocol import (
    CACHE_SALT_GATE0,
    CACHE_SALT_GATE1,
    CACHE_SALT_PREFIX,
    DEFAULT_BODY_FIELD,
    DEFAULT_HEADER_NAME,
    PROVENANCE_CHAT_TEMPLATE,
    PROVENANCE_UNKNOWN,
    BerylAsgiMiddleware,
    _CURRENT_REQ_GATE,
    _CURRENT_REQ_PROVENANCE,
    build_lowrank_rows_for_batch,
    build_token_gates_for_batch,
    compose_cache_salt,
    current_has_lowrank,
    current_is_stage_sensitive,
    current_residual_digest,
    env_bga_map,
    env_bga_path,
    env_body_field,
    env_capture_dir,
    env_default_gate,
    env_has_bga_config,
    env_header_name,
    env_per_request,
    env_telemetry_sock,
    env_tp_sync_mode,
    env_trace_batch,
    extract_next_token_logits,
    find_think_close_cut,
    freeze_request_cache_salt,
    infer_in_think_reverse,
    make_cache_salt,
    parse_and_strip_request,
    parse_bga_map,
    parse_cache_salt_gate,
    parse_cache_salt_tail_tokens,
    parse_single_gate_header,
    resolve_bga_path_for_model,
    resolve_prefill_tail_tokens,
    set_active_bga_path,
    set_cached_residual_digest,
    truncate_spec_tokens_at_think_close,
    validate_startup_env,
)
from beryl_triton.sglang_telemetry import maybe_capture_last_token, start_telemetry_server_once
from beryl_triton.sidecar import BGARuntimeSidecar, _canonical_device

# Verified upstream SGLang version range for the zero-fork internal module patchers below.
TESTED_SGLANG_RANGE = ">=0.5.0,<0.6.0"


@dataclass(frozen=True)
class PatchContract:
    """Declarative compatibility contract for an upstream SGLang internal module."""

    key: str
    module: str
    tier: str  # "core" | "architecture"
    required_attrs: tuple[str, ...] = ()
    any_of_attrs: tuple[str, ...] = ()


_PATCH_CONTRACTS: dict[str, PatchContract] = {
    "http_server": PatchContract(
        key="http_server",
        module="sglang.srt.entrypoints.http_server",
        tier="core",
        required_attrs=("app",),
    ),
    "tokenizer_manager": PatchContract(
        key="tokenizer_manager",
        module="sglang.srt.managers.tokenizer_manager",
        tier="core",
        required_attrs=("TokenizerManager.generate_request",),
    ),
    "scheduler": PatchContract(
        key="scheduler",
        module="sglang.srt.managers.scheduler",
        tier="core",
        required_attrs=("Scheduler.run_batch",),
    ),
    "forward_batch_info": PatchContract(
        key="forward_batch_info",
        module="sglang.srt.model_executor.forward_batch_info",
        tier="core",
        required_attrs=("ForwardBatch.init_new",),
    ),
    "model_runner": PatchContract(
        key="model_runner",
        module="sglang.srt.model_executor.model_runner",
        tier="core",
        required_attrs=("ModelRunner._forward_raw",),
    ),
    "layer_boundary_prepare": PatchContract(
        key="layer_boundary_prepare",
        module="sglang.srt.layers.layer_boundary.prepare",
        tier="architecture",
        required_attrs=("_reduce_update_read",),
    ),
    "layer_boundary_residual_batch": PatchContract(
        key="layer_boundary_residual_batch",
        module="sglang.srt.layers.layer_boundary.residual.batch",
        tier="architecture",
        required_attrs=("final_norm",),
    ),
    "qwen4_exp": PatchContract(
        key="qwen4_exp",
        module="sglang.srt.models.qwen4_exp",
        tier="architecture",
        required_attrs=(
            "Qwen4ExpLayerExtensionMixin._init_qwen4_exp_layer_extensions",
            "Qwen4ExpLayerExtensionMixin._attn_combine",
            "Qwen4ExpLayerExtensionMixin._ffn_combine",
        ),
    ),
    "qwen3_5": PatchContract(
        key="qwen3_5",
        module="sglang.srt.models.qwen3_5",
        tier="architecture",
        any_of_attrs=("Qwen3_5LinearDecoderLayer", "Qwen3_5AttentionDecoderLayer"),
    ),
    "speculative_eagle_worker": PatchContract(
        key="speculative_eagle_worker",
        module="sglang.srt.speculative.eagle_worker",
        tier="optional",
        any_of_attrs=("EAGLEWorker.verify", "EagleWorker.verify"),
    ),
    "speculative_standalone_worker": PatchContract(
        key="speculative_standalone_worker",
        module="sglang.srt.speculative.standalone_worker",
        tier="optional",
        any_of_attrs=("StandaloneWorker.verify",),
    ),
}

_STATE: dict[str, Any] = {
    "installed": False,
    "startup_error": None,
    "sidecars": {},        # device_str -> BGARuntimeSidecar
    "model_name": None,
    "engine_tokenizer": None,
    "patched_mods": set(),
    "drift_warnings": [],  # list[dict[str, Any]]
    "kmp_matched_by_req": {},  # req_id -> int KMP prefix state for multi-token </think>
    "active_fb": None,
    "active_schedule_batch": None,
    "telemetry_started": False,
    "capture_buf": {},     # site_id -> numpy float32 [N]
    "bespoke_layer_hooks": 0,
    "attached_model_ids": set(),
}


def detect_sglang_version() -> str | None:
    """Best-effort detection of the installed SGLang version."""
    mod = sys.modules.get("sglang")
    if mod is not None:
        ver = getattr(mod, "__version__", None)
        if ver:
            return str(ver)
    try:
        return importlib.metadata.version("sglang")
    except Exception:
        return None


def _has_dotted_attr(obj: Any, dotted: str) -> bool:
    cur = obj
    for part in dotted.split("."):
        if not hasattr(cur, part):
            return False
        cur = getattr(cur, part)
    return cur is not None


def _verify_contract(mod: Any, key: str) -> bool:
    """Verify upstream module symbols against its PatchContract, recording drift warnings cleanly."""
    contract = _PATCH_CONTRACTS[key]
    missing_req = [a for a in contract.required_attrs if not _has_dotted_attr(mod, a)]
    missing_any = (
        bool(contract.any_of_attrs)
        and not any(_has_dotted_attr(mod, a) for a in contract.any_of_attrs)
    )
    if not missing_req and not missing_any:
        return True

    ver = detect_sglang_version() or "unknown"
    detail = {
        "key": key,
        "module": contract.module,
        "tier": contract.tier,
        "sglang_version": ver,
        "tested_range": TESTED_SGLANG_RANGE,
        "missing_required": missing_req,
        "missing_any_of": list(contract.any_of_attrs) if missing_any else [],
    }
    _STATE["drift_warnings"].append(detail)
    missing_desc = ", ".join(missing_req or contract.any_of_attrs)
    if contract.tier == "core" and env_per_request():
        raise RuntimeError(
            f"[beryl-sglang] fail-closed core contract drift in {contract.module} "
            f"(sglang={ver}, tested={TESTED_SGLANG_RANGE}): missing [{missing_desc}]"
        )
    print(
        f"[beryl-sglang][compat-warning] upstream symbol drift in {contract.module} "
        f"(tier={contract.tier}, sglang={ver}, tested={TESTED_SGLANG_RANGE}): "
        f"missing [{missing_desc}]; skipping patch cleanly.",
        flush=True,
    )
    return False


def get_sglang_hook_diagnostics() -> dict[str, Any]:
    """Return structured runtime diagnostics for SGLang zero-fork compatibility auditing."""
    return {
        "installed": bool(_STATE["installed"]),
        "startup_error": _STATE.get("startup_error"),
        "sglang_version": detect_sglang_version(),
        "tested_range": TESTED_SGLANG_RANGE,
        "patched_modules": sorted(_STATE["patched_mods"]),
        "drift_warnings": list(_STATE["drift_warnings"]),
        "registered_targets": sorted(_TARGET_PATCHERS.keys()),
    }


def _maybe_capture_last_token(hidden_states: torch.Tensor, site: int, forward_batch: Any) -> None:
    maybe_capture_last_token(_STATE, hidden_states, site, forward_batch)


def _start_telemetry_server_once() -> None:
    start_telemetry_server_once(_STATE)


def _finish_request(rid: str) -> None:
    _STATE["kmp_matched_by_req"].pop(rid, None)
    for sc in list(_STATE["sidecars"].values()):
        if sc is not None:
            sc.finish_request(rid)


def _retract_request(rid: str) -> None:
    """Reset ephemeral `BOP1` decode state on KV preemption while keeping `BRL1` `AutoRoute` latches intact."""
    _STATE["kmp_matched_by_req"].pop(rid, None)
    for sc in list(_STATE["sidecars"].values()):
        if sc is not None and sc.bop is not None:
            sc.bop.finish_request(rid)


_finish_bop_request = _finish_request


def _infer_sglang_model_name(obj: Any) -> str | None:
    if obj is None:
        return None
    srv = getattr(obj, "server_args", None)
    for cand in (
        getattr(srv, "served_model_name", None) if srv is not None else None,
        getattr(srv, "model_path", None) if srv is not None else None,
        getattr(getattr(obj, "model_config", None), "path", None),
        getattr(getattr(getattr(obj, "model_config", None), "hf_config", None), "_name_or_path", None),
        getattr(getattr(obj, "config", None), "_name_or_path", None),
        getattr(obj, "_name_or_path", None),
    ):
        if isinstance(cand, str) and cand.strip():
            return cand.strip()
    return None


def _resolve_sglang_bga_path(
    *,
    model_name: str | None = None,
    expected_layers: int | None = None,
    expected_embd: int | None = None,
    strict_map: bool = False,
) -> str | None:
    eff_name = model_name or _STATE.get("model_name")
    path_str = resolve_bga_path_for_model(model_name=eff_name)
    if path_str is None and env_bga_map() and not eff_name and (expected_layers is not None or expected_embd is not None):
        path_str = resolve_bga_path_for_model(
            model_name=None,
            n_layers=expected_layers,
            n_embd=expected_embd,
        )
    if path_str:
        set_active_bga_path(path_str)
    elif eff_name is not None:
        set_active_bga_path(None)
        if strict_map and env_per_request() and env_bga_map():
            raise RuntimeError(
                f"[beryl-sglang] Model {eff_name!r} did not match any entry in BERYL_BGA_MAP "
                "under BERYL_PER_REQUEST=1."
            )
    return path_str


def _sglang_has_inflight_requests(forward_batch: Any, sc: BGARuntimeSidecar) -> bool:
    sb = _STATE.get("active_schedule_batch")
    if sb is not None and bool(getattr(sb, "reqs", None)):
        return True
    if forward_batch is not None:
        fwd_mode = getattr(forward_batch, "forward_mode", None)
        is_idle = bool(fwd_mode is not None and hasattr(fwd_mode, "is_idle") and fwd_mode.is_idle())
        if not is_idle:
            if int(getattr(forward_batch, "batch_size", 0) or 0) > 0:
                return True
            if bool(getattr(forward_batch, "_beryl_req_ids", None)):
                return True
    if sc.bop is not None and bool(sc.bop._trackers):
        return True
    if sc.lowrank is not None and bool(sc.lowrank._req_to_slot):
        return True
    return False


def _try_reload_sidecar(sc: BGARuntimeSidecar, *, allow_residual_change: bool) -> bool:
    if not sc.hot_reload:
        return False
    if sc.device.type == "cuda" and torch.cuda.is_current_stream_capturing():
        return False
    if sc.maybe_reload(allow_residual_change=allow_residual_change):
        set_cached_residual_digest(
            sc.path,
            sc.residual_digest,
            is_stage_sensitive=sc.is_stage_sensitive,
            has_lowrank=sc.has_lowrank,
        )
        return True
    return False


def get_or_create_sidecar(
    device: torch.device | str,
    *,
    expected_layers: int | None = None,
    expected_embd: int | None = None,
    model_name: str | None = None,
) -> BGARuntimeSidecar:
    path_str = _resolve_sglang_bga_path(
        model_name=model_name,
        expected_layers=expected_layers,
        expected_embd=expected_embd,
    )
    if not path_str:
        raise RuntimeError("Neither BERYL_BGA_PATH nor BERYL_BGA_MAP resolved a .bga artifact")
    dev = _canonical_device(device)
    key = str(dev)
    sc = _STATE["sidecars"].get(key)
    if sc is None:
        per_req = env_per_request()
        def_gate = env_default_gate()
        sc = BGARuntimeSidecar(
            path_str,
            device=dev,
            cuda_graph_safe=True,
            per_request_gate=per_req,
            default_gate=def_gate,
            telemetry=(bool(env_telemetry_sock()) or None),
            hot_reload=None,
        )
        # If any axis is stage-sensitive (THINK_ONLY / StageMask != ALL) or embeds BRL1,
        # enable token_gate plumbing automatically even in global mode.
        if sc.is_stage_sensitive and not sc.per_request_gate:
            sc.set_per_request(True)
        set_cached_residual_digest(
            path_str,
            sc.residual_digest,
            is_stage_sensitive=sc.is_stage_sensitive,
            has_lowrank=sc.has_lowrank,
        )
        _STATE["sidecars"][key] = sc
        _start_telemetry_server_once()
        n_act = sum(1 for x in sc.active_sites if x)
        ver_str = f"v{sc.table.version}" if sc.table is not None else "probe_only"
        n_axes = sc.table.n_axes if sc.table is not None else 0
        print(
            f"[beryl-sglang] loaded {path_str} "
            f"({ver_str}, mode={'per_request' if per_req else 'global'}, "
            f"default_gate={def_gate}, active_sites={n_act}/{len(sc.active_sites)}, "
            f"axes={n_axes}, bop={int(sc.has_bop)}, brl={int(sc.has_lowrank)}, "
            f"digest={sc.residual_digest or 'none'}, "
            f"L={sc.n_layers}, N={sc.n_embd}, "
            f"use_triton={sc.use_triton}, sglang={detect_sglang_version() or 'unknown'})",
            flush=True,
        )
    if expected_layers is not None and sc.n_layers != expected_layers:
        raise RuntimeError(
            f"Beryl layer mismatch: table has {sc.n_layers}, model has {expected_layers}"
        )
    if expected_embd is not None and sc.n_embd != expected_embd:
        raise RuntimeError(
            f"Beryl hidden_size mismatch: table has {sc.n_embd}, model has {expected_embd}"
        )
    return sc


def _resolve_tp_info() -> tuple[int, int, Any]:
    try:
        from sglang.srt.distributed import (
            get_tensor_model_parallel_group,
            get_tensor_model_parallel_rank,
            get_tensor_model_parallel_world_size,
        )
    except Exception:
        return 1, 0, None

    try:
        tp_size = int(get_tensor_model_parallel_world_size())
        tp_rank = int(get_tensor_model_parallel_rank())
    except Exception:
        return 1, 0, None

    if tp_size <= 1:
        return 1, 0, None
    grp = get_tensor_model_parallel_group()
    tp_grp = getattr(grp, "device_group", None)
    if tp_grp is None:
        raise RuntimeError(
            f"Beryl detected SGLang TP={tp_size} > 1 without an initialized tensor_model_parallel_group().device_group"
        )
    return tp_size, tp_rank, tp_grp


def _resolve_attn_tp_info() -> tuple[int, int, Any]:
    try:
        from sglang.srt.layers.dp_attention import (
            get_attention_tp_group,
            get_attention_tp_rank,
            get_attention_tp_size,
        )

        atp_size = int(get_attention_tp_size())
        atp_rank = int(get_attention_tp_rank())
        atp_grp = get_attention_tp_group().device_group if atp_size > 1 else None
        return atp_size, atp_rank, atp_grp
    except Exception:
        return 1, 0, None


def _resolve_pp_size(runner_or_sched: Any = None) -> int:
    srv_args = getattr(runner_or_sched, "server_args", None)
    pp_arg = int(getattr(srv_args, "pp_size", 1) or 1) if srv_args is not None else 1
    if pp_arg > 1:
        return pp_arg
    try:
        from sglang.srt.distributed import get_pp_group

        return int(get_pp_group().world_size)
    except Exception:
        return 1


def _assert_supported_parallelism(runner_or_sched: Any = None) -> None:
    pp_size = _resolve_pp_size(runner_or_sched)
    if pp_size > 1:
        raise RuntimeError(
            f"Beryl does not support SGLang Pipeline Parallelism (pp_size={pp_size} > 1); "
            "cross-layer consensus, BOP1, and BRL1 require all 2*L sites on the same worker."
        )
    srv_args = getattr(runner_or_sched, "server_args", None)
    if srv_args is not None and bool(getattr(srv_args, "enable_dp_attention", False)):
        raise RuntimeError(
            "Beryl does not support SGLang --enable-dp-attention: "
            "DP-local attention rows and gathered global FFN rows do not share row indexing."
        )


def _patch_http_server(mod: Any) -> None:
    if "http_server" in _STATE["patched_mods"] or not _verify_contract(mod, "http_server"):
        return
    mod.app.add_middleware(BerylAsgiMiddleware)
    _STATE["patched_mods"].add("http_server")


def _patch_tokenizer_manager(mod: Any) -> None:
    if "tokenizer_manager" in _STATE["patched_mods"] or not _verify_contract(mod, "tokenizer_manager"):
        return
    cls = mod.TokenizerManager
    orig_gen = cls.generate_request
    orig_create_tok = getattr(cls, "_create_tokenized_object", None)
    has_create_tok = callable(orig_create_tok)

    def _resolve_req_gate_and_prov(obj: Any, request: Any) -> tuple[int, str]:
        gate = _CURRENT_REQ_GATE.get()
        prov = _CURRENT_REQ_PROVENANCE.get()
        if request is not None:
            scope_state = getattr(request, "scope", {}).get("state", {})
            if gate is None:
                gate = scope_state.get("beryl_gate")
            if prov == PROVENANCE_UNKNOWN:
                prov = scope_state.get("beryl_provenance", PROVENANCE_UNKNOWN)
        if gate is None:
            gate = env_default_gate()
        return int(gate), str(prov)

    def _wrapped_generate_request(self, obj, request=None):
        tok = getattr(self, "tokenizer", None)
        if tok is not None and _STATE["engine_tokenizer"] is None:
            _STATE["engine_tokenizer"] = tok
        m_name = _infer_sglang_model_name(self)
        if m_name:
            _STATE["model_name"] = m_name
            _resolve_sglang_bga_path(model_name=m_name)
        digest = current_residual_digest()
        st_sens = current_is_stage_sensitive()
        has_lr = current_has_lowrank()
        if (env_per_request() or (env_has_bga_config() and (digest or has_lr))) and hasattr(obj, "cache_salt"):
            gate, prov = _resolve_req_gate_and_prov(obj, request)
            try:
                obj._beryl_req_meta = (gate, prov)
            except Exception:
                pass
            existing = getattr(obj, "cache_salt", None)
            if has_create_tok:
                # Stamp base gate salt now; `_create_tokenized_object` freezes `:tk<K>:ph<hash>`
                # once `input_ids` has been tokenized for each individual request.
                if isinstance(existing, list):
                    obj.cache_salt = [
                        compose_cache_salt(
                            gate, digest=None, existing_salt=item if isinstance(item, str) else None
                        )
                        for item in existing
                    ]
                else:
                    obj.cache_salt = compose_cache_salt(
                        gate, digest=None, existing_salt=existing if isinstance(existing, str) else None
                    )
            else:
                raw_ids = getattr(obj, "input_ids", None)
                if isinstance(existing, list):
                    salts = []
                    for idx, item in enumerate(existing):
                        seq = (
                            raw_ids[idx]
                            if (
                                isinstance(raw_ids, list)
                                and idx < len(raw_ids)
                                and isinstance(raw_ids[idx], (list, tuple))
                            )
                            else None
                        )
                        s_i, _ = freeze_request_cache_salt(
                            gate=gate,
                            digest=digest,
                            existing_salt=item if isinstance(item, str) else None,
                            tokenizer=tok,
                            prompt_token_ids=seq,
                            provenance=prov,
                            stage_sensitive=st_sens,
                            has_lowrank=has_lr,
                        )
                        salts.append(s_i)
                    obj.cache_salt = salts
                else:
                    seq = (
                        raw_ids
                        if (isinstance(raw_ids, (list, tuple)) and (not raw_ids or isinstance(raw_ids[0], int)))
                        else None
                    )
                    obj.cache_salt, _ = freeze_request_cache_salt(
                        gate=gate,
                        digest=digest,
                        existing_salt=existing if isinstance(existing, str) else None,
                        tokenizer=tok,
                        prompt_token_ids=seq,
                        provenance=prov,
                        stage_sensitive=st_sens,
                        has_lowrank=has_lr,
                    )
        return orig_gen(self, obj, request=request)

    cls.generate_request = _wrapped_generate_request

    if has_create_tok:
        def _wrapped_create_tokenized_object(self, obj, input_text, input_ids, *args, **kwargs):
            tok_obj = orig_create_tok(self, obj, input_text, input_ids, *args, **kwargs)
            digest = current_residual_digest()
            st_sens = current_is_stage_sensitive()
            has_lr = current_has_lowrank()
            if (env_per_request() or (env_has_bga_config() and (digest or has_lr))) and hasattr(tok_obj, "cache_salt"):
                meta = getattr(obj, "_beryl_req_meta", None)
                if meta is not None:
                    gate, prov = int(meta[0]), str(meta[1])
                else:
                    gate = parse_cache_salt_gate(
                        getattr(tok_obj, "cache_salt", None), default_gate=env_default_gate()
                    )
                    prov = _CURRENT_REQ_PROVENANCE.get()
                existing = getattr(tok_obj, "cache_salt", None)
                salt, tail_k = freeze_request_cache_salt(
                    gate=gate,
                    digest=digest,
                    existing_salt=existing if isinstance(existing, str) else None,
                    tokenizer=getattr(self, "tokenizer", None),
                    prompt_token_ids=input_ids,
                    provenance=prov,
                    stage_sensitive=st_sens,
                    has_lowrank=has_lr,
                )
                tok_obj.cache_salt = salt
                try:
                    tok_obj._beryl_tail_k = tail_k
                except Exception:
                    pass
            return tok_obj

        cls._create_tokenized_object = _wrapped_create_tokenized_object

    _STATE["patched_mods"].add("tokenizer_manager")


def _infer_req_in_think(
    req: Any,
    t_start: int | None,
    t_end: int | None,
    t_close_seq: tuple[int, ...] | None = None,
) -> bool:
    """Infer whether `req` is currently inside `<think>` via reverse/KMP token scan."""
    return infer_in_think_reverse(
        getattr(req, "origin_input_ids", None),
        getattr(req, "output_ids", None),
        t_start,
        t_end,
        t_close_seq,
    )


def _stamp_forward_batch(fb: Any, batch: Any, model_runner: Any) -> None:
    """Attach per-request gate masks, stage-aware `<think>` bits, and `BRL1` row metadata onto `fb`."""
    in_ids = getattr(fb, "input_ids", None)
    total_tok = int(in_ids.shape[0]) if isinstance(in_ids, torch.Tensor) else None
    def_g = 0 if env_per_request() else env_default_gate()
    tokenizer = getattr(model_runner, "tokenizer", None)
    if tokenizer is None:
        tokenizer = _STATE.get("engine_tokenizer")
    reqs = getattr(batch, "reqs", None) or []
    t_start, t_end = resolve_think_token_ids(tokenizer)
    t_close_seq = resolve_think_close_seq(tokenizer)
    fb._beryl_think_end_id = t_end
    fb._beryl_think_close_seq = t_close_seq
    req_ids = [str(getattr(r, "rid", idx)) for idx, r in enumerate(reqs)]
    req_in_think: list[bool] | None = None
    if t_end is not None or t_close_seq:
        req_in_think = [_infer_req_in_think(r, t_start, t_end, t_close_seq) for r in reqs]
        fb._beryl_req_in_think = req_in_think

    fwd_mode = getattr(fb, "forward_mode", None)
    spec_info = getattr(fb, "spec_info", None)
    is_target_verify = bool(
        fwd_mode is not None and hasattr(fwd_mode, "is_target_verify") and fwd_mode.is_target_verify()
    )
    verify_tok_ids: list[int] | None = None
    if is_target_verify and (t_end is not None or t_close_seq) and isinstance(in_ids, torch.Tensor):
        verify_tok_ids = [int(v) for v in in_ids.detach().cpu().tolist()]
    kmp_map = _STATE["kmp_matched_by_req"]
    req_kmp = [int(kmp_map.get(rid, 0)) for rid in req_ids] if t_close_seq else None
    req_gates, tok_gates = build_token_gates_for_batch(
        batch,
        total_tokens=total_tok,
        default_gate=def_g,
        tokenizer=tokenizer,
        forward_mode=fwd_mode,
        spec_info=spec_info,
        req_in_think=req_in_think,
        think_start_id=t_start,
        think_end_id=t_end,
        think_close_seq=t_close_seq,
        req_kmp_matched=req_kmp,
        input_token_ids=verify_tok_ids,
    )
    fb._beryl_req_gates = req_gates
    fb._beryl_token_gates = tok_gates
    fb._beryl_req_ids = req_ids

    if current_has_lowrank():
        brl_rids, brl_bnds = build_lowrank_rows_for_batch(
            batch,
            req_gates,
            total_tokens=total_tok,
            default_gate=def_g,
            forward_mode=fwd_mode,
            spec_info=spec_info,
        )
        fb._beryl_brl_req_ids = brl_rids
        fb._beryl_brl_is_bnd = brl_bnds


def _patch_scheduler(mod: Any) -> None:
    if "scheduler" in _STATE["patched_mods"] or not _verify_contract(mod, "scheduler"):
        return
    cls = mod.Scheduler
    orig_run_batch = cls.run_batch
    orig_process_result = getattr(cls, "process_batch_result", None)
    orig_release_aborted = getattr(cls, "_release_aborted_request", None)

    def _wrapped_run_batch(self, batch, *args, **kwargs):
        _assert_supported_parallelism(self)
        tok = getattr(self, "tokenizer", None)
        if tok is not None and _STATE["engine_tokenizer"] is None:
            _STATE["engine_tokenizer"] = tok
        if getattr(getattr(self, "server_args", None), "enable_mixed_chunk", False):
            for sc in list(_STATE["sidecars"].values()):
                if sc is not None and sc.bop is not None:
                    raise RuntimeError(
                        "Beryl BOP1 probes do not support SGLang --enable-mixed-chunk (ForwardMode.MIXED)"
                    )
        prev_sb = _STATE["active_schedule_batch"]
        _STATE["active_schedule_batch"] = batch
        try:
            return orig_run_batch(self, batch, *args, **kwargs)
        finally:
            _STATE["active_schedule_batch"] = prev_sb

    cls.run_batch = _wrapped_run_batch

    if callable(orig_process_result):
        def _wrapped_process_batch_result(self, batch, result, *args, **kwargs):
            ret = orig_process_result(self, batch, result, *args, **kwargs)
            for req in getattr(batch, "reqs", None) or ():
                rid = getattr(req, "rid", None)
                if rid is None:
                    continue
                fin_fn = getattr(req, "finished", None)
                if callable(fin_fn) and fin_fn():
                    _finish_request(str(rid))
                elif getattr(req, "is_retracted", False):
                    _retract_request(str(rid))
            running_b = getattr(self, "running_batch", None)
            if not getattr(running_b, "reqs", None):
                for sc in list(_STATE["sidecars"].values()):
                    if sc is not None and sc.hot_reload:
                        _try_reload_sidecar(sc, allow_residual_change=True)
            return ret

        cls.process_batch_result = _wrapped_process_batch_result

    if callable(orig_release_aborted):
        def _wrapped_release_aborted_request(self, req, *args, **kwargs):
            ret = orig_release_aborted(self, req, *args, **kwargs)
            rid = getattr(req, "rid", None)
            if rid is not None:
                _finish_request(str(rid))
            running_b = getattr(self, "running_batch", None)
            if not getattr(running_b, "reqs", None):
                for sc in list(_STATE["sidecars"].values()):
                    if sc is not None and sc.hot_reload:
                        _try_reload_sidecar(sc, allow_residual_change=True)
            return ret

        cls._release_aborted_request = _wrapped_release_aborted_request

    _STATE["patched_mods"].add("scheduler")


def _patch_forward_batch_info(mod: Any) -> None:
    if "forward_batch_info" in _STATE["patched_mods"] or not _verify_contract(mod, "forward_batch_info"):
        return
    cls = mod.ForwardBatch
    orig_init_new = cls.init_new.__func__

    @classmethod
    def _wrapped_init_new(c, batch, model_runner, *args, **kwargs):
        fb = orig_init_new(c, batch, model_runner, *args, **kwargs)
        if env_has_bga_config() and not getattr(model_runner, "is_draft_worker", False):
            _stamp_forward_batch(fb, batch, model_runner)
        return fb

    cls.init_new = _wrapped_init_new
    _STATE["patched_mods"].add("forward_batch_info")


def _resolve_sglang_decoder_layers(model: Any) -> Any:
    for path in (
        ("model", "layers"),
        ("language_model", "model", "layers"),
        ("language_model", "layers"),
        ("layers",),
    ):
        cur = model
        ok = True
        for attr in path:
            cur = getattr(cur, attr, None)
            if cur is None:
                ok = False
                break
        if ok and hasattr(cur, "__len__"):
            return cur
    return None


def _sublayer_defers_tp_allreduce(submod: Any) -> bool:
    """Detect SGLang row-parallel projections that defer TP AllReduce (`reduce_results=False`)."""
    if getattr(submod, "reduce_results", True) is False:
        return True
    for proj_name in ("o_proj", "out_proj", "down_proj", "c_proj", "dense_4h_to_h"):
        proj = getattr(submod, proj_name, None)
        if proj is not None and getattr(proj, "reduce_results", True) is False:
            return True
    return False


def _model_has_bespoke_hooks(model: Any) -> bool:
    layers = _resolve_sglang_decoder_layers(model)
    if layers is None:
        return False
    return any(bool(getattr(lyr, "_beryl_bespoke_hooked", False)) for lyr in layers)


def attach_generic_sglang_model(
    model: Any,
    sc: BGARuntimeSidecar,
    *,
    server_args: Any = None,
) -> int:
    """Attach post-AllReduce BGA/BOP/BRL1 forward hooks to standard SGLang decoder models.

    Supports Llama, Qwen2, Qwen3, Qwen3-MoE, Gemma 2/3 (sandwich post-norm), DeepSeek V2/V3,
    Mistral, Mixtral, and other standard SGLang decoder architectures. Fails closed if `PP > 1`,
    if `--enable-dp-attention` is active, if layer count mismatches, if `TP > 1` uses deferred
    `reduce_results=False` without bespoke `layer_boundary` interception, or if any active site
    cannot be resolved.
    """
    if server_args is not None and bool(getattr(server_args, "enable_dp_attention", False)):
        raise RuntimeError(
            "Beryl does not support SGLang --enable-dp-attention: "
            "DP-local attention rows and gathered global FFN rows do not share row indexing."
        )
    model_id = id(model)
    if model_id in _STATE["attached_model_ids"]:
        return 0
    if _model_has_bespoke_hooks(model):
        _STATE["attached_model_ids"].add(model_id)
        return 0
    layers = _resolve_sglang_decoder_layers(model)
    if layers is None:
        if any(sc.active_sites):
            raise RuntimeError(
                f"Beryl could not locate decoder layers on SGLang model {type(model).__name__}"
            )
        _STATE["attached_model_ids"].add(model_id)
        return 0

    if len(layers) != sc.n_layers:
        raise RuntimeError(
            f"Beryl SGLang layer mismatch on {type(model).__name__}: "
            f"model has {len(layers)} layers, artifact expects {sc.n_layers}"
        )

    tp_size, _, _ = _resolve_tp_info()
    capture_active = bool(env_capture_dir())
    attached = 0

    def _make_sglang_hook(site_idx: int):
        def _hook(_mod: Any, _inp: Any, out: Any) -> Any:
            fb = _STATE.get("active_fb")
            h = out[0] if isinstance(out, tuple) else out
            if not isinstance(h, torch.Tensor):
                return out
            _maybe_capture_last_token(h, site_idx, fb)
            cur_sc = get_or_create_sidecar(h.device)
            if not cur_sc.site_active(site_idx):
                return out
            t_sz, t_rk, t_gp = _resolve_tp_info()
            h_out = cur_sc.apply_site(
                h,
                site_idx,
                tp_size=t_sz,
                tp_rank=t_rk,
                tp_group=t_gp,
                tp_sync_mode=env_tp_sync_mode(),
            )
            if isinstance(out, tuple):
                return (h_out,) + out[1:]
            return h_out

        return _hook

    for l_idx, layer in enumerate(layers):
        is_sandwich = hasattr(layer, "post_attention_layernorm") and hasattr(
            layer, "pre_feedforward_layernorm"
        )
        raw_attn = (
            getattr(layer, "linear_attn", None)
            or getattr(layer, "self_attn", None)
            or getattr(layer, "attn", None)
        )
        attn_mod = getattr(layer, "post_attention_layernorm", None) if is_sandwich else raw_attn
        site0 = 2 * l_idx
        if sc.site_active(site0) or capture_active:
            if attn_mod is None:
                if sc.site_active(site0):
                    raise RuntimeError(
                        f"Beryl could not resolve attention sublayer for active site {site0} on {type(layer).__name__}"
                    )
            else:
                if tp_size > 1 and not is_sandwich and raw_attn is not None and _sublayer_defers_tp_allreduce(raw_attn):
                    raise RuntimeError(
                        f"Beryl refused to attach on {type(layer).__name__} site {site0}: "
                        "attention sublayer sets reduce_results=False under TP > 1 (unreduced partial sums)."
                    )
                sc._handles.append(attn_mod.register_forward_hook(_make_sglang_hook(site0)))
                attached += 1

        raw_mlp = (
            getattr(layer, "mlp", None)
            or getattr(layer, "block_sparse_moe", None)
            or getattr(layer, "feed_forward", None)
        )
        mlp_mod = (
            getattr(layer, "post_feedforward_layernorm", None)
            if (is_sandwich and getattr(layer, "post_feedforward_layernorm", None) is not None)
            else raw_mlp
        )
        site1 = 2 * l_idx + 1
        if sc.site_active(site1) or capture_active:
            if mlp_mod is None:
                if sc.site_active(site1):
                    raise RuntimeError(
                        f"Beryl could not resolve FFN/MoE sublayer for active site {site1} on {type(layer).__name__}"
                    )
            else:
                if tp_size > 1 and mlp_mod is raw_mlp and raw_mlp is not None and _sublayer_defers_tp_allreduce(raw_mlp):
                    raise RuntimeError(
                        f"Beryl refused to attach on {type(layer).__name__} site {site1}: "
                        "FFN/MoE sublayer sets reduce_results=False under TP > 1 (unreduced partial sums)."
                    )
                sc._handles.append(mlp_mod.register_forward_hook(_make_sglang_hook(site1)))
                attached += 1

    if any(sc.active_sites) and attached == 0:
        raise RuntimeError(
            f"Beryl attached 0 hooks to SGLang model {type(model).__name__} despite active artifact sites"
        )
    _STATE["attached_model_ids"].add(model_id)
    return attached


def _infer_runner_device(runner: Any) -> torch.device:
    model_obj = getattr(runner, "model", None)
    if model_obj is not None and hasattr(model_obj, "parameters"):
        try:
            first_param = next(model_obj.parameters(), None)
            if isinstance(first_param, torch.Tensor):
                return first_param.device
        except Exception:
            pass
    raw_dev = getattr(runner, "device", "cuda")
    if isinstance(raw_dev, torch.device):
        return raw_dev
    gpu_id = getattr(runner, "gpu_id", None)
    if str(raw_dev) == "cuda" and isinstance(gpu_id, int) and gpu_id >= 0:
        return torch.device(f"cuda:{gpu_id}")
    return torch.device(raw_dev)


def _patch_model_runner(mod: Any) -> None:
    if "model_runner" in _STATE["patched_mods"] or not _verify_contract(mod, "model_runner"):
        return
    cls = mod.ModelRunner
    orig_load_model = getattr(cls, "load_model", None)
    orig_forward_raw = cls._forward_raw

    if callable(orig_load_model):
        def _wrapped_load_model(self, *args, **kwargs):
            _assert_supported_parallelism(self)
            res = orig_load_model(self, *args, **kwargs)
            m_name = _infer_sglang_model_name(self)
            if m_name:
                _STATE["model_name"] = m_name
            if not getattr(self, "is_draft_worker", False) and env_has_bga_config():
                resolved = _resolve_sglang_bga_path(model_name=m_name, strict_map=True)
                if resolved:
                    dev = _infer_runner_device(self)
                    sc = get_or_create_sidecar(dev, model_name=m_name)
                    model_obj = getattr(self, "model", None)
                    if (
                        model_obj is not None
                        and not _model_has_bespoke_hooks(model_obj)
                        and id(model_obj) not in _STATE["attached_model_ids"]
                    ):
                        attach_generic_sglang_model(
                            model_obj,
                            sc,
                            server_args=getattr(self, "server_args", None),
                        )
            return res

        cls.load_model = _wrapped_load_model

    def _wrapped_forward_raw(self, forward_batch, *args, **kwargs):
        if getattr(self, "is_draft_worker", False):
            return orig_forward_raw(self, forward_batch, *args, **kwargs)

        prev_fb = _STATE["active_fb"]
        _STATE["active_fb"] = forward_batch
        try:
            if env_has_bga_config():
                _assert_supported_parallelism(self)
                m_name = _infer_sglang_model_name(self)
                if m_name and _STATE["model_name"] is None:
                    _STATE["model_name"] = m_name
                tok_self = getattr(self, "tokenizer", None)
                if tok_self is not None and _STATE["engine_tokenizer"] is None:
                    _STATE["engine_tokenizer"] = tok_self
                if not hasattr(forward_batch, "_beryl_req_ids"):
                    active_sb = _STATE.get("active_schedule_batch")
                    if active_sb is not None:
                        _stamp_forward_batch(forward_batch, active_sb, self)
                in_ids = getattr(forward_batch, "input_ids", None)
                dev = (
                    in_ids.device
                    if isinstance(in_ids, torch.Tensor)
                    else torch.device(getattr(self, "device", "cuda"))
                )
                sc = _STATE["sidecars"].get(str(_canonical_device(dev)))
                if sc is None and _resolve_sglang_bga_path(model_name=m_name, strict_map=True):
                    sc = get_or_create_sidecar(dev, model_name=m_name)

                if sc is not None and sc.hot_reload:
                    allow_res = not _sglang_has_inflight_requests(forward_batch, sc)
                    _try_reload_sidecar(sc, allow_residual_change=allow_res)

                model_obj = getattr(self, "model", None)
                if (
                    sc is not None
                    and model_obj is not None
                    and not _model_has_bespoke_hooks(model_obj)
                    and id(model_obj) not in _STATE["attached_model_ids"]
                ):
                    if getattr(self, "graph_runner", None) is not None and any(sc.active_sites):
                        raise RuntimeError(
                            "Beryl model hooks missed pre-CUDA-Graph attachment; "
                            "ensure install_sglang_hooks() ran before ModelRunner.load_model."
                        )
                    attach_generic_sglang_model(
                        model_obj,
                        sc,
                        server_args=getattr(self, "server_args", None),
                    )

                if sc is not None and sc.bop is not None:
                    if getattr(getattr(self, "server_args", None), "enable_mixed_chunk", False):
                        raise RuntimeError(
                            "Beryl BOP1 probes do not support SGLang --enable-mixed-chunk (ForwardMode.MIXED)"
                        )
                    if isinstance(in_ids, torch.Tensor):
                        sc.bop.validate_capacity(int(in_ids.shape[0]))

                tok_gates = getattr(forward_batch, "_beryl_token_gates", None) or []
                n_rows = int(in_ids.shape[0]) if isinstance(in_ids, torch.Tensor) else len(tok_gates)
                bs = int(getattr(forward_batch, "batch_size", 0) or 0)
                pad_to = max(n_rows, bs, len(tok_gates))
                runner_graph = getattr(self, "graph_runner", None)
                if runner_graph is not None:
                    max_bs = getattr(runner_graph, "max_bs", 0) or 0
                    if max_bs > 0 and n_rows <= max_bs:
                        pad_to = max(pad_to, int(max_bs))

                if sc is not None and sc.per_request_gate:
                    sc.update_token_gate(tok_gates, total_rows=pad_to)
                    if env_trace_batch():
                        req_gates = getattr(forward_batch, "_beryl_req_gates", [])
                        fmode = getattr(forward_batch, "forward_mode", None)
                        print(
                            f"[beryl-sglang-batch] mode={fmode} req_gates={req_gates} "
                            f"n_tokens={len(tok_gates)} pad_to={pad_to}",
                            flush=True,
                        )
                if sc is not None and sc.has_lowrank:
                    brl_rids = getattr(forward_batch, "_beryl_brl_req_ids", None)
                    brl_bnds = getattr(forward_batch, "_beryl_brl_is_bnd", None)
                    if brl_rids is not None and brl_bnds is not None:
                        sc.configure_lowrank_batch(brl_rids, brl_bnds, total_rows=pad_to)
            out = orig_forward_raw(self, forward_batch, *args, **kwargs)
            # Apply read-only embedded BOP1 soft `</think>` logit bias on decode logits if loaded.
            if env_has_bga_config():
                in_ids = getattr(forward_batch, "input_ids", None)
                dev = (
                    in_ids.device
                    if isinstance(in_ids, torch.Tensor)
                    else torch.device(getattr(self, "device", "cuda"))
                )
                sc = _STATE["sidecars"].get(str(_canonical_device(dev)))
                if sc is not None and sc.bop is not None and sc.enabled:
                    fwd_mode = getattr(forward_batch, "forward_mode", None)
                    is_mixed = bool(
                        fwd_mode is not None and hasattr(fwd_mode, "is_mixed") and fwd_mode.is_mixed()
                    )
                    if is_mixed:
                        raise RuntimeError(
                            "Beryl BOP1 probes encountered unsupported ForwardMode.MIXED batch"
                        )
                    logits = extract_next_token_logits(out)
                    think_end_id = getattr(forward_batch, "_beryl_think_end_id", None)
                    if think_end_id is None:
                        tok = getattr(self, "tokenizer", None)
                        if tok is None:
                            tok = _STATE.get("engine_tokenizer")
                        _, think_end_id = resolve_think_token_ids(tok)
                    if isinstance(logits, torch.Tensor) and think_end_id is not None and logits.ndim == 2:
                        is_decode = bool(
                            fwd_mode is not None and hasattr(fwd_mode, "is_decode") and fwd_mode.is_decode()
                        )
                        if is_decode:
                            req_ids = getattr(forward_batch, "_beryl_req_ids", None) or []
                            req_gates = getattr(forward_batch, "_beryl_req_gates", None)
                            req_in_think = getattr(forward_batch, "_beryl_req_in_think", None)
                            tok_count_ok = (
                                not isinstance(in_ids, torch.Tensor)
                                or int(in_ids.shape[0]) == len(req_ids)
                            )
                            if (
                                tok_count_ok
                                and req_ids
                                and req_in_think is not None
                                and len(req_ids) == int(logits.shape[0])
                                and len(req_in_think) == len(req_ids)
                            ):
                                scores = sc.bop.last_scores(len(req_ids))
                                if scores.size >= len(req_ids):
                                    biases = [
                                        0.0
                                        if (req_gates is not None and i < len(req_gates) and int(req_gates[i]) == 0)
                                        else sc.bop.step_request(
                                            rid,
                                            float(scores[i]),
                                            in_think=bool(req_in_think[i]),
                                        )
                                        for i, rid in enumerate(req_ids)
                                    ]
                                    sc.bop.apply_logit_bias(logits, biases, int(think_end_id))
            return out
        finally:
            _STATE["active_fb"] = prev_fb
            if hasattr(forward_batch, "_beryl_pending_site"):
                forward_batch._beryl_pending_site = None
            if hasattr(forward_batch, "_beryl_pending_capture_site"):
                forward_batch._beryl_pending_capture_site = None

    cls._forward_raw = _wrapped_forward_raw
    _STATE["patched_mods"].add("model_runner")


def _patch_layer_boundary_prepare(mod: Any) -> None:
    """Insert BGA after AllReduce and before residual addition in TP > 1 layer boundaries."""
    if "layer_boundary_prepare" in _STATE["patched_mods"] or not _verify_contract(
        mod, "layer_boundary_prepare"
    ):
        return
    orig_rur = mod._reduce_update_read

    def _wrapped_reduce_update_read(
        hidden_states,
        residual,
        forward_batch,
        norm,
        *,
        cache=None,
        gathers_residual,
        fusions,
        read_fusions=(),
        group=None,
        read=None,
        update=None,
        quant_format="",
        post_residual_addition=None,
    ):
        pending_site = getattr(forward_batch, "_beryl_pending_site", None)
        pending_cap = getattr(forward_batch, "_beryl_pending_capture_site", None)
        if pending_site is None and pending_cap is None:
            return orig_rur(
                hidden_states,
                residual,
                forward_batch,
                norm,
                cache=cache,
                gathers_residual=gathers_residual,
                fusions=fusions,
                read_fusions=read_fusions,
                group=group,
                read=read,
                update=update,
                quant_format=quant_format,
                post_residual_addition=post_residual_addition,
            )

        forward_batch._beryl_pending_site = None
        forward_batch._beryl_pending_capture_site = None
        if gathers_residual:
            residual = update.gather_residual_attn_tp(residual)

        sum_group = getattr(mod, "SumGroup", None)
        is_attn_tp = sum_group is not None and group is sum_group.ATTN_TP
        if is_attn_tp:
            hidden_states = mod.attn_tp_all_reduce(
                hidden_states, forward_batch, may_quantize=update.quantized_sum
            )
        elif sum_group is not None and group is sum_group.TP:
            hidden_states = mod.tensor_model_parallel_all_reduce(hidden_states)
        elif group is not None:
            hidden_states = mod._sum_group(group).all_reduce(hidden_states)

        if pending_cap is not None:
            _maybe_capture_last_token(hidden_states, pending_cap, forward_batch)
        if pending_site is not None:
            sc = get_or_create_sidecar(hidden_states.device)
            full_tp_size, tp_rank, tp_grp = _resolve_tp_info()
            if is_attn_tp:
                atp_size, atp_rank, atp_grp = _resolve_attn_tp_info()
                if atp_size != full_tp_size:
                    raise RuntimeError(
                        "Beryl does not support SGLang --enable-dp-attention: "
                        "DP-local attention rows and gathered global FFN rows do not share row indexing."
                    )
                tp_size, tp_rank, tp_grp = atp_size, atp_rank, atp_grp
            else:
                tp_size = full_tp_size
            hidden_states = sc.apply_site(
                hidden_states,
                pending_site,
                tp_size=tp_size,
                tp_rank=tp_rank,
                tp_group=tp_grp,
                tp_sync_mode=env_tp_sync_mode(),
            )
        if getattr(mod, "_is_npu", False) and cache is not None:
            _ = mod.prepare_weight_cache(hidden_states, cache)
        return read.update_and_read(
            update,
            hidden_states,
            residual,
            norm,
            quant_format=quant_format,
            post_residual_addition=post_residual_addition,
        )

    mod._reduce_update_read = _wrapped_reduce_update_read
    _STATE["patched_mods"].add("layer_boundary_prepare")


def _patch_layer_boundary_residual_batch(mod: Any) -> None:
    """Handle deferred AllReduce exit on final layer FFN in TP > 1 layer boundaries."""
    if "layer_boundary_residual_batch" in _STATE["patched_mods"] or not _verify_contract(
        mod, "layer_boundary_residual_batch"
    ):
        return
    orig_final_norm = mod.final_norm

    def _wrapped_final_norm(
        hidden_states,
        forward_batch,
        layernorm,
        capture=None,
        *,
        finalize_norm=None,
        skip_empty=False,
        **read_kwargs,
    ):
        pending_site = getattr(forward_batch, "_beryl_pending_site", None)
        pending_cap = getattr(forward_batch, "_beryl_pending_capture_site", None)
        if pending_site is None and pending_cap is None:
            return orig_final_norm(
                hidden_states,
                forward_batch,
                layernorm,
                capture=capture,
                finalize_norm=finalize_norm,
                skip_empty=skip_empty,
                **read_kwargs,
            )
        forward_batch._beryl_pending_site = None
        forward_batch._beryl_pending_capture_site = None
        hidden_states, residual = mod.stream_of(forward_batch).export(
            hidden_states, takes_handoff=False
        )
        forward_batch.residual_stream = None
        if skip_empty and hidden_states.shape[0] == 0:
            if capture is not None:
                capture(hidden_states)
            return hidden_states
        if pending_cap is not None:
            _maybe_capture_last_token(hidden_states, pending_cap, forward_batch)
        if pending_site is not None:
            sc = get_or_create_sidecar(hidden_states.device)
            tp_size, tp_rank, tp_grp = _resolve_tp_info()
            hidden_states = sc.apply_site(
                hidden_states,
                pending_site,
                tp_size=tp_size,
                tp_rank=tp_rank,
                tp_group=tp_grp,
                tp_sync_mode=env_tp_sync_mode(),
            )
        return mod.access.final_norm_pair(
            hidden_states, residual, layernorm, capture, **read_kwargs
        )

    mod.final_norm = _wrapped_final_norm
    _STATE["patched_mods"].add("layer_boundary_residual_batch")


def _validate_model_shape_fail_closed(config: Any, label: str) -> None:
    if not env_per_request():
        return
    validate_startup_env()
    n_layers = getattr(config, "num_hidden_layers", None)
    n_embd = getattr(config, "hidden_size", None)
    bga_p = _resolve_sglang_bga_path(model_name=_infer_sglang_model_name(config))
    if n_layers is not None and n_embd is not None and bga_p:
        dims = probe_artifact_geometry(bga_p)
        if dims is not None:
            tbl_l, tbl_n = dims
            if tbl_l != int(n_layers) or tbl_n != int(n_embd):
                raise RuntimeError(
                    f"Beryl {label} shape mismatch: table ({tbl_l}, {tbl_n}) vs model ({n_layers}, {n_embd})"
                )


def _patch_qwen4_exp(mod: Any) -> None:
    if "qwen4_exp" in _STATE["patched_mods"] or not _verify_contract(mod, "qwen4_exp"):
        return
    mixin = mod.Qwen4ExpLayerExtensionMixin
    orig_init = mixin._init_qwen4_exp_layer_extensions
    orig_attn_combine = mixin._attn_combine
    orig_ffn_combine = mixin._ffn_combine

    def _wrapped_init(self, config, layer_id, quant_config=None, prefix="", linear_attention=False):
        orig_init(self, config, layer_id, quant_config=quant_config, prefix=prefix, linear_attention=linear_attention)
        self._beryl_layer_id = int(layer_id)
        self._beryl_enabled = "mtp" not in (prefix or "").lower()
        if self._beryl_enabled:
            _validate_model_shape_fail_closed(config, "qwen4_exp")
            self._beryl_bespoke_hooked = True
            _STATE["bespoke_layer_hooks"] += 1

    def _apply_for_site(tensor: torch.Tensor, site: int) -> torch.Tensor:
        sc = get_or_create_sidecar(tensor.device)
        if not sc.site_active(site):
            return tensor
        tp_size, tp_rank, tp_grp = _resolve_tp_info()
        return sc.apply_site(
            tensor,
            site,
            tp_size=tp_size,
            tp_rank=tp_rank,
            tp_group=tp_grp,
            tp_sync_mode=env_tp_sync_mode(),
        )

    def _wrapped_attn_combine(self, hidden_states, residuals):
        if getattr(self, "_beryl_enabled", False):
            lid = getattr(self, "_beryl_layer_id", -1)
            if lid >= 0:
                hidden_states = _apply_for_site(hidden_states, 2 * lid)
        return orig_attn_combine(self, hidden_states, residuals)

    def _wrapped_ffn_combine(self, hidden_states, residuals):
        if getattr(self, "_beryl_enabled", False):
            lid = getattr(self, "_beryl_layer_id", -1)
            if lid >= 0:
                hidden_states = _apply_for_site(hidden_states, 2 * lid + 1)
        return orig_ffn_combine(self, hidden_states, residuals)

    mixin._init_qwen4_exp_layer_extensions = _wrapped_init
    mixin._attn_combine = _wrapped_attn_combine
    mixin._ffn_combine = _wrapped_ffn_combine
    _STATE["patched_mods"].add("qwen4_exp")


def _patch_qwen3_5(mod: Any) -> None:
    if "qwen3_5" in _STATE["patched_mods"] or not _verify_contract(mod, "qwen3_5"):
        return
    cls_lin = getattr(mod, "Qwen3_5LinearDecoderLayer", None)
    cls_attn = getattr(mod, "Qwen3_5AttentionDecoderLayer", None)

    def _wrap_decoder_cls(cls: Any) -> None:
        if cls is None:
            return
        orig_init = cls.__init__

        def _wrapped_init(self, config, layer_id, *args, **kwargs):
            orig_init(self, config, layer_id, *args, **kwargs)
            prefix = kwargs.get("prefix", "") or ""
            is_nextn = bool(kwargs.get("is_nextn", False))
            self._beryl_layer_id = int(layer_id)
            self._beryl_enabled = (not is_nextn) and ("mtp" not in prefix.lower())
            if self._beryl_enabled:
                _validate_model_shape_fail_closed(config, "qwen3_5")
                attn_hooked = False
                ffn_hooked = False
                attn_b = getattr(self, "attn_boundary", None)
                if attn_b is not None and hasattr(attn_b, "finish"):
                    orig_attn_finish = attn_b.finish
                    site0 = 2 * self._beryl_layer_id

                    def _beryl_attn_finish(hidden_states, forward_batch, _orig=orig_attn_finish, _site=site0):
                        tp_size, _, _ = _resolve_tp_info()
                        if tp_size <= 1:
                            _maybe_capture_last_token(hidden_states, _site, forward_batch)
                            sc = get_or_create_sidecar(hidden_states.device)
                            if sc.site_active(_site):
                                hidden_states = sc.apply_site(hidden_states, _site)
                        else:
                            if env_capture_dir():
                                forward_batch._beryl_pending_capture_site = _site
                            sc = get_or_create_sidecar(hidden_states.device)
                            if sc.site_active(_site):
                                forward_batch._beryl_pending_site = _site
                        return _orig(hidden_states, forward_batch)

                    attn_b.finish = _beryl_attn_finish
                    attn_hooked = True

                ffn_b = getattr(self, "ffn_boundary", None)
                if ffn_b is not None and hasattr(ffn_b, "exit"):
                    orig_ffn_exit = ffn_b.exit
                    site1 = 2 * self._beryl_layer_id + 1

                    class _FfnExitProxy:
                        __slots__ = ("_inner", "_fb", "_site")

                        def __init__(self, inner: Any, fb: Any, site: int) -> None:
                            self._inner = inner
                            self._fb = fb
                            self._site = site

                        def __getattr__(self, name: str) -> Any:
                            return getattr(self._inner, name)

                        def finish(self, hidden_states: torch.Tensor) -> torch.Tensor:
                            tp_size, _, _ = _resolve_tp_info()
                            if tp_size <= 1:
                                _maybe_capture_last_token(hidden_states, self._site, self._fb)
                                sc = get_or_create_sidecar(hidden_states.device)
                                if sc.site_active(self._site):
                                    hidden_states = sc.apply_site(hidden_states, self._site)
                            else:
                                if env_capture_dir():
                                    self._fb._beryl_pending_capture_site = self._site
                                sc = get_or_create_sidecar(hidden_states.device)
                                if sc.site_active(self._site):
                                    self._fb._beryl_pending_site = self._site
                            return self._inner.finish(hidden_states)

                    @contextlib.contextmanager
                    def _beryl_ffn_exit(forward_batch, _orig=orig_ffn_exit, _site=site1, _proxy=_FfnExitProxy):
                        with _orig(forward_batch) as exit_obj:
                            yield _proxy(exit_obj, forward_batch, _site)

                    ffn_b.exit = _beryl_ffn_exit
                    ffn_hooked = True

                if attn_hooked != ffn_hooked:
                    raise RuntimeError(
                        f"Beryl detected partial Qwen3_5 boundary drift on {type(self).__name__} "
                        f"(attn_hooked={attn_hooked}, ffn_hooked={ffn_hooked})"
                    )
                if attn_hooked and ffn_hooked:
                    self._beryl_bespoke_hooked = True
                    _STATE["bespoke_layer_hooks"] += 1

        cls.__init__ = _wrapped_init

    _wrap_decoder_cls(cls_lin)
    _wrap_decoder_cls(cls_attn)
    _STATE["patched_mods"].add("qwen3_5")


def truncate_sglang_spec_verify_output(
    verify_out: Any,
    req_in_think: list[bool] | tuple[bool, ...] | None,
    think_end_id: int | None,
    think_close_seq: tuple[int, ...] | list[int] | None = None,
    *,
    stage_or_bop_active: bool = True,
    req_ids: list[str] | tuple[str, ...] | None = None,
    kmp_state: dict[str, int] | None = None,
    fail_closed: bool = False,
) -> Any:
    """Truncate SGLang speculative verify accepted tokens past `</think>` when `in_think` is active.

    Handles:
    - SGLang v0.5.x `EAGLEWorker.verify` 4-tuple `(logits_output, verify_output, model_worker_batch, can_run_cuda_graph)`
      where `verify_output` is `EagleVerifyOutput(verified_id, accept_length, accepted_indices, ...)`.
    - Direct `EagleVerifyOutput` objects.
    - Legacy 3-tuple `(predict, accept_index, accept_length)`.
    - Objects with `accepted_ids` / `sampled_token_ids`, 2D tensors (`-1` pad), and `list[list[int]]`.
    Persists cross-step KMP prefix state per `req_id` when `kmp_state` is supplied.
    """
    if not stage_or_bop_active or not req_in_think:
        return verify_out
    if think_end_id is None and not think_close_seq:
        return verify_out

    def _req_key(b: int) -> str:
        return str(req_ids[b]) if (req_ids is not None and b < len(req_ids)) else f"__row_{b}"

    def _get_prev_m(b: int) -> int:
        if kmp_state is None:
            return 0
        return int(kmp_state.get(_req_key(b), 0))

    def _set_m(b: int, new_m: int) -> None:
        if kmp_state is not None:
            kmp_state[_req_key(b)] = int(new_m)

    def _truncate_tensor_2d(toks_2d: torch.Tensor) -> torch.Tensor:
        if toks_2d.ndim != 2:
            return toks_2d
        rows = min(int(toks_2d.shape[0]), len(req_in_think))
        cpu_rows = toks_2d[:rows].detach().cpu().tolist()
        for b in range(rows):
            if not req_in_think[b]:
                _set_m(b, 0)
                continue
            valid_cols = [(col, int(t)) for col, t in enumerate(cpu_rows[b]) if int(t) >= 0]
            if not valid_cols:
                continue
            valid = [t for _, t in valid_cols]
            trunc, new_m, _ = truncate_spec_tokens_at_think_close(
                valid,
                True,
                think_end_id,
                think_close_seq,
                prev_matched=_get_prev_m(b),
            )
            _set_m(b, new_m)
            if len(trunc) < len(valid):
                for col, _ in valid_cols[len(trunc) :]:
                    toks_2d[b, col] = -1
        return toks_2d

    def _truncate_triplet(
        predict: torch.Tensor,
        accept_index: torch.Tensor,
        accept_length: torch.Tensor,
    ) -> bool:
        if accept_index.ndim != 2 or predict.ndim < 1 or accept_length.ndim != 1:
            return False
        rows = min(int(accept_index.shape[0]), int(accept_length.shape[0]), len(req_in_think))
        idx_cpu = accept_index[:rows].detach().cpu().tolist()
        pred_cpu = predict.detach().cpu().tolist()
        pred_len = len(pred_cpu)
        for b in range(rows):
            if not req_in_think[b]:
                _set_m(b, 0)
                continue
            valid_slots = [
                (col, int(slot))
                for col, slot in enumerate(idx_cpu[b])
                if 0 <= int(slot) < pred_len
            ]
            if not valid_slots:
                continue
            toks = [int(pred_cpu[slot]) for _, slot in valid_slots]
            trunc, new_m, _ = truncate_spec_tokens_at_think_close(
                toks,
                True,
                think_end_id,
                think_close_seq,
                prev_matched=_get_prev_m(b),
            )
            _set_m(b, new_m)
            if len(trunc) < len(toks):
                removed = len(toks) - len(trunc)
                for col, _ in valid_slots[len(trunc) :]:
                    accept_index[b, col] = -1
                cur_len = int(accept_length[b].item())
                accept_length[b] = max(0, cur_len - removed)
        return True

    def _truncate_eagle_verify_output(vo: Any, logits_output: Any = None) -> bool:
        verified_id = getattr(vo, "verified_id", None)
        accept_length = getattr(vo, "accept_length", None)
        accepted_indices = getattr(vo, "accepted_indices", None)
        accept_len_cpu = getattr(vo, "accept_length_per_req_cpu", None)

        if not isinstance(verified_id, torch.Tensor):
            return False

        # Case 1: 2D `verified_id` [B, K].
        if verified_id.ndim == 2:
            rows = min(int(verified_id.shape[0]), len(req_in_think))
            cpu_rows = verified_id[:rows].detach().cpu().tolist()
            for b in range(rows):
                if not req_in_think[b]:
                    _set_m(b, 0)
                    continue
                valid_cols = [(col, int(t)) for col, t in enumerate(cpu_rows[b]) if int(t) >= 0]
                if not valid_cols:
                    continue
                toks = [t for _, t in valid_cols]
                trunc, new_m, _ = truncate_spec_tokens_at_think_close(
                    toks, True, think_end_id, think_close_seq, prev_matched=_get_prev_m(b)
                )
                _set_m(b, new_m)
                if len(trunc) < len(toks):
                    removed = len(toks) - len(trunc)
                    for col, _ in valid_cols[len(trunc) :]:
                        verified_id[b, col] = -1
                        if isinstance(accepted_indices, torch.Tensor) and accepted_indices.ndim == 2 and col < int(accepted_indices.shape[1]):
                            accepted_indices[b, col] = -1
                    if isinstance(accept_length, torch.Tensor) and b < int(accept_length.shape[0]):
                        accept_length[b] = max(0, int(accept_length[b].item()) - removed)
                    if isinstance(accept_len_cpu, list) and b < len(accept_len_cpu):
                        accept_len_cpu[b] = max(0, int(accept_len_cpu[b]) - removed)
            return True

        # Case 2: 1D packed `verified_id` with per-request `accept_length` (SGLang v0.5.x EagleVerifyOutput).
        if verified_id.ndim == 1 and isinstance(accept_length, torch.Tensor) and accept_length.ndim == 1:
            n_reqs = int(accept_length.shape[0])
            lens_raw = [int(v) for v in accept_length.detach().cpu().tolist()]
            total_vid = int(verified_id.shape[0])
            if sum(lens_raw) == total_vid:
                packed_lens = lens_raw
                len_includes_bonus = True
            elif sum(ln + 1 for ln in lens_raw) == total_vid:
                packed_lens = [ln + 1 for ln in lens_raw]
                len_includes_bonus = False
            elif isinstance(accepted_indices, torch.Tensor) and accepted_indices.ndim == 2:
                return _truncate_triplet(verified_id, accepted_indices, accept_length)
            else:
                return False

            vid_cpu = verified_id.detach().cpu().tolist()
            kept_vid_chunks: list[torch.Tensor] = []
            kept_idx_chunks: list[torch.Tensor] = []
            kept_logit_chunks: list[torch.Tensor] = []
            has_packed_indices = (
                isinstance(accepted_indices, torch.Tensor)
                and accepted_indices.ndim == 1
                and int(accepted_indices.shape[0]) == total_vid
            )
            nt_logits = extract_next_token_logits(logits_output) if logits_output is not None else None
            has_packed_logits = isinstance(nt_logits, torch.Tensor) and int(nt_logits.shape[0]) == total_vid

            changed_any = False
            offset = 0
            for b in range(n_reqs):
                seg_len = packed_lens[b]
                seg_toks = [int(t) for t in vid_cpu[offset : offset + seg_len]]
                in_th = bool(b < len(req_in_think) and req_in_think[b])
                if not in_th:
                    _set_m(b, 0)
                    keep_n = seg_len
                else:
                    trunc, new_m, _ = truncate_spec_tokens_at_think_close(
                        seg_toks, True, think_end_id, think_close_seq, prev_matched=_get_prev_m(b)
                    )
                    _set_m(b, new_m)
                    keep_n = len(trunc)
                if keep_n < seg_len:
                    changed_any = True
                    new_al = keep_n if len_includes_bonus else max(0, keep_n - 1)
                    accept_length[b] = new_al
                    if isinstance(accept_len_cpu, list) and b < len(accept_len_cpu):
                        accept_len_cpu[b] = new_al
                    if (
                        isinstance(accepted_indices, torch.Tensor)
                        and accepted_indices.ndim == 2
                        and b < int(accepted_indices.shape[0])
                    ):
                        accepted_indices[b, keep_n:] = -1
                kept_vid_chunks.append(verified_id[offset : offset + keep_n])
                if has_packed_indices:
                    assert isinstance(accepted_indices, torch.Tensor)
                    kept_idx_chunks.append(accepted_indices[offset : offset + keep_n])
                if has_packed_logits:
                    assert isinstance(nt_logits, torch.Tensor)
                    kept_logit_chunks.append(nt_logits[offset : offset + keep_n])
                offset += seg_len

            if changed_any:
                vo.verified_id = (
                    torch.cat(kept_vid_chunks, dim=0)
                    if kept_vid_chunks
                    else verified_id[:0]
                )
                if has_packed_indices:
                    vo.accepted_indices = (
                        torch.cat(kept_idx_chunks, dim=0)
                        if kept_idx_chunks
                        else accepted_indices[:0]
                    )
                if has_packed_logits and logits_output is not None and hasattr(logits_output, "next_token_logits"):
                    logits_output.next_token_logits = (
                        torch.cat(kept_logit_chunks, dim=0)
                        if kept_logit_chunks
                        else nt_logits[:0]
                    )
            return True

        return False

    # 1. SGLang v0.5.x `EAGLEWorker.verify` 4-tuple: `(logits_output, verify_output, batch, can_run_cuda_graph)`.
    if isinstance(verify_out, tuple) and len(verify_out) == 4:
        logits_out, vo, _mwb, _can_cg = verify_out
        if _truncate_eagle_verify_output(vo, logits_output=logits_out):
            return verify_out

    # 2. Legacy 3-tuple `(predict, accept_index, accept_length, ...)`.
    if (
        isinstance(verify_out, tuple)
        and len(verify_out) >= 3
        and isinstance(verify_out[0], torch.Tensor)
        and isinstance(verify_out[1], torch.Tensor)
        and isinstance(verify_out[2], torch.Tensor)
    ):
        if _truncate_triplet(verify_out[0], verify_out[1], verify_out[2]):
            return verify_out

    # 3. Direct `EagleVerifyOutput` object.
    if _truncate_eagle_verify_output(verify_out):
        return verify_out

    # 4. Raw 2D tensor or nested list[list[int]].
    if isinstance(verify_out, torch.Tensor) and verify_out.ndim == 2:
        return _truncate_tensor_2d(verify_out)

    if isinstance(verify_out, list) and (not verify_out or isinstance(verify_out[0], list)):
        out_rows: list[list[int]] = []
        for b, row in enumerate(verify_out):
            in_th = bool(b < len(req_in_think) and req_in_think[b])
            trunc, new_m, _ = truncate_spec_tokens_at_think_close(
                row, in_th, think_end_id, think_close_seq, prev_matched=_get_prev_m(b)
            )
            _set_m(b, new_m)
            out_rows.append(trunc)
        return out_rows

    # 5. Object with legacy triplet or `accepted_ids` / `sampled_token_ids` attributes.
    pred_attr = getattr(verify_out, "predict", None)
    aidx_attr = getattr(verify_out, "accept_index", None)
    alen_attr = getattr(verify_out, "accept_length", None)
    if (
        isinstance(pred_attr, torch.Tensor)
        and isinstance(aidx_attr, torch.Tensor)
        and isinstance(alen_attr, torch.Tensor)
    ):
        if _truncate_triplet(pred_attr, aidx_attr, alen_attr):
            return verify_out

    handled_attr = False
    for attr in ("accepted_ids", "sampled_token_ids"):
        val = getattr(verify_out, attr, None)
        if isinstance(val, torch.Tensor) and val.ndim == 2:
            _truncate_tensor_2d(val)
            handled_attr = True
        elif isinstance(val, list) and (not val or isinstance(val[0], list)):
            out_attr_rows: list[list[int]] = []
            for b, row in enumerate(val):
                in_th = bool(b < len(req_in_think) and req_in_think[b])
                trunc, new_m, _ = truncate_spec_tokens_at_think_close(
                    row, in_th, think_end_id, think_close_seq, prev_matched=_get_prev_m(b)
                )
                _set_m(b, new_m)
                out_attr_rows.append(trunc)
            setattr(verify_out, attr, out_attr_rows)
            handled_attr = True
    if handled_attr:
        return verify_out

    # 6. Unrecognized speculative verify output shape while in_think is active: record diagnostic & fail-closed in strict mode.
    if any(req_in_think):
        ver = detect_sglang_version() or "unknown"
        detail = {
            "key": "speculative_verify_output",
            "module": "sglang.srt.speculative",
            "tier": "optional",
            "sglang_version": ver,
            "tested_range": TESTED_SGLANG_RANGE,
            "reason": f"Unrecognized speculative verify return type {type(verify_out).__name__}",
        }
        _STATE["drift_warnings"].append(detail)
        msg = (
            f"[beryl-sglang] Cannot safely truncate speculative verify output of type "
            f"{type(verify_out).__name__} at </think> boundary (sglang={ver})."
        )
        if fail_closed or env_per_request():
            raise RuntimeError(msg)
        print(f"{msg} Recorded diagnostic warning.", flush=True)
    return verify_out


def _patch_speculative_worker(mod: Any, contract_key: str) -> None:
    if contract_key in _STATE["patched_mods"] or not _verify_contract(mod, contract_key):
        return
    contract = _PATCH_CONTRACTS[contract_key]
    wrapped_any = False
    for dotted in contract.any_of_attrs:
        cls_name, _, method_name = dotted.partition(".")
        cls = getattr(mod, cls_name, None)
        orig_verify = getattr(cls, method_name, None) if cls is not None else None
        if cls is None or not callable(orig_verify):
            continue

        def _make_wrapped_verify(_orig=orig_verify):
            def _wrapped_verify(self, *args, **kwargs):
                res = _orig(self, *args, **kwargs)
                fb = _STATE.get("active_fb")
                if fb is None:
                    return res
                req_in_think = getattr(fb, "_beryl_req_in_think", None)
                t_end = getattr(fb, "_beryl_think_end_id", None)
                t_seq = getattr(fb, "_beryl_think_close_seq", None)
                if not req_in_think or (t_end is None and not t_seq):
                    return res
                stage_or_bop = any(
                    sc is not None and (sc.is_stage_sensitive or sc.has_bop)
                    for sc in _STATE["sidecars"].values()
                )
                return truncate_sglang_spec_verify_output(
                    res,
                    req_in_think,
                    t_end,
                    t_seq,
                    stage_or_bop_active=stage_or_bop,
                    req_ids=getattr(fb, "_beryl_req_ids", None),
                    kmp_state=_STATE["kmp_matched_by_req"],
                    fail_closed=env_per_request(),
                )

            return _wrapped_verify

        setattr(cls, method_name, _make_wrapped_verify())
        wrapped_any = True

    if wrapped_any:
        _STATE["patched_mods"].add(contract_key)


def _patch_speculative_eagle_worker(mod: Any) -> None:
    _patch_speculative_worker(mod, "speculative_eagle_worker")


def _patch_speculative_standalone_worker(mod: Any) -> None:
    _patch_speculative_worker(mod, "speculative_standalone_worker")


_TARGET_PATCHERS: dict[str, Callable[[Any], None]] = {
    "sglang.srt.entrypoints.http_server": _patch_http_server,
    "sglang.srt.managers.tokenizer_manager": _patch_tokenizer_manager,
    "sglang.srt.managers.scheduler": _patch_scheduler,
    "sglang.srt.model_executor.forward_batch_info": _patch_forward_batch_info,
    "sglang.srt.model_executor.model_runner": _patch_model_runner,
    "sglang.srt.layers.layer_boundary.prepare": _patch_layer_boundary_prepare,
    "sglang.srt.layers.layer_boundary.residual.batch": _patch_layer_boundary_residual_batch,
    "sglang.srt.models.qwen4_exp": _patch_qwen4_exp,
    "sglang.srt.models.qwen3_5": _patch_qwen3_5,
    "sglang.srt.speculative.eagle_worker": _patch_speculative_eagle_worker,
    "sglang.srt.speculative.standalone_worker": _patch_speculative_standalone_worker,
}


class _BerylSglangFinder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        patcher = _TARGET_PATCHERS.get(fullname)
        if patcher is None:
            return None
        try:
            sys.meta_path.remove(self)
        except ValueError:
            return None
        try:
            spec = importlib.util.find_spec(fullname)
        finally:
            if self not in sys.meta_path:
                sys.meta_path.insert(0, self)
        if spec is not None and spec.loader is not None:
            orig_exec = spec.loader.exec_module

            def _exec_and_patch(module):
                orig_exec(module)
                patcher(module)

            spec.loader.exec_module = _exec_and_patch
        return spec


class _FailClosedSglangBlocker(importlib.abc.MetaPathFinder):
    """Fail-closed import blocker installed when `.pth` startup validation fails.

    CPython's `site.py` catches and prints exceptions raised directly inside `.pth` lines,
    which would otherwise allow SGLang to start unprotected. Raising inside `find_spec`
    deterministically aborts `import sglang` with the original validation `RuntimeError`.
    """

    def __init__(self, exc: BaseException) -> None:
        self._exc = exc
        self._msg = str(exc)

    def find_spec(self, fullname: str, path: Any = None, target: Any = None) -> Any:
        if fullname == "sglang" or fullname.startswith("sglang."):
            raise RuntimeError(
                f"[beryl-sglang] Fail-closed startup block: {self._msg}"
            ) from self._exc
        return None


def _clear_fail_closed_blockers() -> None:
    sys.meta_path[:] = [f for f in sys.meta_path if not isinstance(f, _FailClosedSglangBlocker)]


def install_sglang_hooks(*, force: bool = False) -> bool:
    """Register lazy Beryl hooks for SGLang. Returns False silently when unconfigured."""
    if _STATE["installed"] and not force:
        return True
    path_str = validate_startup_env()
    if not path_str:
        return False

    _clear_fail_closed_blockers()
    _STATE["startup_error"] = None

    for mod_name, patcher in _TARGET_PATCHERS.items():
        if mod_name in sys.modules:
            patcher(sys.modules[mod_name])

    if not any(isinstance(f, _BerylSglangFinder) for f in sys.meta_path):
        sys.meta_path.insert(0, _BerylSglangFinder())

    _STATE["installed"] = True
    return True


def install_sglang_hooks_from_pth(*, force: bool = False) -> bool:
    """Entrypoint invoked by `beryl_triton_autoload.pth` / `sitecustomize.py`.

    Converts startup validation failures into a fail-closed `MetaPathFinder` so CPython's
    `.pth` error handler cannot silently swallow them and let SGLang boot unprotected.
    """
    if not force and any(isinstance(f, _FailClosedSglangBlocker) for f in sys.meta_path):
        return False
    try:
        return install_sglang_hooks(force=force)
    except Exception as exc:
        _STATE["startup_error"] = str(exc)
        _clear_fail_closed_blockers()
        sys.meta_path.insert(0, _FailClosedSglangBlocker(exc))
        print(
            f"[beryl-sglang][fail-closed] Startup validation failed ({exc}); "
            "installed import blocker to prevent unprotected SGLang startup.",
            flush=True,
        )
        if "sglang" in sys.modules:
            raise
        return False


__all__ = [
    "CACHE_SALT_GATE0",
    "CACHE_SALT_GATE1",
    "CACHE_SALT_PREFIX",
    "DEFAULT_BODY_FIELD",
    "DEFAULT_HEADER_NAME",
    "PROVENANCE_CHAT_TEMPLATE",
    "PROVENANCE_UNKNOWN",
    "TESTED_SGLANG_RANGE",
    "BerylAsgiMiddleware",
    "PatchContract",
    "TokenGate",
    "attach_generic_sglang_model",
    "build_lowrank_rows_for_batch",
    "build_token_gates_for_batch",
    "compose_cache_salt",
    "current_has_lowrank",
    "current_is_stage_sensitive",
    "detect_sglang_version",
    "env_bga_map",
    "env_bga_path",
    "env_body_field",
    "env_capture_dir",
    "env_default_gate",
    "env_has_bga_config",
    "env_header_name",
    "env_per_request",
    "env_telemetry_sock",
    "env_tp_sync_mode",
    "env_trace_batch",
    "extract_next_token_logits",
    "find_think_close_cut",
    "freeze_request_cache_salt",
    "get_or_create_sidecar",
    "get_sglang_hook_diagnostics",
    "infer_in_think_reverse",
    "install_sglang_hooks",
    "install_sglang_hooks_from_pth",
    "make_cache_salt",
    "parse_and_strip_request",
    "parse_bga_map",
    "parse_cache_salt_gate",
    "parse_cache_salt_tail_tokens",
    "parse_single_gate_header",
    "resolve_bga_path_for_model",
    "resolve_prefill_tail_tokens",
    "truncate_sglang_spec_verify_output",
    "truncate_spec_tokens_at_think_close",
    "validate_startup_env",
]
