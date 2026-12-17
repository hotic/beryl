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
from beryl.format import StageMask, TokenGate
from beryl_triton.bop_sidecar import resolve_think_token_ids
from beryl_triton.sglang_protocol import (
    CACHE_SALT_GATE0,
    CACHE_SALT_GATE1,
    CACHE_SALT_PREFIX,
    DEFAULT_BODY_FIELD,
    DEFAULT_HEADER_NAME,
    PROVENANCE_CHAT_TEMPLATE,
    PROVENANCE_UNKNOWN,
    BerylAsgiMiddleware,
    GateProtocolError,
    _CURRENT_REQ_GATE,
    _CURRENT_REQ_PROVENANCE,
    build_token_gates_for_batch,
    compose_cache_salt,
    current_residual_digest,
    env_bga_path,
    env_body_field,
    env_capture_dir,
    env_default_gate,
    env_header_name,
    env_per_request,
    env_telemetry_sock,
    env_tp_sync_mode,
    env_trace_batch,
    extract_next_token_logits,
    freeze_request_cache_salt,
    make_cache_salt,
    parse_and_strip_request,
    parse_cache_salt_gate,
    parse_cache_salt_tail_tokens,
    parse_single_gate_header,
    resolve_prefill_tail_tokens,
    set_cached_residual_digest,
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
}

_STATE: dict[str, Any] = {
    "installed": False,
    "sidecars": {},        # device_str -> BGARuntimeSidecar
    "engine_tokenizer": None,
    "patched_mods": set(),
    "drift_warnings": [],  # list[dict[str, Any]]
    "active_fb": None,
    "active_schedule_batch": None,
    "telemetry_started": False,
    "capture_buf": {},     # site_id -> numpy float32 [N]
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


def _finish_bop_request(rid: str) -> None:
    for sc in list(_STATE["sidecars"].values()):
        if sc is not None and sc.bop is not None:
            sc.bop.finish_request(rid)


def get_or_create_sidecar(
    device: torch.device | str,
    *,
    expected_layers: int | None = None,
    expected_embd: int | None = None,
) -> BGARuntimeSidecar:
    path_str = env_bga_path()
    if not path_str:
        raise RuntimeError("BERYL_BGA_PATH is unset")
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
        )
        # If any BGA3 axis uses an explicit stage mask (e.g., DECODE_ONLY), enable token_gate
        # plumbing automatically even in global mode so prefill vs. decode stage bits apply.
        if (
            sc.table is not None
            and any(m != StageMask.ALL for m in sc.table.axis_stage_masks)
            and not sc.per_request_gate
        ):
            sc.set_per_request(True)
        set_cached_residual_digest(path_str, sc.residual_digest)
        _STATE["sidecars"][key] = sc
        _start_telemetry_server_once()
        n_act = sum(1 for x in sc.active_sites if x)
        ver_str = f"v{sc.table.version}" if sc.table is not None else "probe_only"
        n_axes = sc.table.n_axes if sc.table is not None else 0
        print(
            f"[beryl-sglang] loaded {path_str} "
            f"({ver_str}, mode={'per_request' if per_req else 'global'}, "
            f"default_gate={def_gate}, active_sites={n_act}/{len(sc.active_sites)}, "
            f"axes={n_axes}, bop={int(sc.has_bop)}, digest={sc.residual_digest or 'none'}, "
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

        tp_size = int(get_tensor_model_parallel_world_size())
        tp_rank = int(get_tensor_model_parallel_rank())
        tp_grp = get_tensor_model_parallel_group().device_group if tp_size > 1 else None
        return tp_size, tp_rank, tp_grp
    except Exception:
        return 1, 0, None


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
        digest = current_residual_digest()
        if (env_per_request() or (env_bga_path() and digest)) and hasattr(obj, "cache_salt"):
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
                            tokenizer=getattr(self, "tokenizer", None),
                            prompt_token_ids=seq,
                            provenance=prov,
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
                        tokenizer=getattr(self, "tokenizer", None),
                        prompt_token_ids=seq,
                        provenance=prov,
                    )
        return orig_gen(self, obj, request=request)

    cls.generate_request = _wrapped_generate_request

    if has_create_tok:
        def _wrapped_create_tokenized_object(self, obj, input_text, input_ids, *args, **kwargs):
            tok_obj = orig_create_tok(self, obj, input_text, input_ids, *args, **kwargs)
            digest = current_residual_digest()
            if (env_per_request() or (env_bga_path() and digest)) and hasattr(tok_obj, "cache_salt"):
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
                )
                tok_obj.cache_salt = salt
                try:
                    tok_obj._beryl_tail_k = tail_k
                except Exception:
                    pass
            return tok_obj

        cls._create_tokenized_object = _wrapped_create_tokenized_object

    _STATE["patched_mods"].add("tokenizer_manager")


def _infer_req_in_think(req: Any, t_start: int | None, t_end: int) -> bool:
    """Infer whether `req` is currently inside `<think>` using trailing prompt tokens + outputs."""
    prompt_ids = getattr(req, "origin_input_ids", None) or ()
    prompt_tail = list(prompt_ids[-16:]) if len(prompt_ids) > 16 else list(prompt_ids)
    out_ids = list(getattr(req, "output_ids", None) or ())
    seq = prompt_tail + out_ids
    if t_start is not None:
        ls, le = -1, -1
        for pos, tok in enumerate(seq):
            if tok == t_start:
                ls = pos
            elif tok == t_end:
                le = pos
        return ls > le
    return t_end not in out_ids


def _stamp_forward_batch(fb: Any, batch: Any, model_runner: Any) -> None:
    """Attach per-request gate masks and BOP1 `<think>` metadata onto `fb`."""
    in_ids = getattr(fb, "input_ids", None)
    total_tok = int(in_ids.shape[0]) if isinstance(in_ids, torch.Tensor) else None
    def_g = 0 if env_per_request() else env_default_gate()
    tokenizer = getattr(model_runner, "tokenizer", None) or _STATE.get("engine_tokenizer")
    req_gates, tok_gates = build_token_gates_for_batch(
        batch,
        total_tokens=total_tok,
        default_gate=def_g,
        tokenizer=tokenizer,
        forward_mode=getattr(fb, "forward_mode", None),
        spec_info=getattr(fb, "spec_info", None),
    )
    fb._beryl_req_gates = req_gates
    fb._beryl_token_gates = tok_gates
    reqs = getattr(batch, "reqs", None) or []
    fb._beryl_req_ids = [str(getattr(r, "rid", idx)) for idx, r in enumerate(reqs)]
    t_start, t_end = resolve_think_token_ids(tokenizer)
    fb._beryl_think_end_id = t_end
    if t_end is not None:
        fb._beryl_req_in_think = [_infer_req_in_think(r, t_start, t_end) for r in reqs]


def _patch_scheduler(mod: Any) -> None:
    if "scheduler" in _STATE["patched_mods"] or not _verify_contract(mod, "scheduler"):
        return
    cls = mod.Scheduler
    orig_run_batch = cls.run_batch
    orig_process_result = getattr(cls, "process_batch_result", None)
    orig_release_aborted = getattr(cls, "_release_aborted_request", None)

    def _wrapped_run_batch(self, batch, *args, **kwargs):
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
                if (callable(fin_fn) and fin_fn()) or getattr(req, "is_retracted", False):
                    _finish_bop_request(str(rid))
            return ret

        cls.process_batch_result = _wrapped_process_batch_result

    if callable(orig_release_aborted):
        def _wrapped_release_aborted_request(self, req, *args, **kwargs):
            ret = orig_release_aborted(self, req, *args, **kwargs)
            rid = getattr(req, "rid", None)
            if rid is not None:
                _finish_bop_request(str(rid))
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
        if env_bga_path() and not getattr(model_runner, "is_draft_worker", False):
            _stamp_forward_batch(fb, batch, model_runner)
        return fb

    cls.init_new = _wrapped_init_new
    _STATE["patched_mods"].add("forward_batch_info")


def _patch_model_runner(mod: Any) -> None:
    if "model_runner" in _STATE["patched_mods"] or not _verify_contract(mod, "model_runner"):
        return
    cls = mod.ModelRunner
    orig_forward_raw = cls._forward_raw

    def _wrapped_forward_raw(self, forward_batch, *args, **kwargs):
        if getattr(self, "is_draft_worker", False):
            return orig_forward_raw(self, forward_batch, *args, **kwargs)

        prev_fb = _STATE["active_fb"]
        _STATE["active_fb"] = forward_batch
        try:
            if env_bga_path():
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
                sc = _STATE["sidecars"].get(str(dev))
                if sc is None:
                    sc = get_or_create_sidecar(dev)
                if sc is not None and sc.bop is not None:
                    if getattr(getattr(self, "server_args", None), "enable_mixed_chunk", False):
                        raise RuntimeError(
                            "Beryl BOP1 probes do not support SGLang --enable-mixed-chunk (ForwardMode.MIXED)"
                        )
                    if isinstance(in_ids, torch.Tensor):
                        sc.bop.validate_capacity(int(in_ids.shape[0]))
                if sc is not None and sc.per_request_gate:
                    tok_gates = getattr(forward_batch, "_beryl_token_gates", None) or []
                    n_rows = int(in_ids.shape[0]) if isinstance(in_ids, torch.Tensor) else len(tok_gates)
                    bs = int(getattr(forward_batch, "batch_size", 0) or 0)
                    pad_to = max(n_rows, bs, len(tok_gates))
                    runner_graph = getattr(self, "graph_runner", None)
                    if runner_graph is not None:
                        max_bs = getattr(runner_graph, "max_bs", 0) or 0
                        if max_bs > 0 and n_rows <= max_bs:
                            pad_to = max(pad_to, int(max_bs))
                    sc.update_token_gate(tok_gates, total_rows=pad_to)
                    if env_trace_batch():
                        req_gates = getattr(forward_batch, "_beryl_req_gates", [])
                        fmode = getattr(forward_batch, "forward_mode", None)
                        print(
                            f"[beryl-sglang-batch] mode={fmode} req_gates={req_gates} "
                            f"n_tokens={len(tok_gates)} pad_to={pad_to}",
                            flush=True,
                        )
            out = orig_forward_raw(self, forward_batch, *args, **kwargs)
            # Apply read-only embedded BOP1 soft `</think>` logit bias on decode logits if loaded.
            if env_bga_path():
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
                        tok = getattr(self, "tokenizer", None) or _STATE.get("engine_tokenizer")
                        _, think_end_id = resolve_think_token_ids(tok)
                    if isinstance(logits, torch.Tensor) and think_end_id is not None and logits.ndim == 2:
                        is_decode = bool(
                            fwd_mode is not None and hasattr(fwd_mode, "is_decode") and fwd_mode.is_decode()
                        )
                        if is_decode:
                            req_ids = getattr(forward_batch, "_beryl_req_ids", None) or []
                            req_gates = getattr(forward_batch, "_beryl_req_gates", None)
                            req_in_think = getattr(forward_batch, "_beryl_req_in_think", None)
                            if (
                                req_ids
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
        if pending_site is None:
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
        if gathers_residual:
            residual = update.gather_residual_attn_tp(residual)

        sum_group = getattr(mod, "SumGroup", None)
        if sum_group is not None and group is sum_group.ATTN_TP:
            hidden_states = mod.attn_tp_all_reduce(
                hidden_states, forward_batch, may_quantize=update.quantized_sum
            )
        elif sum_group is not None and group is sum_group.TP:
            hidden_states = mod.tensor_model_parallel_all_reduce(hidden_states)
        elif group is not None:
            hidden_states = mod._sum_group(group).all_reduce(hidden_states)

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
        if pending_site is None:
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
        hidden_states, residual = mod.stream_of(forward_batch).export(
            hidden_states, takes_handoff=False
        )
        forward_batch.residual_stream = None
        if skip_empty and hidden_states.shape[0] == 0:
            if capture is not None:
                capture(hidden_states)
            return hidden_states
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
    if n_layers is not None and n_embd is not None:
        dims = probe_artifact_geometry(env_bga_path())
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
                attn_b = getattr(self, "attn_boundary", None)
                if attn_b is not None and hasattr(attn_b, "finish"):
                    orig_attn_finish = attn_b.finish
                    site0 = 2 * self._beryl_layer_id

                    def _beryl_attn_finish(hidden_states, forward_batch, _orig=orig_attn_finish, _site=site0):
                        _maybe_capture_last_token(hidden_states, _site, forward_batch)
                        sc = get_or_create_sidecar(hidden_states.device)
                        if sc.site_active(_site):
                            tp_size, _, _ = _resolve_tp_info()
                            if tp_size <= 1:
                                hidden_states = sc.apply_site(hidden_states, _site)
                            else:
                                forward_batch._beryl_pending_site = _site
                        return _orig(hidden_states, forward_batch)

                    attn_b.finish = _beryl_attn_finish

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
                            _maybe_capture_last_token(hidden_states, self._site, self._fb)
                            sc = get_or_create_sidecar(hidden_states.device)
                            if sc.site_active(self._site):
                                tp_size, _, _ = _resolve_tp_info()
                                if tp_size <= 1:
                                    hidden_states = sc.apply_site(hidden_states, self._site)
                                else:
                                    self._fb._beryl_pending_site = self._site
                            return self._inner.finish(hidden_states)

                    @contextlib.contextmanager
                    def _beryl_ffn_exit(forward_batch, _orig=orig_ffn_exit, _site=site1, _proxy=_FfnExitProxy):
                        with _orig(forward_batch) as exit_obj:
                            yield _proxy(exit_obj, forward_batch, _site)

                    ffn_b.exit = _beryl_ffn_exit

        cls.__init__ = _wrapped_init

    _wrap_decoder_cls(cls_lin)
    _wrap_decoder_cls(cls_attn)
    _STATE["patched_mods"].add("qwen3_5")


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


def install_sglang_hooks(*, force: bool = False) -> bool:
    """Register lazy Beryl hooks for SGLang. Returns False silently when unconfigured."""
    if _STATE["installed"] and not force:
        return True
    path_str = validate_startup_env()
    if not path_str:
        return False

    for mod_name, patcher in _TARGET_PATCHERS.items():
        if mod_name in sys.modules:
            patcher(sys.modules[mod_name])

    if not any(isinstance(f, _BerylSglangFinder) for f in sys.meta_path):
        sys.meta_path.insert(0, _BerylSglangFinder())

    _STATE["installed"] = True
    return True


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
    "build_token_gates_for_batch",
    "compose_cache_salt",
    "detect_sglang_version",
    "env_bga_path",
    "env_body_field",
    "env_capture_dir",
    "env_default_gate",
    "env_header_name",
    "env_per_request",
    "env_telemetry_sock",
    "env_tp_sync_mode",
    "env_trace_batch",
    "extract_next_token_logits",
    "freeze_request_cache_salt",
    "get_or_create_sidecar",
    "get_sglang_hook_diagnostics",
    "install_sglang_hooks",
    "make_cache_salt",
    "parse_and_strip_request",
    "parse_cache_salt_gate",
    "parse_cache_salt_tail_tokens",
    "parse_single_gate_header",
    "resolve_prefill_tail_tokens",
    "validate_startup_env",
]
