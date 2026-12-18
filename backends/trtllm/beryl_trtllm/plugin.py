"""Zero-fork TensorRT-LLM (PyTorch backend) runtime integration for Beryl `.bga` sidecars.

Supports:
- `BGA1-3 / BGX3` directional & spherical steering (with cross-layer consensus and stage masks),
- `BOP1` read-only overthinking probes with mixed-batch soft `</think>` logit nudging,
- `BRL1` continuous-batching low-rank adapters with prompt-boundary AutoRoute latching,
- Dedicated `torch.library.custom_op("beryl_trtllm::apply_site")` for `torch.compile` and CUDA Graphs,
- Architecture-agnostic decoder layer discovery across Llama, Qwen2/3, DeepSeek V2/V3,
  Gemma 2/3 (sandwich post-norms), Mistral, and Mixtral,
- Lazy `sys.meta_path` import hooks with declarative `PatchContract` drift diagnostics and
  fail-closed `.pth` import blocking when startup configuration is invalid,
- Multi-model routing via `BERYL_BGA_PATH` / `BERYL_BGA_MAP`, hot-reload via `maybe_reload()`,
- Unified fail-closed HTTP gate middleware (`X-Beryl-Gate` / `beryl_gate`), top-level `cache_salt`
  isolation, and request-lifecycle cleanup on completion, error, or cancellation.
"""

from __future__ import annotations

import contextvars
from dataclasses import dataclass
import hashlib
import importlib.abc
import importlib.metadata
import importlib.util
import inspect
import json
import os
from pathlib import Path
import socket
import struct
import sys
import threading
from typing import Any, Callable, Mapping, Sequence

try:
    import torch
    import torch.nn as nn
except ImportError:  # pragma: no cover - pure-Python fallback when PyTorch is absent
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]

try:
    from beryl.bundle import BerylBundle, load_bundle, probe_artifact_geometry
    from beryl.format import TokenGate
    from beryl.http_gate import (
        CACHE_SALT_GATE0 as CACHE_SALT_GATE0,
        CACHE_SALT_GATE1 as CACHE_SALT_GATE1,
        DEFAULT_GATE_FIELD,
        DEFAULT_GATE_HEADER,
        PROVENANCE_CHAT_TEMPLATE as PROVENANCE_CHAT_TEMPLATE,
        PROVENANCE_UNKNOWN as PROVENANCE_UNKNOWN,
        GateProtocolError,
        compose_cache_salt as compose_cache_salt,
        compute_prompt_identity_hash,
        make_cache_salt as make_cache_salt,
        parse_cache_salt_gate,
        parse_cache_salt_tail_tokens,
        parse_prefill_tail_spec,
        resolve_http_gate,
        resolve_prefill_tail_tokens,
    )
    from beryl_triton.sglang_protocol import infer_in_think_reverse
except ImportError:
    _THIS = Path(__file__).resolve()
    if len(_THIS.parents) > 3 and (_THIS.parents[3] / "python" / "beryl").is_dir():
        for _rel in ("python", "backends/triton"):
            _cand = _THIS.parents[3] / _rel
            if _cand.is_dir() and str(_cand) not in sys.path:
                sys.path.insert(0, str(_cand))
    from beryl.bundle import BerylBundle, load_bundle, probe_artifact_geometry
    from beryl.format import TokenGate
    from beryl.http_gate import (
        CACHE_SALT_GATE0 as CACHE_SALT_GATE0,
        CACHE_SALT_GATE1 as CACHE_SALT_GATE1,
        DEFAULT_GATE_FIELD,
        DEFAULT_GATE_HEADER,
        PROVENANCE_CHAT_TEMPLATE as PROVENANCE_CHAT_TEMPLATE,
        PROVENANCE_UNKNOWN as PROVENANCE_UNKNOWN,
        GateProtocolError,
        compose_cache_salt as compose_cache_salt,
        compute_prompt_identity_hash,
        make_cache_salt as make_cache_salt,
        parse_cache_salt_gate,
        parse_cache_salt_tail_tokens,
        parse_prefill_tail_spec,
        resolve_http_gate,
        resolve_prefill_tail_tokens,
    )
    from beryl_triton.sglang_protocol import infer_in_think_reverse

if torch is not None:
    from beryl_triton.bop_sidecar import OverthinkRuntimeSidecar, resolve_think_token_ids
    from beryl_triton.lowrank import BatchLowRankExecutor
    from beryl_triton.sidecar import (
        BGARuntimeSidecar,
        _canonical_device,
        _is_cuda_graph_capturing,
        _table_from_sidecar,
    )
else:  # pragma: no cover
    BGARuntimeSidecar = Any  # type: ignore[misc, assignment]
    OverthinkRuntimeSidecar = Any  # type: ignore[misc, assignment]
    BatchLowRankExecutor = Any  # type: ignore[misc, assignment]

    def _canonical_device(device: Any) -> str:
        return str(device)

    def _is_cuda_graph_capturing(_device: Any) -> bool:
        return False

    def _table_from_sidecar(_sc: Any, _device: Any) -> Any:
        raise RuntimeError("PyTorch is required to build Beryl device tables")

    def resolve_think_token_ids(tokenizer: Any = None) -> tuple[int | None, int | None]:
        start_env = os.environ.get("BERYL_THINK_START_ID", "").strip()
        end_env = os.environ.get("BERYL_THINK_END_ID", "").strip()
        start_id = int(start_env) if start_env.isdigit() else None
        end_id = int(end_env) if end_env.isdigit() else None
        if tokenizer is not None and (start_id is None or end_id is None):
            conv = getattr(tokenizer, "convert_tokens_to_ids", None)
            if callable(conv):
                unk = getattr(tokenizer, "unk_token_id", None)
                if start_id is None:
                    tid = conv("<think>")
                    if isinstance(tid, int) and tid >= 0 and tid != unk:
                        start_id = tid
                if end_id is None:
                    tid = conv("</think>")
                    if isinstance(tid, int) and tid >= 0 and tid != unk:
                        end_id = tid
        return start_id, end_id


TESTED_TRTLLM_RANGE = ">=0.17.0,<2.0.0"

_TRUE_STRS = frozenset({"1", "true", "yes", "on"})
_PER_REQ_MODES = frozenset({"per_request", "per-request", "request"})
_GENERATION_SUFFIXES = ("/chat/completions", "/completions", "/messages", "/responses", "/generate")

_ATTN_ATTRS = ("self_attn", "linear_attn", "attn", "attention", "mixer")
_MLP_ATTRS = ("mlp", "feed_forward", "block_sparse_moe", "moe", "ffn")
_ROW_PROJ_ATTRS = ("o_proj", "out_proj", "down_proj", "c_proj", "dense_4h_to_h", "proj", "w2")

_CURRENT_REQ_GATE: contextvars.ContextVar[int | None] = contextvars.ContextVar(
    "beryl_trtllm_req_gate", default=None
)
_CURRENT_REQ_PROVENANCE: contextvars.ContextVar[str] = contextvars.ContextVar(
    "beryl_trtllm_req_provenance", default=PROVENANCE_UNKNOWN
)


@dataclass(frozen=True)
class PatchContract:
    """Declarative compatibility contract for an upstream TensorRT-LLM internal module."""

    key: str
    module: str
    tier: str  # "core" | "optional"
    required_attrs: tuple[str, ...] = ()
    any_of_attrs: tuple[str, ...] = ()


_PATCH_CONTRACTS: dict[str, PatchContract] = {
    "model_engine": PatchContract(
        key="model_engine",
        module="tensorrt_llm._torch.pyexecutor.model_engine",
        tier="core",
        required_attrs=("PyTorchModelEngine", "PyTorchModelEngine.forward"),
    ),
    "openai_server": PatchContract(
        key="openai_server",
        module="tensorrt_llm.serve.openai_server",
        tier="core",
        required_attrs=("OpenAIServer",),
    ),
    "py_executor": PatchContract(
        key="py_executor",
        module="tensorrt_llm._torch.pyexecutor.py_executor",
        tier="optional",
        required_attrs=("PyExecutor",),
        any_of_attrs=(
            "PyExecutor._handle_responses",
            "PyExecutor._cleanup_requests",
            "PyExecutor._finish_requests",
            "PyExecutor.shutdown",
        ),
    ),
}

_STATE: dict[str, Any] = {
    "installed": False,
    "startup_error": None,       # str | None when .pth fail-closed blocker is armed
    "custom_op_registered": False,
    "active_bga_path": None,     # resolved path bound to the active model
    "sidecars": {},              # canonical device str -> BGARuntimeSidecar
    "file_sig_by_sidecar": {},   # id(sidecar) -> (mtime_ns, size)
    "digest_by_path": {},        # path_str -> residual_digest | None
    "meta_by_path": {},          # path_str -> (is_stage_sensitive, has_lowrank)
    "telemetry_started": False,
    "req_gate_by_id": {},        # req_id -> 0 | 1
    "req_tail_k_by_id": {},      # req_id -> int
    "engine_tokenizer": None,
    "resolved_think_ids": None,  # (think_start_id, think_end_id) | None
    "patched_mods": set(),       # contract keys confirmed active
    "hooked_targets": set(),     # contract keys whose classes have been wrapped
    "drift_warnings": [],        # list[dict[str, Any]]
}


def _env_lower(name: str) -> str:
    return os.environ.get(name, "").strip().lower()


def env_bga_path() -> str:
    return os.environ.get("BERYL_BGA_PATH", "").strip()


def env_bga_map() -> str:
    return os.environ.get("BERYL_BGA_MAP", "").strip()


def env_bga_configured() -> bool:
    return bool(env_bga_path() or env_bga_map())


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


def _require_torch() -> Any:
    if torch is None or nn is None:
        raise RuntimeError("PyTorch is required for TensorRT-LLM runtime sidecar execution")
    return torch


def detect_trtllm_version() -> str | None:
    """Best-effort detection of the installed TensorRT-LLM version."""
    mod = sys.modules.get("tensorrt_llm")
    if mod is not None:
        ver = getattr(mod, "__version__", None)
        if ver:
            return str(ver)
    for dist_name in ("tensorrt-llm", "tensorrt_llm"):
        try:
            return importlib.metadata.version(dist_name)
        except Exception:
            continue
    return None


def _has_dotted_attr(obj: Any, dotted: str) -> bool:
    cur = obj
    for part in dotted.split("."):
        if not hasattr(cur, part):
            return False
        cur = getattr(cur, part)
    return cur is not None


def _record_drift(
    key: str,
    *,
    missing_required: Sequence[str] = (),
    missing_any_of: Sequence[str] = (),
    fail_closed_override: bool | None = None,
) -> None:
    contract = _PATCH_CONTRACTS[key]
    ver = detect_trtllm_version() or "unknown"
    detail = {
        "key": key,
        "module": contract.module,
        "tier": contract.tier,
        "trtllm_version": ver,
        "tested_range": TESTED_TRTLLM_RANGE,
        "missing_required": list(missing_required),
        "missing_any_of": list(missing_any_of),
    }
    _STATE["drift_warnings"].append(detail)
    missing_desc = ", ".join(missing_required or missing_any_of)
    should_fail = (
        fail_closed_override
        if fail_closed_override is not None
        else (contract.tier == "core" and env_per_request())
    )
    if should_fail:
        raise RuntimeError(
            f"[beryl-trtllm] fail-closed core contract drift in {contract.module} "
            f"(tensorrt_llm={ver}, tested={TESTED_TRTLLM_RANGE}): missing [{missing_desc}]"
        )
    print(
        f"[beryl-trtllm][compat-warning] upstream symbol drift in {contract.module} "
        f"(tier={contract.tier}, tensorrt_llm={ver}, tested={TESTED_TRTLLM_RANGE}): "
        f"missing [{missing_desc}]; skipping patch cleanly.",
        flush=True,
    )


def _verify_contract(mod: Any, key: str) -> bool:
    """Verify an upstream TensorRT-LLM module against its PatchContract."""
    contract = _PATCH_CONTRACTS[key]
    missing_req = [a for a in contract.required_attrs if not _has_dotted_attr(mod, a)]
    missing_any = (
        bool(contract.any_of_attrs)
        and not any(_has_dotted_attr(mod, a) for a in contract.any_of_attrs)
    )
    if not missing_req and not missing_any:
        return True
    _record_drift(
        key,
        missing_required=missing_req,
        missing_any_of=contract.any_of_attrs if missing_any else (),
    )
    return False


def get_trtllm_hook_diagnostics() -> dict[str, Any]:
    """Return structured runtime diagnostics for TensorRT-LLM zero-fork compatibility auditing."""
    return {
        "installed": bool(_STATE["installed"]),
        "startup_error": _STATE["startup_error"],
        "active_bga_path": _STATE["active_bga_path"],
        "trtllm_version": detect_trtllm_version(),
        "tested_range": TESTED_TRTLLM_RANGE,
        "patched_modules": sorted(_STATE["patched_mods"]),
        "drift_warnings": list(_STATE["drift_warnings"]),
        "registered_targets": sorted(_TARGET_PATCHERS.keys()),
        "per_request": env_per_request(),
        "bga_configured": env_bga_configured(),
        "contracts": {
            k: {
                "module": c.module,
                "tier": c.tier,
                "required_attrs": list(c.required_attrs),
                "any_of_attrs": list(c.any_of_attrs),
            }
            for k, c in _PATCH_CONTRACTS.items()
        },
    }


def parse_bga_map(raw: str | None) -> dict[str, str]:
    """Parse `BERYL_BGA_MAP` from a JSON file path, JSON string, `key=path,...`, or bare paths."""
    if not raw or not raw.strip():
        return {}
    s = raw.strip()
    p = Path(s).expanduser()
    if p.is_file():
        data = json.loads(p.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError(f"BERYL_BGA_MAP JSON file must map model patterns to .bga paths: {s}")
        return {str(k).strip(): str(v).strip() for k, v in data.items() if str(k).strip() and str(v).strip()}
    if s.startswith("{"):
        data = json.loads(s)
        if not isinstance(data, dict):
            raise ValueError("BERYL_BGA_MAP JSON string must be an object mapping patterns to .bga paths")
        return {str(k).strip(): str(v).strip() for k, v in data.items() if str(k).strip() and str(v).strip()}

    mapping: dict[str, str] = {}
    bare_idx = 0
    for entry in s.split(","):
        item = entry.strip()
        if not item:
            continue
        if "=" in item:
            k, v = item.split("=", 1)
            ks, vs = k.strip(), v.strip()
            if not ks or not vs:
                raise ValueError(f"Invalid BERYL_BGA_MAP entry: {item!r}")
            mapping[ks] = vs
        else:
            mapping[f"*:{bare_idx}"] = item
            bare_idx += 1
    return mapping


def _infer_model_dims(model: Any) -> tuple[int | None, int | None]:
    if model is None:
        return None, None
    n_layers: int | None = None
    n_embd: int | None = None

    layers = discover_trtllm_decoder_layers(model)
    if layers:
        n_layers = len(layers)

    for holder in (
        getattr(model, "config", None),
        getattr(model, "pretrained_config", None),
        getattr(getattr(model, "model_config", None), "pretrained_config", None),
        getattr(getattr(model, "model", None), "config", None),
    ):
        if holder is None:
            continue
        if n_layers is None:
            cand_l = getattr(holder, "num_hidden_layers", None) or getattr(holder, "num_layers", None)
            if isinstance(cand_l, int) and cand_l > 0:
                n_layers = cand_l
        if n_embd is None:
            cand_d = getattr(holder, "hidden_size", None) or getattr(holder, "n_embd", None)
            if isinstance(cand_d, int) and cand_d > 0:
                n_embd = cand_d

    if n_embd is None and torch is not None:
        for emb_path in (("model", "embed_tokens"), ("embed_tokens",), ("transformer", "wte")):
            cur: Any = model
            for attr in emb_path:
                cur = getattr(cur, attr, None)
                if cur is None:
                    break
            w = getattr(cur, "weight", None)
            if isinstance(w, torch.Tensor) and w.ndim >= 2:
                n_embd = int(w.shape[-1])
                break
    return n_layers, n_embd


def _infer_model_name(engine_or_model: Any) -> str:
    if engine_or_model is None:
        return ""
    inner_model = getattr(engine_or_model, "model", None)
    inner_mcfg = getattr(inner_model, "model_config", None) if inner_model is not None else None
    for holder in (
        engine_or_model,
        getattr(engine_or_model, "llm_args", None),
        getattr(engine_or_model, "model_config", None),
        getattr(engine_or_model, "config", None),
        getattr(engine_or_model, "pretrained_config", None),
        getattr(getattr(engine_or_model, "model_config", None), "pretrained_config", None),
        inner_model,
        inner_mcfg,
        getattr(inner_model, "config", None) if inner_model is not None else None,
        getattr(inner_mcfg, "pretrained_config", None) if inner_mcfg is not None else None,
    ):
        if holder is None:
            continue
        for attr in ("_name_or_path", "model_name", "model_path", "checkpoint_dir", "model"):
            val = getattr(holder, attr, None)
            if isinstance(val, (str, Path)) and str(val).strip():
                return str(val).strip()
    return type(engine_or_model).__name__


def resolve_bga_path_for_model(
    model: Any = None,
    model_name: str | None = None,
    *,
    bga_path: str | None = None,
    bga_map: Mapping[str, str] | None = None,
    fail_closed: bool | None = None,
) -> str | None:
    """Resolve the matching `.bga` path from `BERYL_BGA_MAP` or `BERYL_BGA_PATH`.

    When `BERYL_BGA_MAP` is configured, no entry matches the model, and no explicit
    `BERYL_BGA_PATH` fallback is set, fails closed under `BERYL_PER_REQUEST=1` (or
    `fail_closed=True`) instead of silently disabling Beryl.
    """
    mapping = dict(bga_map) if bga_map is not None else parse_bga_map(env_bga_map())
    name_str = str(model_name or (_infer_model_name(model) if model is not None else "")).strip()
    name_base = Path(name_str).name if name_str else ""
    n_layers, n_embd = _infer_model_dims(model)

    if mapping:
        wildcard_path: str | None = None
        geom_candidates: list[str] = []
        for pat, cand in mapping.items():
            if pat == "*":
                wildcard_path = cand
                continue
            if pat.startswith("*:"):
                geom_candidates.append(cand)
                continue
            if name_str and (pat == name_str or pat == name_base or pat.lower() in name_str.lower()):
                cp = Path(cand).expanduser()
                if not cp.is_file():
                    raise FileNotFoundError(
                        f"[beryl-trtllm] BERYL_BGA_MAP pattern {pat!r} matched {name_str!r}, "
                        f"but artifact does not exist: {cp}"
                    )
                return str(cp)
            geom_candidates.append(cand)

        if n_layers is not None:
            for cand in geom_candidates:
                cp = Path(cand).expanduser()
                dims = probe_artifact_geometry(cp)
                if dims is not None and dims[0] == n_layers and (n_embd is None or dims[1] == n_embd):
                    return str(cp)

        if wildcard_path is not None:
            cp = Path(wildcard_path).expanduser()
            if not cp.is_file():
                raise FileNotFoundError(
                    f"[beryl-trtllm] BERYL_BGA_MAP wildcard '*' points to missing artifact: {cp}"
                )
            return str(cp)

    single = bga_path if bga_path is not None else env_bga_path()
    if single and single.strip():
        return str(Path(single.strip()).expanduser())

    if mapping:
        should_fail = env_per_request() if fail_closed is None else bool(fail_closed)
        msg = (
            f"[beryl-trtllm] BERYL_BGA_MAP matched no artifact for model={name_str or '<unknown>'} "
            f"(dims={n_layers}L x {n_embd}D, keys={sorted(mapping.keys())}) "
            "and no BERYL_BGA_PATH fallback is configured."
        )
        if should_fail:
            raise RuntimeError(msg)
        print(f"{msg} Skipping attachment cleanly.", flush=True)
    return None


def _resolve_active_bga_path(bga_path: str | None = None) -> str:
    if bga_path is not None and str(bga_path).strip():
        return str(Path(str(bga_path).strip()).expanduser())
    active = _STATE.get("active_bga_path")
    if isinstance(active, str) and active.strip():
        return active.strip()
    if _STATE["sidecars"]:
        last_sc = next(reversed(list(_STATE["sidecars"].values())))
        if getattr(last_sc, "path", None):
            return str(last_sc.path)
    single = env_bga_path()
    if single:
        return str(Path(single).expanduser())
    raw_map = env_bga_map()
    if raw_map:
        try:
            mapping = parse_bga_map(raw_map)
        except Exception:
            mapping = {}
        unique_paths = list(dict.fromkeys(str(Path(v).expanduser()) for v in mapping.values()))
        if len(unique_paths) == 1:
            return unique_paths[0]
    return ""


def _load_bundle_meta(bga_path: str | None = None) -> tuple[str | None, bool, bool]:
    path = _resolve_active_bga_path(bga_path)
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
        bundle: BerylBundle = load_bundle(path, require_stateless=True)
        _STATE["digest_by_path"][path] = bundle.residual_digest
        _STATE["meta_by_path"][path] = (bundle.is_stage_sensitive, bundle.has_lowrank)
        return bundle.residual_digest, bundle.is_stage_sensitive, bundle.has_lowrank
    except Exception:
        return None, True, False


def current_residual_digest(bga_path: str | None = None) -> str | None:
    """Return cached 12-hex residual-only digest for the active Beryl artifact."""
    digest, _, _ = _load_bundle_meta(bga_path)
    return digest


def _file_sig(path_str: str) -> tuple[int, int] | None:
    try:
        st = os.stat(path_str)
        return (int(st.st_mtime_ns), int(st.st_size))
    except OSError:
        return None


def maybe_reload_sidecar(sidecar: BGARuntimeSidecar) -> bool:
    """Hot-reload a live `BGARuntimeSidecar` if its backing `.bga` file changed on disk.

    Prefers native `sidecar.maybe_reload()` when available, falling back to an in-place
    CUDA-Graph-safe tensor refresh preserving fixed device buffer addresses.
    """
    if sidecar is None or _is_cuda_graph_capturing(getattr(sidecar, "device", "cpu")):
        return False

    native_fn = getattr(sidecar, "maybe_reload", None)
    if callable(native_fn):
        reloaded = bool(native_fn())
        if reloaded:
            path_str = str(sidecar.path)
            _STATE["digest_by_path"][path_str] = sidecar.residual_digest
            _STATE["meta_by_path"][path_str] = (sidecar.is_stage_sensitive, sidecar.has_lowrank)
            sig = _file_sig(path_str)
            if sig is not None:
                _STATE["file_sig_by_sidecar"][id(sidecar)] = sig
        return reloaded

    path_str = str(getattr(sidecar, "path", "") or "")
    if not path_str:
        return False
    cur_sig = _file_sig(path_str)
    if cur_sig is None:
        return False
    prev_sig = _STATE["file_sig_by_sidecar"].get(id(sidecar))
    if prev_sig is None:
        _STATE["file_sig_by_sidecar"][id(sidecar)] = cur_sig
        return False
    if cur_sig == prev_sig:
        return False

    _require_torch()
    bundle = load_bundle(path_str, require_stateless=True)
    if bundle.n_layers != sidecar.n_layers or bundle.n_embd != sidecar.n_embd:
        raise ValueError(
            f"[beryl-trtllm] Hot-reload geometry mismatch for {path_str}: "
            f"expected ({sidecar.n_layers}L x {sidecar.n_embd}D), "
            f"got ({bundle.n_layers}L x {bundle.n_embd}D)"
        )

    dev = sidecar.device
    new_table = _table_from_sidecar(bundle.sidecar, dev) if bundle.sidecar is not None else None
    if new_table is not None:
        old_table = sidecar.table
        if (
            old_table is not None
            and old_table.n_axes == new_table.n_axes
            and len(sidecar._p4_sites) == sidecar.n_sites
        ):
            for s in range(sidecar.n_sites):
                sidecar._p4_sites[s].copy_(new_table.params4[s])
                sidecar._dir_sites[s].copy_(new_table.dir_v[s])
                sidecar._agg_cfg_sites[s].copy_(new_table.agg_cfg[s])
            if new_table.has_det and new_table.det_v is not None:
                if sidecar._det_sites is not None and len(sidecar._det_sites) == sidecar.n_sites:
                    for s in range(sidecar.n_sites):
                        sidecar._det_sites[s].copy_(new_table.det_v[s])
                else:
                    sidecar._det_sites = [new_table.det_v[s].contiguous() for s in range(sidecar.n_sites)]
            else:
                sidecar._det_sites = None
        else:
            sidecar._p4_sites = [new_table.params4[s].contiguous() for s in range(sidecar.n_sites)]
            sidecar._dir_sites = [new_table.dir_v[s].contiguous() for s in range(sidecar.n_sites)]
            sidecar._det_sites = (
                [new_table.det_v[s].contiguous() for s in range(sidecar.n_sites)]
                if new_table.has_det and new_table.det_v is not None
                else None
            )
            sidecar._agg_cfg_sites = [new_table.agg_cfg[s].contiguous() for s in range(sidecar.n_sites)]
        sidecar.table = new_table
    else:
        sidecar.table = None
        sidecar._p4_sites = []
        sidecar._dir_sites = []
        sidecar._det_sites = None
        sidecar._agg_cfg_sites = []

    sidecar.bop = (
        OverthinkRuntimeSidecar(bundle.bop, device=dev, max_tokens=sidecar.max_gate_tokens)
        if bundle.bop is not None
        else None
    )
    sidecar.lowrank = (
        BatchLowRankExecutor(bundle.lowrank, device=dev, max_tokens=sidecar.max_gate_tokens)
        if bundle.lowrank is not None
        else None
    )
    sidecar.bundle = bundle
    sidecar.active_sites = [
        bool(
            (sidecar.table is not None and sidecar.table.active_sites[s])
            or (sidecar.bop is not None and sidecar.bop.site_active(s))
            or (sidecar.lowrank is not None and sidecar.lowrank.site_active(s))
        )
        for s in range(sidecar.n_sites)
    ]
    sidecar._sync_state_buf()
    _STATE["file_sig_by_sidecar"][id(sidecar)] = cur_sig
    _STATE["digest_by_path"][path_str] = sidecar.residual_digest
    _STATE["meta_by_path"][path_str] = (sidecar.is_stage_sensitive, sidecar.has_lowrank)
    return True


def _extract_mapping(engine_or_model: Any, mapping: Any = None) -> Any:
    if mapping is not None:
        return mapping
    if engine_or_model is None:
        return None
    for attr in ("mapping", "parallel_config"):
        cand = getattr(engine_or_model, attr, None)
        if cand is not None:
            return cand
    for parent_attr in ("model_config", "config", "pretrained_config", "model"):
        parent = getattr(engine_or_model, parent_attr, None)
        if parent is None:
            continue
        for attr in ("mapping", "parallel_config"):
            cand = getattr(parent, attr, None)
            if cand is not None:
                return cand
        inner_cfg = getattr(parent, "config", None) or getattr(parent, "pretrained_config", None)
        if inner_cfg is not None:
            cand = getattr(inner_cfg, "mapping", None)
            if cand is not None:
                return cand
    return None


def _resolve_tp_info(mapping: Any = None) -> tuple[int, int, Any]:
    """Resolve `(tp_size, tp_rank, tp_process_group)` from TRT-LLM distributed or `torch.distributed`."""
    if mapping is not None:
        tp_size = int(getattr(mapping, "tp_size", getattr(mapping, "tensor_parallel_size", 1)) or 1)
        tp_rank = int(getattr(mapping, "tp_rank", 0) or 0)
        if tp_size > 1:
            pg = getattr(mapping, "tp_group_pg", None)
            raw_grp = getattr(mapping, "tp_group", None)
            if pg is None and raw_grp is not None and not isinstance(raw_grp, (list, tuple)):
                pg = getattr(raw_grp, "device_group", raw_grp)
            if pg is None:
                _, _, pg = _resolve_trtllm_dist_tp_group()
            return tp_size, tp_rank, pg

    tp_size, tp_rank, pg = _resolve_trtllm_dist_tp_group()
    if tp_size > 1:
        return tp_size, tp_rank, pg

    if torch is not None:
        try:
            import torch.distributed as dist

            if dist.is_available() and dist.is_initialized():
                ws = int(dist.get_world_size())
                if ws > 1:
                    return ws, int(dist.get_rank()), None
        except Exception:
            pass
    return 1, 0, None


def _resolve_trtllm_dist_tp_group() -> tuple[int, int, Any]:
    try:
        import tensorrt_llm._torch.distributed as tdist  # type: ignore[import-not-found]
    except Exception:
        return 1, 0, None

    tp_size = 1
    tp_rank = 0
    pg = None
    try:
        for sz_name in ("get_tensor_model_parallel_world_size", "get_tp_size"):
            fn = getattr(tdist, sz_name, None)
            if callable(fn):
                tp_size = int(fn())
                break
        for rk_name in ("get_tensor_model_parallel_rank", "get_tp_rank"):
            fn = getattr(tdist, rk_name, None)
            if callable(fn):
                tp_rank = int(fn())
                break
        if tp_size > 1:
            for grp_name in ("get_tensor_model_parallel_group", "get_tp_group"):
                fn = getattr(tdist, grp_name, None)
                if callable(fn):
                    grp = fn()
                    pg = getattr(grp, "device_group", grp)
                    break
    except Exception:
        return 1, 0, None
    return tp_size, tp_rank, pg


def _assert_trtllm_supported_parallelism(engine_or_model: Any = None, *, mapping: Any = None) -> None:
    """Fail closed on unsupported Pipeline Parallelism (`PP > 1`), Sequence Parallelism, or Context Parallelism."""
    try:
        import tensorrt_llm._torch.distributed as tdist  # type: ignore[import-not-found]

        for pp_name in ("get_pipeline_model_parallel_world_size", "get_pp_size"):
            fn = getattr(tdist, pp_name, None)
            if callable(fn):
                pp_sz = int(fn())
                if pp_sz > 1:
                    raise RuntimeError(
                        f"[beryl-trtllm] Pipeline Parallelism (pp_size={pp_sz} > 1) is unsupported; "
                        "BGX3 cross-layer consensus, BOP1, and BRL1 require all 2*L sites on one worker."
                    )
        get_pp = getattr(tdist, "get_pp_group", None)
        if callable(get_pp):
            grp = get_pp()
            pp_ws = int(getattr(grp, "world_size", 1) or 1)
            if pp_ws > 1:
                raise RuntimeError(
                    f"[beryl-trtllm] Pipeline Parallelism (pp_size={pp_ws} > 1) is unsupported."
                )
    except RuntimeError:
        raise
    except Exception:
        pass

    eff_map = _extract_mapping(engine_or_model, mapping=mapping)
    containers = [
        c
        for c in (
            eff_map,
            engine_or_model,
            getattr(engine_or_model, "model_config", None),
            getattr(engine_or_model, "config", None),
        )
        if c is not None
    ]
    for cfg in containers:
        pp_sz = int(getattr(cfg, "pp_size", getattr(cfg, "pipeline_parallel_size", 1)) or 1)
        if pp_sz > 1:
            raise RuntimeError(
                f"[beryl-trtllm] Pipeline Parallelism (pp_size={pp_sz} > 1) is unsupported; "
                "BGX3 cross-layer consensus, BOP1, and BRL1 require all 2*L sites on one worker."
            )
        cp_sz = int(getattr(cfg, "cp_size", getattr(cfg, "context_parallel_size", 1)) or 1)
        if cp_sz > 1:
            raise RuntimeError(
                f"[beryl-trtllm] Context / Sequence Parallelism (cp_size={cp_sz} > 1) is unsupported."
            )
        for sp_attr in (
            "enable_sequence_parallelism",
            "enable_sp",
            "use_sequence_parallelism",
            "sequence_parallel",
        ):
            if bool(getattr(cfg, sp_attr, False)):
                raise RuntimeError(
                    f"[beryl-trtllm] Sequence Parallelism ({sp_attr}=True) is unsupported."
                )
        if bool(getattr(cfg, "enable_attention_dp", False)):
            raise RuntimeError(
                "[beryl-trtllm] Attention Data Parallelism (enable_attention_dp=True) is unsupported."
            )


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
            print(f"[beryl-trtllm] telemetry bind failed ({sock_path}): {exc}", flush=True)
            return
        while True:
            try:
                conn, _ = srv.accept()
            except OSError:
                break
            try:
                cmd = conn.recv(64).decode("utf-8", errors="ignore").strip().upper()
                if cmd == "RESET":
                    for sc in list(_STATE["sidecars"].values()):
                        sc.reset_telemetry()
                    resp: dict[str, Any] = {"ok": True}
                else:
                    resp = {
                        "ok": True,
                        "devices": {k: sc.get_telemetry() for k, sc in _STATE["sidecars"].items()},
                    }
                conn.sendall((json.dumps(resp) + "\n").encode("utf-8"))
            except Exception as exc:
                try:
                    conn.sendall((json.dumps({"ok": False, "error": str(exc)}) + "\n").encode("utf-8"))
                except Exception:
                    pass
            finally:
                conn.close()

    threading.Thread(target=_serve, daemon=True, name="beryl-trtllm-telemetry").start()


def get_or_create_sidecar(
    device: Any,
    *,
    bga_path: str | None = None,
    per_request_gate: bool | None = None,
    hot_reload: bool | None = None,
) -> BGARuntimeSidecar | None:
    """Return or lazily initialize the persistent device-resident `.bga` runtime sidecar."""
    _require_torch()
    path = _resolve_active_bga_path(bga_path)
    if not path:
        return None
    dev = _canonical_device(device)
    key = str(dev)
    sc = _STATE["sidecars"].get(key)
    if sc is not None and str(sc.path) == str(path):
        _STATE["active_bga_path"] = str(path)
        return sc
    use_token_gate = True if per_request_gate is None else bool(per_request_gate)
    kw: dict[str, Any] = {
        "device": dev,
        "cuda_graph_safe": True,
        "per_request_gate": use_token_gate,
        "default_gate": env_default_gate(),
        "telemetry": (_env_lower("BERYL_TELEMETRY") in _TRUE_STRS or bool(env_telemetry_sock())),
    }
    if hot_reload is not None:
        kw["hot_reload"] = bool(hot_reload)
    sc = BGARuntimeSidecar(path, **kw)
    _STATE["sidecars"][key] = sc
    _STATE["active_bga_path"] = str(path)
    sig = _file_sig(str(path))
    if sig is not None:
        _STATE["file_sig_by_sidecar"][id(sc)] = sig
    _STATE["digest_by_path"][str(path)] = sc.residual_digest
    _STATE["meta_by_path"][str(path)] = (sc.is_stage_sensitive, sc.has_lowrank)
    _start_telemetry_server_once()
    return sc


def _ensure_custom_op_registered() -> None:
    """Register dedicated `torch.ops.beryl_trtllm.apply_site` for `torch.compile` and CUDA Graphs.

    Uses the `beryl_trtllm` namespace so TensorRT-LLM and vLLM sidecar registries stay strictly
    isolated when loaded in the same Python process.
    """
    _require_torch()
    if _STATE["custom_op_registered"]:
        return
    if hasattr(torch.ops, "beryl_trtllm") and hasattr(torch.ops.beryl_trtllm, "apply_site"):
        _STATE["custom_op_registered"] = True
        return

    @torch.library.custom_op("beryl_trtllm::apply_site", mutates_args=("hidden_states",))
    def _apply_site_op(hidden_states: torch.Tensor, site: int) -> None:
        dev_key = str(_canonical_device(hidden_states.device))
        sc = _STATE["sidecars"].get(dev_key)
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


def _extract_hidden_tensor(output: Any) -> Any:
    if torch is None:
        return None
    if isinstance(output, torch.Tensor):
        return output
    if isinstance(output, (tuple, list)) and len(output) > 0 and isinstance(output[0], torch.Tensor):
        return output[0]
    return None


def discover_trtllm_decoder_layers(model: Any) -> list[Any]:
    """Locate the ordered list of transformer decoder layers across TensorRT-LLM PyTorch models."""
    candidates = (
        ("model", "layers"),
        ("language_model", "model", "layers"),
        ("language_model", "layers"),
        ("transformer", "layers"),
        ("transformer", "h"),
        ("backbone", "layers"),
        ("gpt_neox", "layers"),
        ("layers",),
    )
    list_types: tuple[type, ...] = (nn.ModuleList, list, tuple) if nn is not None else (list, tuple)
    for path in candidates:
        cur: Any = model
        ok = True
        for attr in path:
            cur = getattr(cur, attr, None)
            if cur is None:
                ok = False
                break
        if ok and isinstance(cur, list_types) and len(cur) > 0:
            return list(cur)

    if nn is not None and isinstance(model, nn.Module):
        best: list[Any] = []
        for _, mod in model.named_modules():
            if isinstance(mod, nn.ModuleList) and len(mod) > len(best):
                first = mod[0]
                if any(hasattr(first, a) for a in _ATTN_ATTRS) or any(hasattr(first, m) for m in _MLP_ATTRS):
                    best = list(mod)
        return best
    return []


def _find_child(layer: Any, names: Sequence[str]) -> Any:
    for name in names:
        sub = getattr(layer, name, None)
        if sub is not None and (nn is None or isinstance(sub, nn.Module)):
            return sub
    return None


def _is_sandwich_layer(layer: Any) -> bool:
    """Detect Gemma 2/3 sandwich post-norm decoder layers."""
    post_attn = getattr(layer, "post_attention_layernorm", None)
    if post_attn is None or (nn is not None and not isinstance(post_attn, nn.Module)):
        return False
    pre_ffn = getattr(layer, "pre_feedforward_layernorm", None)
    post_ffn = getattr(layer, "post_feedforward_layernorm", None)
    has_pre = pre_ffn is not None and (nn is None or isinstance(pre_ffn, nn.Module))
    has_post = post_ffn is not None and (nn is None or isinstance(post_ffn, nn.Module))
    return has_pre or has_post


def _sublayer_defers_tp_allreduce(submod: Any) -> bool:
    """Return True if a sublayer or its row-parallel output projection defers TP AllReduce."""
    def _check(obj: Any) -> bool:
        if getattr(obj, "reduce_results", True) is False:
            return True
        if getattr(obj, "reduce_output", True) is False:
            return True
        strat = getattr(obj, "allreduce_strategy", None)
        if isinstance(strat, str) and strat.strip().upper() == "NONE":
            return True
        return False

    if _check(submod):
        return True
    for proj_name in _ROW_PROJ_ATTRS:
        proj = getattr(submod, proj_name, None)
        if proj is not None and _check(proj):
            return True
    return False


def attach_beryl_to_trtllm_model(
    model: Any,
    sidecar: BGARuntimeSidecar,
    *,
    use_custom_op: bool = True,
    mapping: Any = None,
) -> list[Any]:
    """Attach post-AllReduce, pre-residual-add Attention (`2*l`) and MLP/MoE (`2*l+1`) hooks.

    Supports Llama, Qwen2/3, DeepSeek V2/V3, Gemma 2/3 (sandwich post-norms), Mistral, and Mixtral.
    Fails closed on `PP > 1`, Sequence/Context Parallelism, layer count mismatch, missing active
    submodules, or `TP > 1` with `reduce_results=False`.
    """
    _require_torch()
    _assert_trtllm_supported_parallelism(model, mapping=mapping)

    if getattr(model, "_beryl_trtllm_hooks_attached", False):
        return list(getattr(model, "_beryl_trtllm_hook_handles", []))

    layers = discover_trtllm_decoder_layers(model)
    if not layers:
        raise RuntimeError(f"[beryl-trtllm] Could not discover decoder layers on {type(model).__name__}")
    if len(layers) != sidecar.n_layers:
        raise RuntimeError(
            f"[beryl-trtllm] Layer count mismatch on {type(model).__name__}: "
            f"model has {len(layers)} layers, artifact expects {sidecar.n_layers} "
            "(note: Pipeline Parallelism pp_size > 1 is unsupported)."
        )

    dev_key = str(_canonical_device(sidecar.device))
    _STATE["sidecars"][dev_key] = sidecar
    if getattr(sidecar, "path", None):
        _STATE["active_bga_path"] = str(sidecar.path)
        sig = _file_sig(str(sidecar.path))
        if sig is not None:
            _STATE["file_sig_by_sidecar"][id(sidecar)] = sig

    if use_custom_op:
        _ensure_custom_op_registered()

    eff_map = _extract_mapping(model, mapping=mapping)
    tp_size, _, _ = _resolve_tp_info(eff_map)
    handles: list[Any] = []
    n_sites = sidecar.n_sites
    hot_reload = bool(getattr(sidecar, "hot_reload", False))

    def _make_hook(site_id: int):
        def _hook(_mod: Any, _inp: Any, out: Any) -> Any:
            h = _extract_hidden_tensor(out)
            if h is not None and h.ndim >= 2 and h.shape[0] > 0:
                if use_custom_op:
                    torch.ops.beryl_trtllm.apply_site(h, site_id)
                else:
                    t_sz, t_rk, t_gp = _resolve_tp_info(eff_map)
                    sidecar.apply_site(
                        h,
                        site_id,
                        tp_size=t_sz,
                        tp_rank=t_rk,
                        tp_group=t_gp,
                        tp_sync_mode=env_tp_sync_mode(),
                    )
            return out

        return _hook

    for layer_idx, layer in enumerate(layers):
        attn_site = 2 * layer_idx
        mlp_site = 2 * layer_idx + 1
        is_sandwich = _is_sandwich_layer(layer)
        raw_attn = _find_child(layer, _ATTN_ATTRS)
        raw_mlp = _find_child(layer, _MLP_ATTRS)
        attn_mod = getattr(layer, "post_attention_layernorm", None) if is_sandwich else raw_attn
        post_ffn = getattr(layer, "post_feedforward_layernorm", None)
        mlp_mod = (
            post_ffn
            if (is_sandwich and post_ffn is not None and isinstance(post_ffn, nn.Module))
            else raw_mlp
        )

        if attn_site < n_sites and (hot_reload or sidecar.site_active(attn_site)):
            if attn_mod is None:
                if sidecar.site_active(attn_site):
                    raise RuntimeError(
                        f"[beryl-trtllm] Could not resolve attention submodule for active site {attn_site} "
                        f"on {type(layer).__name__}."
                    )
            else:
                if (
                    tp_size > 1
                    and attn_mod is raw_attn
                    and raw_attn is not None
                    and _sublayer_defers_tp_allreduce(raw_attn)
                ):
                    raise RuntimeError(
                        f"[beryl-trtllm] Refused to hook {type(layer).__name__} site {attn_site}: "
                        "attention sublayer sets reduce_results=False under TP > 1."
                    )
                handles.append(attn_mod.register_forward_hook(_make_hook(attn_site)))

        if mlp_site < n_sites and (hot_reload or sidecar.site_active(mlp_site)):
            if mlp_mod is None:
                if sidecar.site_active(mlp_site):
                    raise RuntimeError(
                        f"[beryl-trtllm] Could not resolve MLP/MoE submodule for active site {mlp_site} "
                        f"on {type(layer).__name__}."
                    )
            else:
                if (
                    tp_size > 1
                    and mlp_mod is raw_mlp
                    and raw_mlp is not None
                    and _sublayer_defers_tp_allreduce(raw_mlp)
                ):
                    raise RuntimeError(
                        f"[beryl-trtllm] Refused to hook {type(layer).__name__} site {mlp_site}: "
                        "MLP/MoE sublayer sets reduce_results=False under TP > 1."
                    )
                handles.append(mlp_mod.register_forward_hook(_make_hook(mlp_site)))

    if any(sidecar.active_sites) and len(handles) == 0:
        raise RuntimeError(
            f"[beryl-trtllm] Attached 0 hooks on {type(model).__name__} despite active artifact sites."
        )

    model._beryl_trtllm_hooks_attached = True
    model._beryl_trtllm_hook_handles = handles
    return handles


def cache_salt_to_int(salt: str) -> int:
    """Deterministically hash a canonical Beryl cache salt into a non-zero 63-bit integer ID."""
    digest = hashlib.sha256(salt.encode("utf-8")).digest()
    val = int(struct.unpack("<Q", digest[:8])[0] & 0x7FFFFFFFFFFFFFFF)
    return val if val != 0 else 1


def stamp_trtllm_cache_salt(
    request_or_params: Any = None,
    *,
    gate: int,
    bga_path: str | None = None,
    digest: str | None = None,
    stage_sensitive: bool | None = None,
    has_lowrank: bool | None = None,
    existing_salt: str | None = None,
    tokenizer: Any = None,
    prompt_token_ids: Sequence[int] | None = None,
    provenance: str = PROVENANCE_UNKNOWN,
    spec: str | int | None = None,
) -> tuple[str, int, int]:
    """Compute and optionally stamp canonical KV Prefix-Cache isolation salt for TensorRT-LLM.

    Matches vLLM and SGLang salt semantics 100%:
    - `gate == 0` or probe-only (`digest is None` and not `has_lowrank`): `__beryl_gate:{0|1}__`.
    - Stage-invariant `StageMask.ALL` without `BRL1`: `__beryl_gate:1:<digest>:tk0__` (full sharing).
    - Stage-sensitive or `BRL1`: freezes `:tk<K>` (`K >= 1` for `BRL1`) and `:ph<prompt_hash>`.

    Returns `(salt_str, frozen_tail_k, cache_salt_id_int)`.
    """
    if digest is None and stage_sensitive is None and has_lowrank is None:
        meta_digest, meta_st, meta_lr = _load_bundle_meta(bga_path)
        digest = meta_digest
        stage_sensitive = meta_st
        has_lowrank = meta_lr
    else:
        stage_sensitive = bool(stage_sensitive) if stage_sensitive is not None else False
        has_lowrank = bool(has_lowrank) if has_lowrank is not None else False

    if existing_salt is None and request_or_params is not None:
        if isinstance(request_or_params, dict):
            raw_s = request_or_params.get("cache_salt")
            existing_salt = raw_s if isinstance(raw_s, str) else None
        else:
            raw_s = getattr(request_or_params, "cache_salt", None)
            existing_salt = raw_s if isinstance(raw_s, str) else None

    eff_digest = digest or ("brl100000000" if has_lowrank else None)
    if int(gate) == 0 or not eff_digest:
        salt = compose_cache_salt(gate, digest=None, existing_salt=existing_salt)
        tail_k = 0
    elif not stage_sensitive and not has_lowrank:
        salt = compose_cache_salt(
            gate,
            digest=eff_digest,
            existing_salt=existing_salt,
            prefill_tail_tokens=0,
            prompt_hash=None,
        )
        tail_k = 0
    else:
        tail_k = resolve_prefill_tail_tokens(
            tokenizer,
            prompt_token_ids=prompt_token_ids,
            spec=spec,
            provenance=provenance,
        )
        if has_lowrank and tail_k < 1:
            tail_k = 1
        p_hash = (
            compute_prompt_identity_hash(prompt_token_ids)
            if (tail_k > 0 and prompt_token_ids is not None)
            else None
        )
        salt = compose_cache_salt(
            gate,
            digest=eff_digest,
            existing_salt=existing_salt,
            prefill_tail_tokens=tail_k,
            prompt_hash=p_hash,
        )

    salt_id = cache_salt_to_int(salt)
    if request_or_params is not None:
        if isinstance(request_or_params, dict):
            request_or_params["cache_salt"] = salt
            request_or_params["cache_salt_id"] = salt_id
        else:
            if hasattr(request_or_params, "cache_salt"):
                try:
                    request_or_params.cache_salt = salt
                except Exception:
                    pass
            if hasattr(request_or_params, "cache_salt_id"):
                try:
                    request_or_params.cache_salt_id = salt_id
                except Exception:
                    pass
    return salt, tail_k, salt_id


def build_trtllm_token_gates(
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
) -> list[int]:
    """Build per-token `TokenGate` bitmasks for a TensorRT-LLM continuous-batching step."""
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
            tok_gates.extend([0] * max(0, n_sched))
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
        for j in range(max(0, n_sched)):
            pos = n_comp + j
            if pos < n_prompt:
                if tail_k == 0 or pos < boundary:
                    tok_gates.append(pre_flag)
                elif think_end_id is not None and seq_ids is not None and pos < len(seq_ids):
                    in_th_p = infer_in_think_reverse(seq_ids[: pos + 1], (), think_start_id, think_end_id)
                    tok_gates.append(think_flag if in_th_p else ans_flag)
                else:
                    tok_gates.append(ans_flag)
            elif think_end_id is not None and seq_ids is not None and pos < len(seq_ids):
                in_th_p = infer_in_think_reverse(seq_ids[: pos + 1], (), think_start_id, think_end_id)
                tok_gates.append(think_flag if in_th_p else ans_flag)
            else:
                tok_gates.append(gen_flag)
    return tok_gates


def build_trtllm_lowrank_rows(
    req_ids: Sequence[str],
    num_scheduled_tokens: Mapping[str, int] | Sequence[int],
    num_prompt_tokens: Sequence[int],
    num_computed_tokens: Sequence[int],
    *,
    req_gates: Mapping[str, int] | None = None,
    default_gate: int = 1,
) -> tuple[list[str | None], list[bool]]:
    """Build `(row_req_ids, row_is_prompt_boundary)` for TensorRT-LLM continuous-batching `BRL1`."""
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


def apply_bop_to_trtllm_logits(
    sidecar: BGARuntimeSidecar,
    logits: Any,
    req_ids: Sequence[str],
    *,
    think_end_id: int,
    in_think_flags: Sequence[bool] | None = None,
    req_gates: Mapping[str, int] | Sequence[int] | None = None,
    default_gate: int = 1,
    score_row_indices: Sequence[int] | None = None,
    sample_valid_flags: Sequence[bool] | None = None,
) -> Any:
    """Apply per-request `BOP1` soft `</think>` logit nudging to TensorRT-LLM batch logits."""
    if sidecar is None or sidecar.bop is None or not sidecar.enabled:
        return logits
    if not req_ids or getattr(logits, "ndim", 0) != 2 or int(logits.shape[0]) != len(req_ids):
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
                str(rid),
                float(scores[s_row]),
                in_think=bool(in_think_flags[idx]),
            )
        )
    return sidecar.bop.apply_logit_bias(logits, biases, int(think_end_id))


def finish_trtllm_request(req_id: str, sidecar: BGARuntimeSidecar | None = None) -> None:
    """Release per-request gate, tail-K, BOP1 tracker, and BRL1 route latch entries."""
    rid = str(req_id)
    _STATE["req_gate_by_id"].pop(rid, None)
    _STATE["req_tail_k_by_id"].pop(rid, None)
    if sidecar is not None:
        sidecar.finish_request(rid)
    for sc_item in list(_STATE["sidecars"].values()):
        if sc_item is not None and sc_item is not sidecar:
            sc_item.finish_request(rid)


def _req_id_of(req: Any, fallback_idx: int | None = None) -> str | None:
    for attr in ("request_id", "py_request_id", "req_id", "rid"):
        val = getattr(req, attr, None)
        if val is not None:
            return str(val)
    return str(fallback_idx) if fallback_idx is not None else None


def _req_is_finished(req: Any) -> bool:
    for attr in ("is_finished", "is_generation_complete_state", "is_context_finished_and_done"):
        val = getattr(req, attr, None)
        if callable(val):
            try:
                if bool(val()):
                    return True
            except Exception:
                pass
        elif bool(val):
            return True
    state = getattr(req, "state", None)
    if state is not None and "COMPLETE" in str(state).upper():
        return True
    return False


_BERYL_SALT_ID_MAGIC = 0xBE47
_BERYL_SALT_ID_LOW_MASK = (1 << 40) - 1


def encode_beryl_cache_salt_id(cache_salt: str, base_hash: int) -> int:
    """Bit-pack `(gate, tail_k)` into TensorRT-LLM's 64-bit `cache_salt_id` for multi-process IPC.

    Layout for Beryl-composed salts (`"__beryl_gate:" in cache_salt`):
      - bits [63:48] = 0xBE47 (magic tag)
      - bit  [47]    = gate (0 or 1)
      - bits [46:40] = prefill_tail_tokens (0..126, or 127 when unspecified)
      - bits [39:0]  = low 40 bits of TensorRT-LLM's upstream hash (1.1T distinct KV buckets)

    Plain non-Beryl salts avoid the `0xBE47` top-16-bit prefix so decoding never false-positives.
    """
    raw = int(base_hash) & ((1 << 64) - 1)
    if isinstance(cache_salt, str) and "__beryl_gate:" in cache_salt:
        gate = parse_cache_salt_gate(cache_salt, default_gate=0)
        tk = parse_cache_salt_tail_tokens(cache_salt)
        tk_bits = 127 if tk is None else min(126, max(0, int(tk)))
        return (
            (_BERYL_SALT_ID_MAGIC << 48)
            | ((1 if gate else 0) << 47)
            | (tk_bits << 40)
            | (raw & _BERYL_SALT_ID_LOW_MASK)
        )
    if (raw >> 48) == _BERYL_SALT_ID_MAGIC:
        raw ^= 1 << 48
    return raw


def decode_beryl_cache_salt_id(salt_id: Any) -> tuple[int, int | None] | None:
    """Decode `(gate, tail_k)` from a Beryl-tagged 64-bit TensorRT-LLM `cache_salt_id`."""
    if not isinstance(salt_id, int) or isinstance(salt_id, bool) or salt_id < 0:
        return None
    if (salt_id >> 48) != _BERYL_SALT_ID_MAGIC:
        return None
    gate = (salt_id >> 47) & 1
    tk_bits = (salt_id >> 40) & 0x7F
    tail_k = None if tk_bits == 127 else int(tk_bits)
    return int(gate), tail_k


def _req_is_dummy(req: Any) -> bool:
    for attr in ("is_dummy", "is_dummy_request"):
        val = getattr(req, attr, None)
        if callable(val):
            try:
                if bool(val()):
                    return True
            except Exception:
                pass
        elif bool(val):
            return True
    return False


def _req_gate_from_obj(req: Any, rid: str, default_gate: int) -> tuple[int, bool]:
    """Return `(gate, is_explicit)` preferring authoritative per-request fields over fallback cache.

    Checking authoritative fields (`beryl_gate`, `cache_salt`, `cache_salt_id`) before the
    process-local `_STATE["req_gate_by_id"]` fallback prevents TensorRT-LLM's warmup/profiling
    dummy requests (which reuse low integer `request_id` values like `0..16` with no salt)
    from poisoning subsequent real HTTP requests.
    """
    raw_g = getattr(req, "beryl_gate", None)
    if raw_g is not None:
        return (1 if int(raw_g) != 0 else 0), True
    sp = getattr(req, "sampling_params", None)
    if sp is not None:
        sp_g = getattr(sp, "beryl_gate", None)
        if sp_g is not None:
            return (1 if int(sp_g) != 0 else 0), True
    salt = getattr(req, "cache_salt", None)
    if isinstance(salt, str):
        return parse_cache_salt_gate(salt, default_gate=default_gate), True
    decoded = decode_beryl_cache_salt_id(getattr(req, "cache_salt_id", None))
    if decoded is not None:
        return int(decoded[0]), True
    if rid in _STATE["req_gate_by_id"]:
        return int(_STATE["req_gate_by_id"][rid]), False
    return int(default_gate), False


def _req_tokens_of(req: Any) -> list[int] | None:
    get_toks = getattr(req, "get_tokens", None)
    if callable(get_toks):
        try:
            toks = get_toks(0)
            if isinstance(toks, (list, tuple)):
                return [int(t) for t in toks]
        except Exception:
            pass
    p_ids = getattr(req, "prompt_tokens", None) or getattr(req, "input_token_ids", None)
    o_ids = getattr(req, "output_token_ids", None) or getattr(req, "output_ids", None)
    d_ids = getattr(req, "py_draft_tokens", None) or getattr(req, "draft_tokens", None)
    if p_ids is not None:
        seq = [int(t) for t in p_ids]
        if o_ids:
            seq.extend(int(t) for t in o_ids)
        if d_ids:
            seq.extend(int(t) for t in d_ids)
        return seq
    return None


def _extract_scheduled_batch_meta(
    scheduled_requests: Any,
    *,
    default_gate: int,
    fallback_tk: int,
    think_start_id: int | None,
    think_end_id: int | None,
) -> dict[str, Any]:
    ctx_reqs = list(getattr(scheduled_requests, "context_requests", None) or ())
    if not ctx_reqs:
        chunking = list(getattr(scheduled_requests, "context_requests_chunking", None) or ())
        last_ch = list(getattr(scheduled_requests, "context_requests_last_chunk", None) or ())
        if chunking or last_ch:
            ctx_reqs = chunking + last_ch
    gen_reqs = list(getattr(scheduled_requests, "generation_requests", None) or ())
    if not ctx_reqs and not gen_reqs:
        generic = getattr(scheduled_requests, "requests", None)
        if generic:
            for r in generic:
                if bool(getattr(r, "is_context_init_state", False)):
                    ctx_reqs.append(r)
                else:
                    gen_reqs.append(r)

    ordered: list[tuple[Any, bool]] = [(r, True) for r in ctx_reqs] + [(r, False) for r in gen_reqs]
    req_ids: list[str] = []
    num_sched: list[int] = []
    num_prompt: list[int] = []
    num_comp: list[int] = []
    tail_ks: list[int] = []
    in_think: list[bool] = []
    token_seqs: list[Sequence[int] | None] = []
    score_rows: list[int] = []
    sample_valid: list[bool] = []
    req_gates: dict[str, int] = {}

    cum = 0
    for idx, (req, is_ctx) in enumerate(ordered):
        rid = _req_id_of(req, idx)
        assert rid is not None
        is_dummy = _req_is_dummy(req)
        gate, has_explicit_gate = _req_gate_from_obj(req, rid, default_gate)
        if is_dummy:
            gate = 0
        elif has_explicit_gate:
            _STATE["req_gate_by_id"][rid] = gate
        req_gates[rid] = gate

        frozen_k = parse_cache_salt_tail_tokens(getattr(req, "cache_salt", None))
        if frozen_k is None:
            decoded_salt = decode_beryl_cache_salt_id(getattr(req, "cache_salt_id", None))
            if decoded_salt is not None and decoded_salt[1] is not None:
                frozen_k = int(decoded_salt[1])
        if frozen_k is not None and not is_dummy:
            _STATE["req_tail_k_by_id"][rid] = int(frozen_k)
        tail_k = (
            int(frozen_k)
            if frozen_k is not None
            else int(_STATE["req_tail_k_by_id"].get(rid, fallback_tk))
        )

        seq = _req_tokens_of(req)
        p_len = getattr(req, "orig_prompt_len", None)
        if p_len is None:
            p_len = getattr(req, "py_orig_prompt_len", None)
        if p_len is None:
            p_len = getattr(req, "prompt_len", None)
        if p_len is None:
            p_len = getattr(req, "input_token_len", None)
        if p_len is None:
            p_toks = getattr(req, "prompt_tokens", None) or getattr(req, "input_token_ids", None)
            p_len = len(p_toks) if p_toks is not None else (len(seq) if seq is not None else 1)
        p_len = max(1, int(p_len))

        if is_ctx:
            c_pos = getattr(req, "context_current_position", None)
            if c_pos is None:
                c_pos = getattr(req, "num_computed_tokens", 0)
            c_pos = max(0, int(c_pos or 0))
            n_s = getattr(req, "num_scheduled_tokens", None)
            if n_s is None:
                n_s = getattr(req, "context_chunk_size", None)
            if n_s is None:
                n_s = getattr(req, "context_remaining_length", None)
            if n_s is None:
                n_s = max(1, p_len - c_pos)
            n_s = max(1, int(n_s))
            is_last_chunk = getattr(req, "is_last_context_chunk", None)
            if callable(is_last_chunk):
                s_valid = bool(is_last_chunk())
            elif is_last_chunk is not None:
                s_valid = bool(is_last_chunk)
            else:
                s_valid = (c_pos + n_s) >= p_len
        else:
            draft = getattr(req, "py_draft_tokens", None) or getattr(req, "draft_tokens", None) or ()
            n_s = getattr(req, "num_scheduled_tokens", None)
            if n_s is None:
                n_s = 1 + len(draft)
            n_s = max(1, int(n_s))
            c_pos = getattr(req, "num_computed_tokens", None)
            if c_pos is None:
                max_beam = getattr(req, "max_beam_num_tokens", None)
                if isinstance(max_beam, int) and max_beam > 0:
                    c_pos = max(p_len, max_beam - 1)
                elif seq is not None:
                    c_pos = max(p_len, len(seq) - n_s)
                else:
                    c_pos = p_len
            c_pos = max(p_len, int(c_pos))
            s_valid = True

        in_th = False
        if think_end_id is not None and seq is not None:
            prompt_part = seq[:p_len]
            out_part = seq[p_len:]
            in_th = infer_in_think_reverse(prompt_part, out_part, think_start_id, think_end_id)

        cum += n_s
        req_ids.append(rid)
        num_sched.append(n_s)
        num_prompt.append(p_len)
        num_comp.append(c_pos)
        tail_ks.append(tail_k)
        in_think.append(in_th)
        token_seqs.append(seq)
        score_rows.append(cum - 1)
        sample_valid.append(False if is_dummy else s_valid)

    return {
        "req_ids": req_ids,
        "num_sched": num_sched,
        "num_prompt": num_prompt,
        "num_comp": num_comp,
        "tail_ks": tail_ks,
        "in_think": in_think,
        "token_seqs": token_seqs,
        "score_rows": score_rows,
        "sample_valid": sample_valid,
        "req_gates": req_gates,
        "total_tokens": cum,
        "ordered_reqs": [r for r, _ in ordered],
    }


def sync_trtllm_request_lifecycle(
    scheduled_requests: Any,
    sidecar: BGARuntimeSidecar | None = None,
    *,
    finished_req_ids: Sequence[str] | None = None,
    default_gate: int | None = None,
) -> None:
    """Idempotently clean up completed or aborted TensorRT-LLM requests across sidecars."""
    _ = default_gate
    to_finish: set[str] = set()
    if finished_req_ids:
        for rid in finished_req_ids:
            to_finish.add(str(rid))
    if scheduled_requests is not None:
        for attr in ("finished_req_ids", "finished_request_ids"):
            for rid in getattr(scheduled_requests, attr, None) or ():
                to_finish.add(str(rid))
        for req in getattr(scheduled_requests, "finished_requests", None) or ():
            rid = _req_id_of(req)
            if rid is not None:
                to_finish.add(rid)
        for attr in ("context_requests", "generation_requests", "requests"):
            for req in getattr(scheduled_requests, attr, None) or ():
                if _req_is_finished(req):
                    rid = _req_id_of(req)
                    if rid is not None:
                        to_finish.add(rid)
    for rid in to_finish:
        finish_trtllm_request(rid, sidecar)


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


class BerylTRTLLMAsgiMiddleware:
    """Fail-closed ASGI middleware for TensorRT-LLM's OpenAI FastAPI server.

    Implements the unified Beryl HTTP protocol (`beryl.http_gate.resolve_http_gate`):
    - Accepts `X-Beryl-Gate` header or top-level JSON `beryl_gate` (0 or 1),
    - Rejects conflicts, duplicates, booleans, or disallowed fields with HTTP 400,
    - Strips `beryl_gate` before replaying JSON body to downstream routes,
    - Delegates subsequent `receive()` calls to the real ASGI transport so streaming
      responses and real client disconnect detection stay intact.
    """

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
        state_dict = scope.setdefault("state", {})
        if isinstance(state_dict, dict):
            state_dict["beryl_gate"] = gate
            state_dict["beryl_provenance"] = prov

        tok = _CURRENT_REQ_GATE.set(gate)
        tok_prov = _CURRENT_REQ_PROVENANCE.set(prov)
        try:
            return await self.app(scope, _replay_receive, send)
        finally:
            _CURRENT_REQ_PROVENANCE.reset(tok_prov)
            _CURRENT_REQ_GATE.reset(tok)


def _infer_engine_device(engine: Any) -> Any:
    model_obj = getattr(engine, "model", None)
    if torch is not None and model_obj is not None and hasattr(model_obj, "parameters"):
        try:
            first = next(model_obj.parameters(), None)
            if isinstance(first, torch.Tensor):
                return first.device
        except Exception:
            pass
    raw_dev = getattr(engine, "device", None)
    if raw_dev is not None:
        return raw_dev
    if torch is not None and torch.cuda.is_available():
        return torch.device("cuda", torch.cuda.current_device())
    return "cpu"


def _resolve_engine_think_ids(engine: Any) -> tuple[int | None, int | None]:
    tok = getattr(engine, "tokenizer", None)
    if tok is None:
        tok = _STATE.get("engine_tokenizer")
    t_start, t_end = resolve_think_token_ids(tok)
    if t_end is not None:
        return t_start, t_end
    cached = _STATE.get("resolved_think_ids")
    if cached is not None:
        return cached

    candidates: list[str] = []
    llm_args = getattr(engine, "llm_args", None)
    if llm_args is not None:
        for attr in ("postprocess_tokenizer_dir", "tokenizer", "model"):
            val = getattr(llm_args, attr, None)
            if isinstance(val, (str, Path)) and str(val).strip():
                candidates.append(str(val).strip())
    m_name = _infer_model_name(engine)
    if m_name and m_name != type(engine).__name__:
        candidates.append(m_name)
    for attr in ("checkpoint_dir", "model_path"):
        cand = getattr(engine, attr, None)
        if isinstance(cand, (str, Path)) and str(cand).strip():
            candidates.append(str(cand).strip())

    for cand in dict.fromkeys(candidates):
        try:
            from transformers import AutoTokenizer  # type: ignore[import-untyped]

            loaded = AutoTokenizer.from_pretrained(cand, local_files_only=True)
            _STATE["engine_tokenizer"] = loaded
            res = resolve_think_token_ids(loaded)
            _STATE["resolved_think_ids"] = res
            return res
        except Exception:
            continue
    _STATE["resolved_think_ids"] = (t_start, t_end)
    return t_start, t_end


def _ensure_engine_attached(engine: Any) -> BGARuntimeSidecar | None:
    if not env_bga_configured():
        if env_per_request():
            raise RuntimeError(
                "[beryl-trtllm] BERYL_PER_REQUEST=1 requires BERYL_BGA_PATH or BERYL_BGA_MAP."
            )
        return None
    model_obj = getattr(engine, "model", None)
    if model_obj is None:
        return None
    _assert_trtllm_supported_parallelism(engine)
    path = resolve_bga_path_for_model(
        model_obj,
        model_name=_infer_model_name(engine),
        fail_closed=env_per_request(),
    )
    if not path:
        return None
    _STATE["active_bga_path"] = str(path)
    dev = _infer_engine_device(engine)
    sc = get_or_create_sidecar(dev, bga_path=path)
    if sc is not None and not getattr(model_obj, "_beryl_trtllm_hooks_attached", False):
        handles = attach_beryl_to_trtllm_model(
            model_obj,
            sc,
            use_custom_op=True,
            mapping=_extract_mapping(engine),
        )
        ver_str = f"v{sc.table.version}" if sc.table is not None else "probe_only"
        print(
            f"[beryl-trtllm] Attached {len(handles)} active hooks on {dev} "
            f"({ver_str}, bop={int(sc.has_bop)}, brl={int(sc.has_lowrank)}, "
            f"digest={sc.residual_digest or 'none'}, per_req={env_per_request()})",
            flush=True,
        )
    return sc


def _extract_logits_from_outputs(outputs: Any) -> Any:
    if torch is None or outputs is None:
        return None
    if isinstance(outputs, torch.Tensor):
        return outputs
    if isinstance(outputs, Mapping):
        cand = outputs.get("logits")
        if isinstance(cand, torch.Tensor):
            return cand
    cand = getattr(outputs, "logits", None)
    if isinstance(cand, torch.Tensor):
        return cand
    return None


def _patch_model_engine(mod: Any) -> None:
    if "model_engine" in _STATE["hooked_targets"] or not _verify_contract(mod, "model_engine"):
        return
    cls = mod.PyTorchModelEngine
    orig_init = getattr(cls, "__init__", None)
    orig_load = getattr(cls, "_load_model", None)
    orig_pub_load = getattr(cls, "load_model", None)
    orig_forward = cls.forward

    if callable(orig_load) and not getattr(orig_load, "_beryl_wrapped", False):
        def _wrapped_load_model(self, *args, **kwargs):
            res = orig_load(self, *args, **kwargs)
            if (env_bga_configured() or env_per_request()) and getattr(self, "model", None) is not None:
                _ensure_engine_attached(self)
            return res

        _wrapped_load_model._beryl_wrapped = True
        cls._load_model = _wrapped_load_model

    if callable(orig_pub_load) and not getattr(orig_pub_load, "_beryl_wrapped", False):
        def _wrapped_pub_load(self, *args, **kwargs):
            res = orig_pub_load(self, *args, **kwargs)
            if (env_bga_configured() or env_per_request()) and getattr(self, "model", None) is not None:
                _ensure_engine_attached(self)
            return res

        _wrapped_pub_load._beryl_wrapped = True
        cls.load_model = _wrapped_pub_load

    if callable(orig_init) and not getattr(orig_init, "_beryl_wrapped", False):
        def _wrapped_init(self, *args, **kwargs):
            orig_init(self, *args, **kwargs)
            if (env_bga_configured() or env_per_request()) and getattr(self, "model", None) is not None:
                _ensure_engine_attached(self)

        _wrapped_init._beryl_wrapped = True
        cls.__init__ = _wrapped_init

    def _wrapped_forward(self, scheduled_requests, *args, **kwargs):
        sc = _ensure_engine_attached(self) if (env_bga_configured() or env_per_request()) else None
        batch_meta: dict[str, Any] | None = None
        t_start: int | None = None
        t_end: int | None = None

        if sc is not None:
            maybe_reload_sidecar(sc)
            def_gate = env_default_gate()
            explicit_env_k = parse_prefill_tail_spec(os.environ.get("BERYL_PREFILL_TAIL_TOKENS"))
            fallback_tk = int(explicit_env_k) if explicit_env_k is not None else (1 if sc.has_lowrank else 0)
            if sc.is_stage_sensitive or sc.has_bop:
                t_start, t_end = _resolve_engine_think_ids(self)
            batch_meta = _extract_scheduled_batch_meta(
                scheduled_requests,
                default_gate=def_gate,
                fallback_tk=fallback_tk,
                think_start_id=t_start,
                think_end_id=t_end,
            )
            req_ids = batch_meta["req_ids"]
            if req_ids:
                tok_gates = build_trtllm_token_gates(
                    req_ids,
                    batch_meta["num_sched"],
                    batch_meta["num_prompt"],
                    batch_meta["num_comp"],
                    req_gates=batch_meta["req_gates"],
                    default_gate=def_gate,
                    prefill_tail_tokens=batch_meta["tail_ks"],
                    in_think_flags=batch_meta["in_think"] if t_end is not None else None,
                    req_token_ids=batch_meta["token_seqs"] if t_end is not None else None,
                    think_start_id=t_start,
                    think_end_id=t_end,
                )
                total_tok = max(batch_meta["total_tokens"], len(tok_gates))
                if sc.bop is not None:
                    sc.bop.validate_capacity(total_tok)
                pad_to = max(total_tok, 512) if total_tok <= 512 else total_tok
                sc.update_token_gate(tok_gates, total_rows=pad_to)
                if sc.has_lowrank:
                    brl_rids, brl_bnds = build_trtllm_lowrank_rows(
                        req_ids,
                        batch_meta["num_sched"],
                        batch_meta["num_prompt"],
                        batch_meta["num_comp"],
                        req_gates=batch_meta["req_gates"],
                        default_gate=def_gate,
                    )
                    sc.configure_lowrank_batch(brl_rids, brl_bnds, total_rows=pad_to)

        outputs = orig_forward(self, scheduled_requests, *args, **kwargs)

        if sc is not None:
            logits = _extract_logits_from_outputs(outputs)
            if (
                sc.bop is not None
                and sc.enabled
                and logits is not None
                and logits.ndim == 2
                and batch_meta is not None
                and batch_meta["req_ids"]
            ):
                if t_end is None:
                    _, t_end = _resolve_engine_think_ids(self)
                if t_end is not None:
                    all_ids = batch_meta["req_ids"]
                    s_valid = batch_meta["sample_valid"]
                    if int(logits.shape[0]) == len(all_ids):
                        apply_bop_to_trtllm_logits(
                            sc,
                            logits,
                            all_ids,
                            think_end_id=t_end,
                            in_think_flags=batch_meta["in_think"],
                            req_gates=batch_meta["req_gates"],
                            default_gate=env_default_gate(),
                            score_row_indices=batch_meta["score_rows"],
                            sample_valid_flags=s_valid,
                        )
                    else:
                        valid_idx = [i for i, ok in enumerate(s_valid) if ok]
                        if int(logits.shape[0]) == len(valid_idx) and valid_idx:
                            apply_bop_to_trtllm_logits(
                                sc,
                                logits,
                                [all_ids[i] for i in valid_idx],
                                think_end_id=t_end,
                                in_think_flags=[batch_meta["in_think"][i] for i in valid_idx],
                                req_gates=batch_meta["req_gates"],
                                default_gate=env_default_gate(),
                                score_row_indices=[batch_meta["score_rows"][i] for i in valid_idx],
                                sample_valid_flags=[True] * len(valid_idx),
                            )

            sync_trtllm_request_lifecycle(scheduled_requests, sc)
        return outputs

    cls.forward = _wrapped_forward
    _STATE["hooked_targets"].add("model_engine")
    _STATE["patched_mods"].add("model_engine")


def _supports_cache_salt_kwarg(fn: Callable[..., Any]) -> bool:
    """Inspect `generate_async` signature to confirm top-level `cache_salt` keyword support."""
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    param = sig.parameters.get("cache_salt")
    if param is not None and param.kind in (
        inspect.Parameter.POSITIONAL_OR_KEYWORD,
        inspect.Parameter.KEYWORD_ONLY,
    ):
        return True
    return any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())


class _BerylRequestOutputProxy:
    """Async iterator/awaitable proxy ensuring `finish_trtllm_request` runs on completion or cancel."""

    def __init__(self, inner: Any, *, req_id: str | None, gate: int, tail_k: int) -> None:
        self._inner = inner
        self._req_id = req_id
        self._gate = gate
        self._tail_k = tail_k
        self._cleaned = False
        if req_id is not None:
            _STATE["req_gate_by_id"][req_id] = gate
            _STATE["req_tail_k_by_id"][req_id] = tail_k

    def _capture_id(self, obj: Any) -> None:
        if self._req_id is not None:
            return
        rid = _req_id_of(obj)
        if rid is not None:
            self._req_id = rid
            _STATE["req_gate_by_id"][rid] = self._gate
            _STATE["req_tail_k_by_id"][rid] = self._tail_k

    def _cleanup_once(self) -> None:
        if self._cleaned:
            return
        self._cleaned = True
        self._capture_id(self._inner)
        if self._req_id is not None:
            finish_trtllm_request(self._req_id)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    def abort(self, *args: Any, **kwargs: Any) -> Any:
        try:
            abort_fn = getattr(self._inner, "abort", None)
            if callable(abort_fn):
                return abort_fn(*args, **kwargs)
            return None
        finally:
            self._cleanup_once()

    async def aclose(self) -> None:
        try:
            close_fn = getattr(self._inner, "aclose", None)
            if callable(close_fn):
                await close_fn()
        finally:
            self._cleanup_once()

    def __aiter__(self):
        async def _gen():
            try:
                async for item in self._inner:
                    self._capture_id(item)
                    yield item
            finally:
                self._cleanup_once()

        return _gen()

    def __await__(self):
        async def _wait():
            try:
                res = await self._inner
                self._capture_id(res)
                return res
            finally:
                self._cleanup_once()

        return _wait().__await__()


def _wrap_llm_generate_async(gen_obj: Any) -> bool:
    orig_gen = getattr(gen_obj, "generate_async", None)
    if not callable(orig_gen):
        return False
    if getattr(orig_gen, "_beryl_wrapped", False):
        return True

    supports_salt_kw = _supports_cache_salt_kwarg(orig_gen)
    try:
        orig_sig = inspect.signature(orig_gen)
    except (TypeError, ValueError):
        orig_sig = None

    def _wrapped_generate_async(*args, **kwargs):
        ctx_gate = _CURRENT_REQ_GATE.get()
        prov = _CURRENT_REQ_PROVENANCE.get()
        gate = env_default_gate() if ctx_gate is None else int(ctx_gate)
        tok = getattr(gen_obj, "tokenizer", None)
        if tok is None:
            tok = _STATE.get("engine_tokenizer")
        if tok is not None and _STATE["engine_tokenizer"] is None:
            _STATE["engine_tokenizer"] = tok

        inputs = args[0] if args else kwargs.get("inputs")
        sampling_params = kwargs.get("sampling_params")
        if sampling_params is None and orig_sig is not None:
            try:
                bound = orig_sig.bind_partial(*args, **kwargs)
                inputs = bound.arguments.get("inputs", inputs)
                sampling_params = bound.arguments.get("sampling_params")
            except TypeError:
                pass

        p_ids: Sequence[int] | None = None
        if isinstance(inputs, (list, tuple)) and inputs and isinstance(inputs[0], int):
            p_ids = inputs
        elif isinstance(inputs, Mapping):
            raw_ids = inputs.get("prompt_token_ids")
            if isinstance(raw_ids, (list, tuple)):
                p_ids = raw_ids

        digest, st_sens, has_lr = _load_bundle_meta()
        needs_kv_isolation = env_per_request() or bool(digest) or bool(has_lr)
        tail_k = 0

        if needs_kv_isolation:
            if not supports_salt_kw:
                raise RuntimeError(
                    "[beryl-trtllm] Upstream generate_async does not accept a top-level 'cache_salt' "
                    "keyword argument required for fail-closed KV/Prefix-Cache isolation."
                )
            existing_kw = kwargs.get("cache_salt")
            existing = existing_kw if isinstance(existing_kw, str) else None
            salt, tail_k, _ = stamp_trtllm_cache_salt(
                sampling_params,
                gate=gate,
                digest=digest,
                stage_sensitive=st_sens,
                has_lowrank=has_lr,
                existing_salt=existing,
                tokenizer=tok,
                prompt_token_ids=p_ids,
                provenance=prov,
            )
            kwargs["cache_salt"] = salt
        elif supports_salt_kw and env_bga_configured():
            existing_kw = kwargs.get("cache_salt")
            existing = existing_kw if isinstance(existing_kw, str) else None
            salt, tail_k, _ = stamp_trtllm_cache_salt(
                sampling_params,
                gate=gate,
                digest=digest,
                stage_sensitive=st_sens,
                has_lowrank=has_lr,
                existing_salt=existing,
                tokenizer=tok,
                prompt_token_ids=p_ids,
                provenance=prov,
            )
            kwargs["cache_salt"] = salt

        result = orig_gen(*args, **kwargs)
        req_id = _req_id_of(result)
        is_async_result = hasattr(result, "__aiter__") or hasattr(result, "__await__")
        if is_async_result:
            return _BerylRequestOutputProxy(result, req_id=req_id, gate=gate, tail_k=tail_k)
        if req_id is not None:
            _STATE["req_gate_by_id"][req_id] = gate
            _STATE["req_tail_k_by_id"][req_id] = tail_k
        return result

    _wrapped_generate_async._beryl_wrapped = True
    try:
        gen_obj.generate_async = _wrapped_generate_async
    except Exception:
        return False
    return True


def _patch_openai_server(mod: Any) -> None:
    if "openai_server" in _STATE["hooked_targets"] or not _verify_contract(mod, "openai_server"):
        return
    cls = mod.OpenAIServer
    orig_init = getattr(cls, "__init__", None)
    if not callable(orig_init):
        _record_drift("openai_server", missing_required=("OpenAIServer.__init__",))
        return

    if not getattr(orig_init, "_beryl_wrapped", False):
        def _wrapped_init(self, *args, **kwargs):
            orig_init(self, *args, **kwargs)
            app = getattr(self, "app", None)
            app_hooked = False
            if app is not None and hasattr(app, "add_middleware"):
                if not getattr(app, "_beryl_mw", False):
                    was_built = getattr(app, "middleware_stack", None) is not None
                    if was_built:
                        app.middleware_stack = None
                    app.add_middleware(BerylTRTLLMAsgiMiddleware)
                    if was_built and callable(getattr(app, "build_middleware_stack", None)):
                        app.middleware_stack = app.build_middleware_stack()
                    app._beryl_mw = True
                app_hooked = True

            # Support both newer TRT-LLM (`self.generator`) and v0.21 (`self.llm`).
            gen_hooked = False
            for attr_name in ("generator", "llm"):
                cand = getattr(self, attr_name, None)
                if cand is not None and callable(getattr(cand, "generate_async", None)):
                    if _wrap_llm_generate_async(cand):
                        gen_hooked = True
                        break

            if app_hooked and gen_hooked:
                _STATE["patched_mods"].add("openai_server")
            else:
                missing: list[str] = []
                if not app_hooked:
                    missing.append("OpenAIServer.app.add_middleware")
                if not gen_hooked:
                    missing.append("OpenAIServer.(generator|llm).generate_async")
                _record_drift("openai_server", missing_required=missing)

        _wrapped_init._beryl_wrapped = True
        cls.__init__ = _wrapped_init

    _STATE["hooked_targets"].add("openai_server")


def _cleanup_confirmed_finished_args(args: Sequence[Any], kwargs: Mapping[str, Any]) -> None:
    """Clean up only requests explicitly confirmed as finished; never evict suspended requests."""
    for obj in list(args) + list(kwargs.values()):
        if obj is None or isinstance(obj, (str, bytes, int, float, bool)):
            continue
        if isinstance(obj, (list, tuple, set)):
            for item in obj:
                if _req_is_finished(item):
                    rid = _req_id_of(item)
                    if rid is not None:
                        finish_trtllm_request(rid)
        else:
            sync_trtllm_request_lifecycle(obj)


def _patch_py_executor(mod: Any) -> None:
    """Optional lifecycle hook on `PyExecutor` cleanup/response paths for finished requests."""
    if "py_executor" in _STATE["hooked_targets"] or not _verify_contract(mod, "py_executor"):
        return
    cls = mod.PyExecutor
    hooked_any = False

    for meth_name in ("_cleanup_requests", "_finish_requests"):
        orig = getattr(cls, meth_name, None)
        if callable(orig) and not getattr(orig, "_beryl_wrapped", False):
            def _make_explicit_cleanup(fn: Callable[..., Any]):
                def _wrapped(self, *args, **kwargs):
                    try:
                        return fn(self, *args, **kwargs)
                    finally:
                        for obj in list(args) + list(kwargs.values()):
                            if isinstance(obj, (list, tuple, set)):
                                for item in obj:
                                    if isinstance(item, (int, str)):
                                        finish_trtllm_request(str(item))
                                    elif _req_is_finished(item):
                                        rid = _req_id_of(item)
                                        if rid is not None:
                                            finish_trtllm_request(rid)
                            elif obj is not None:
                                sync_trtllm_request_lifecycle(obj)

                _wrapped._beryl_wrapped = True
                return _wrapped

            setattr(cls, meth_name, _make_explicit_cleanup(orig))
            hooked_any = True

    orig_handle = getattr(cls, "_handle_responses", None)
    if callable(orig_handle) and not getattr(orig_handle, "_beryl_wrapped", False):
        def _wrapped_handle_responses(self, *args, **kwargs):
            ret = orig_handle(self, *args, **kwargs)
            _cleanup_confirmed_finished_args(args, kwargs)
            return ret

        _wrapped_handle_responses._beryl_wrapped = True
        cls._handle_responses = _wrapped_handle_responses
        hooked_any = True

    _STATE["hooked_targets"].add("py_executor")
    if hooked_any:
        _STATE["patched_mods"].add("py_executor")


def _patch_cache_salt_id_module(mod: Any) -> None:
    """Wrap `get_cache_salt_id` so Beryl gate & tail_k survive multi-process RPC/MPI IPC."""
    orig_fn = getattr(mod, "get_cache_salt_id", None)
    if not callable(orig_fn) or getattr(orig_fn, "_beryl_wrapped", False):
        return

    def _wrapped_get_cache_salt_id(cache_salt: str) -> int:
        return encode_beryl_cache_salt_id(cache_salt, orig_fn(cache_salt))

    _wrapped_get_cache_salt_id._beryl_wrapped = True  # type: ignore[attr-defined]
    mod.get_cache_salt_id = _wrapped_get_cache_salt_id


_TARGET_PATCHERS: dict[str, Callable[[Any], None]] = {
    "tensorrt_llm._torch.pyexecutor.model_engine": _patch_model_engine,
    "tensorrt_llm.serve.openai_server": _patch_openai_server,
    "tensorrt_llm._torch.pyexecutor.py_executor": _patch_py_executor,
    "tensorrt_llm.inputs.utils": _patch_cache_salt_id_module,
    "tensorrt_llm.llmapi.llm": _patch_cache_salt_id_module,
}


class _BerylTRTLLMFinder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname: str, path: Any, target: Any = None):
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

            def _exec_and_patch(module: Any) -> None:
                orig_exec(module)
                patcher(module)

            spec.loader.exec_module = _exec_and_patch
        return spec


class _BerylTRTLLMFailClosedFinder(importlib.abc.MetaPathFinder):
    """Startup blocker armed when `.pth` autoload hits a fail-closed configuration error.

    Because CPython catches and prints exceptions raised inside `.pth` lines during `site`
    initialization, this finder ensures any subsequent `import tensorrt_llm` immediately
    aborts with the original configuration error rather than starting unsteered.
    """

    def __init__(self, exc: Exception) -> None:
        self._exc = exc

    def find_spec(self, fullname: str, path: Any, target: Any = None):
        if fullname == "tensorrt_llm" or fullname.startswith("tensorrt_llm."):
            raise RuntimeError(
                f"[beryl-trtllm] Fail-closed startup block on import '{fullname}': {self._exc}"
            ) from self._exc
        return None


def _validate_startup_env() -> bool:
    """Validate `BERYL_BGA_PATH` / `BERYL_BGA_MAP` fail-closed before installing hooks."""
    path_str = env_bga_path()
    map_str = env_bga_map()
    per_req = env_per_request()

    if not path_str and not map_str:
        if per_req:
            raise RuntimeError(
                "[beryl-trtllm] BERYL_PER_REQUEST=1 requires BERYL_BGA_PATH or BERYL_BGA_MAP."
            )
        return False

    if path_str:
        try:
            bundle = load_bundle(path_str, require_stateless=True)
        except Exception as exc:
            raise RuntimeError(f"[beryl-trtllm] Failed to load BERYL_BGA_PATH {path_str}: {exc}") from exc
        resolved_p = str(Path(path_str).expanduser())
        _STATE["digest_by_path"][resolved_p] = bundle.residual_digest
        _STATE["meta_by_path"][resolved_p] = (bundle.is_stage_sensitive, bundle.has_lowrank)

    if map_str:
        try:
            mapping = parse_bga_map(map_str)
        except Exception as exc:
            raise RuntimeError(f"[beryl-trtllm] Invalid BERYL_BGA_MAP: {exc}") from exc
        if not mapping and not path_str:
            if per_req:
                raise RuntimeError("[beryl-trtllm] BERYL_BGA_MAP resolved to an empty mapping.")
            return False
        for pat, cand in mapping.items():
            cp = Path(cand).expanduser()
            if cp.is_file():
                try:
                    b = load_bundle(cp, require_stateless=True)
                except Exception as exc:
                    raise RuntimeError(
                        f"[beryl-trtllm] Invalid BERYL_BGA_MAP artifact for {pat!r} ({cp}): {exc}"
                    ) from exc
                _STATE["digest_by_path"][str(cp)] = b.residual_digest
                _STATE["meta_by_path"][str(cp)] = (b.is_stage_sensitive, b.has_lowrank)
            elif per_req:
                raise RuntimeError(
                    f"[beryl-trtllm] BERYL_BGA_MAP artifact for {pat!r} not found: {cp}"
                )

    parse_prefill_tail_spec(os.environ.get("BERYL_PREFILL_TAIL_TOKENS"))
    return True


def install_trtllm_hooks(*, force: bool = False) -> bool:
    """Register lazy `sys.meta_path` Beryl hooks for TensorRT-LLM PyTorch backend.

    Returns `False` silently with zero overhead when neither `BERYL_BGA_PATH` nor `BERYL_BGA_MAP`
    is set (unless `BERYL_PER_REQUEST=1`, which fails closed).
    """
    if _STATE["installed"] and not force:
        return True
    if not _validate_startup_env():
        return False

    sys.meta_path[:] = [
        f for f in sys.meta_path if not isinstance(f, _BerylTRTLLMFailClosedFinder)
    ]
    _STATE["startup_error"] = None

    for mod_name, patcher in _TARGET_PATCHERS.items():
        if mod_name in sys.modules:
            patcher(sys.modules[mod_name])

    if not any(isinstance(f, _BerylTRTLLMFinder) for f in sys.meta_path):
        sys.meta_path.insert(0, _BerylTRTLLMFinder())

    _STATE["installed"] = True
    return True


def install_trtllm_hooks_from_pth() -> bool:
    """Entry point invoked by `beryl_trtllm_autoload.pth` and `sitecustomize.py`.

    Arms a fail-closed `sys.meta_path` blocker for `tensorrt_llm.*` whenever startup validation
    fails so invalid configurations cannot silently boot past CPython's `.pth` exception handler.
    """
    try:
        return install_trtllm_hooks()
    except Exception as exc:
        _STATE["startup_error"] = str(exc)
        sys.meta_path[:] = [
            f for f in sys.meta_path if not isinstance(f, _BerylTRTLLMFailClosedFinder)
        ]
        sys.meta_path.insert(0, _BerylTRTLLMFailClosedFinder(exc))
        print(f"[beryl-trtllm] fail-closed startup blocker armed: {exc}", file=sys.stderr, flush=True)
        return False
