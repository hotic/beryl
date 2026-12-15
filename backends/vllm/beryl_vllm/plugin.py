"""Out-of-tree vLLM v1 plugin for Beryl BGA v1-v3 (BGX3) runtime-gated steering.

Integration requires ZERO modification to vLLM source files:
  - Auto-discovered via the official ``vllm.general_plugins`` entry point
    (``beryl = "beryl_vllm:register"``) whenever ``BERYL_BGA_PATH`` is set.
  - Registers ``torch.ops.beryl.apply_site`` via ``torch.library.custom_op`` (with
    ``register_fake``) so ``torch.compile`` / Inductor and vLLM Piecewise/Full CUDA
    Graphs execute Beryl's fixed-address Triton ``BGX3`` kernel with zero graph breaks.
  - Hooks ``GPUModelRunner.load_model`` to attach per-layer Attention (site ``2*l``)
    and MLP/FFN (site ``2*l + 1``) post-AllReduce, pre-residual-add hooks across
    Llama, Qwen2/3/3.5, Gemma, DeepSeek, Mistral, and Mixtral architectures.
  - Hooks ``GPUModelRunner.execute_model`` to compute exact per-token ``TokenGate``
    bitmasks (``ENABLE | IN_PREFILL`` vs ``ENABLE | IN_ANSWER`` + per-request 0/1
    toggle) and update ``sidecar.token_gate_mask`` in-place before CUDA Graph replay.
  - Stamps ``cache_salt`` (``__beryl_gate:{0|1}__``) for Prefix-Caching isolation
    when ``BERYL_PER_REQUEST=1``.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import socket
import sys
import threading
from typing import Any, Mapping, Sequence

import torch
import torch.nn as nn

# Ensure monorepo `beryl` and `beryl_triton` packages are importable even without editable install.
_THIS = Path(__file__).resolve()
_REPO_ROOT = _THIS.parents[3]
for _rel in ("python", "backends/triton"):
    _cand = _REPO_ROOT / _rel
    if _cand.is_dir() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))

from beryl.format import TokenGate  # noqa: E402
from beryl_triton.sidecar import BGARuntimeSidecar, _canonical_device  # noqa: E402


CACHE_SALT_GATE0 = "__beryl_gate:0__"
CACHE_SALT_GATE1 = "__beryl_gate:1__"
_TRUE_STRS = frozenset({"1", "true", "yes", "on"})
_PER_REQ_MODES = frozenset({"per_request", "per-request", "request"})

_ATTN_ATTRS = ("self_attn", "linear_attn", "attn", "mixer", "attention")
_MLP_ATTRS = ("mlp", "feed_forward", "block_sparse_moe", "ffn")

_STATE: dict[str, Any] = {
    "registered": False,
    "custom_op_registered": False,
    "sidecars": {},  # canonical device str -> BGARuntimeSidecar
    "telemetry_started": False,
    "req_gate_by_id": {},  # req_id -> 0 | 1
    "patched_runner": False,
    "patched_processor": False,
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
    per_request_gate: bool | None = None,
) -> BGARuntimeSidecar | None:
    """Return or lazily initialize the persistent device-resident BGA sidecar."""
    path = bga_path if bga_path is not None else env_bga_path()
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
        )
        _STATE["sidecars"][key] = sc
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

    # Generic fallback: find the longest nn.ModuleList whose elements have an attn/mlp child.
    best: list[nn.Module] = []
    for _, mod in model.named_modules():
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


def attach_beryl_to_model(
    model: nn.Module,
    sidecar: BGARuntimeSidecar,
    *,
    use_custom_op: bool = True,
) -> list[Any]:
    """Attach zero-fork Attention (``2*l``) and MLP (``2*l+1``) hooks to ``model``.

    Works identically in eager mode, ``torch.compile`` (via ``torch.ops.beryl.apply_site``),
    and vLLM Piecewise/Full CUDA Graph capture. Returns the list of hook handles.
    """
    if getattr(model, "_beryl_hooks_attached", False):
        return list(getattr(model, "_beryl_hook_handles", []))

    layers = discover_decoder_layers(model)
    if not layers:
        raise RuntimeError(f"[beryl-vllm] Could not discover decoder layers on {type(model).__name__}")

    _STATE["sidecars"][str(_canonical_device(sidecar.device))] = sidecar
    if use_custom_op:
        _ensure_custom_op_registered()

    handles: list[Any] = []
    n_sites = 2 * sidecar.table.n_layers
    active_sites = sidecar.table.active_sites
    for layer_idx, layer in enumerate(layers):
        attn_site = 2 * layer_idx
        mlp_site = 2 * layer_idx + 1
        attn_mod = _find_child(layer, _ATTN_ATTRS)
        mlp_mod = _find_child(layer, _MLP_ATTRS)

        if attn_mod is not None and attn_site < n_sites and active_sites[attn_site]:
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

            handles.append(attn_mod.register_forward_hook(_make_hook(attn_site)))

        if mlp_mod is not None and mlp_site < n_sites and active_sites[mlp_site]:
            def _make_mlp_hook(site_id: int):
                def _hook(_mod: nn.Module, _inp: Any, out: Any) -> Any:
                    h = _extract_hidden_tensor(out)
                    if h is not None and h.ndim >= 2 and h.shape[0] > 0:
                        if use_custom_op:
                            torch.ops.beryl.apply_site(h, site_id)
                        else:
                            sidecar.apply_site(h, site_id)
                    return out
                return _hook

            handles.append(mlp_mod.register_forward_hook(_make_mlp_hook(mlp_site)))

    model._beryl_hooks_attached = True  # type: ignore[attr-defined]
    model._beryl_hook_handles = handles  # type: ignore[attr-defined]
    return handles


def _parse_gate_from_request_data(req_data: Any, default_gate: int) -> int:
    sp = getattr(req_data, "sampling_params", None)
    extra = getattr(sp, "extra_args", None) if sp is not None else None
    if isinstance(extra, dict) and "beryl_gate" in extra:
        return 1 if int(extra["beryl_gate"]) != 0 else 0
    salt = getattr(req_data, "cache_salt", None)
    if isinstance(salt, str):
        if salt == CACHE_SALT_GATE1:
            return 1
        if salt == CACHE_SALT_GATE0:
            return 0
    return default_gate


def build_vllm_token_gates(
    req_ids: Sequence[str],
    num_scheduled_tokens: Mapping[str, int] | Sequence[int],
    num_prompt_tokens: Sequence[int],
    num_computed_tokens: Sequence[int],
    *,
    req_gates: Mapping[str, int] | None = None,
    default_gate: int = 1,
) -> list[int]:
    """Build per-token ``TokenGate`` bitmasks for a vLLM v1 continuous-batching step.

    Stage rules (matching SGLang & Basalt BGX3 semantics):
      - Request disabled (``gate == 0``): ``0`` (strict 0-ULP bypass).
      - Prompt context token (``pos < num_prompt - 1``): ``ENABLE | IN_PREFILL``.
      - Final prompt decision token (``pos == num_prompt - 1``): ``ENABLE | IN_ANSWER``.
      - Decode / verification token (``pos >= num_prompt``): ``ENABLE | IN_ANSWER``.
    """
    tok_gates: list[int] = []
    pre_flag = int(TokenGate.ENABLE | TokenGate.IN_PREFILL)
    ans_flag = int(TokenGate.ENABLE | TokenGate.IN_ANSWER)

    for idx, rid in enumerate(req_ids):
        n_sched = (
            int(num_scheduled_tokens[rid])
            if isinstance(num_scheduled_tokens, dict)
            else int(num_scheduled_tokens[idx])
        )
        gate = int(req_gates.get(rid, default_gate)) if req_gates is not None else int(default_gate)
        if gate == 0:
            tok_gates.extend([0] * n_sched)
            continue

        n_prompt = int(num_prompt_tokens[idx])
        n_comp = int(num_computed_tokens[idx])
        for j in range(n_sched):
            pos = n_comp + j
            if pos < n_prompt - 1:
                tok_gates.append(pre_flag)
            else:
                tok_gates.append(ans_flag)
    return tok_gates


def _patch_gpu_model_runner() -> bool:
    if _STATE["patched_runner"]:
        return True
    try:
        from vllm.v1.worker.gpu_model_runner import GPUModelRunner
    except Exception:
        return False

    orig_load_model = GPUModelRunner.load_model
    orig_prepare_inputs = GPUModelRunner._prepare_inputs

    def _wrapped_load_model(self, *args, **kwargs):
        res = orig_load_model(self, *args, **kwargs)
        path = env_bga_path()
        if path and getattr(self, "model", None) is not None:
            sc = get_or_create_sidecar(self.device, bga_path=path)
            if sc is not None:
                handles = attach_beryl_to_model(self.model, sc, use_custom_op=True)
                print(
                    f"[beryl-vllm] Attached {len(handles)} active BGA hooks on {self.device} "
                    f"(v{sc.table.version}, per_req={env_per_request()})",
                    flush=True,
                )
        return res

    def _wrapped_prepare_inputs(self, scheduler_output, num_scheduled_tokens, *args, **kwargs):
        # Runs right after `_update_states(scheduler_output)` and right before `_model_forward` /
        # CUDA Graph replay, so `self.input_batch` reflects the exact active requests and positions.
        path = env_bga_path()
        if path:
            sc = _STATE["sidecars"].get(str(_canonical_device(self.device)))
            if sc is not None:
                def_gate = env_default_gate()
                for req_data in getattr(scheduler_output, "scheduled_new_reqs", []) or []:
                    rid = getattr(req_data, "req_id", None)
                    if rid is not None:
                        _STATE["req_gate_by_id"][rid] = _parse_gate_from_request_data(req_data, def_gate)
                for rid in getattr(scheduler_output, "finished_req_ids", []) or []:
                    _STATE["req_gate_by_id"].pop(rid, None)

                ib = getattr(self, "input_batch", None)
                req_ids = list(getattr(ib, "req_ids", [])) if ib is not None else []
                num_sched_map = getattr(scheduler_output, "num_scheduled_tokens", {}) or {}
                if req_ids and num_sched_map:
                    n_prompt_arr = getattr(ib, "num_prompt_tokens", None)
                    n_comp_arr = getattr(ib, "num_computed_tokens_cpu", None)
                    if n_prompt_arr is not None and n_comp_arr is not None:
                        active_ids = [r for r in req_ids if r in num_sched_map]
                        if active_ids:
                            idx_map = getattr(ib, "req_id_to_index", {})
                            p_list = [int(n_prompt_arr[idx_map[r]]) for r in active_ids]
                            c_list = [int(n_comp_arr[idx_map[r]]) for r in active_ids]
                            tok_gates = build_vllm_token_gates(
                                active_ids,
                                num_sched_map,
                                p_list,
                                c_list,
                                req_gates=_STATE["req_gate_by_id"],
                                default_gate=def_gate,
                            )
                            total_tok = int(getattr(scheduler_output, "total_num_scheduled_tokens", len(tok_gates)))
                            # Pad zero-tail conservatively for CUDA Graph padded batch sizes.
                            pad_to = max(total_tok, len(tok_gates))
                            if pad_to <= 512:
                                pad_to = max(pad_to, 512)
                            sc.update_token_gate(tok_gates, total_rows=pad_to)
        return orig_prepare_inputs(self, scheduler_output, num_scheduled_tokens, *args, **kwargs)

    GPUModelRunner.load_model = _wrapped_load_model
    GPUModelRunner._prepare_inputs = _wrapped_prepare_inputs
    _STATE["patched_runner"] = True
    return True


def _patch_prefix_cache_salt() -> bool:
    """Stamp `cache_salt` for per-request KV isolation when BERYL_PER_REQUEST=1."""
    if _STATE["patched_processor"] or not env_per_request():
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
        gate = env_default_gate()
        if isinstance(extra, dict) and "beryl_gate" in extra:
            gate = 1 if int(extra["beryl_gate"]) != 0 else 0
        salt = CACHE_SALT_GATE1 if gate else CACHE_SALT_GATE0
        if isinstance(prompt, dict) and "cache_salt" not in prompt:
            prompt = dict(prompt)
            prompt["cache_salt"] = salt
        return orig_process(self, request_id, prompt, params, *args, **kwargs)

    InputProcessor.process_inputs = _wrapped_process_inputs
    _STATE["patched_processor"] = True
    return True


def register() -> None:
    """Official ``vllm.general_plugins`` entry point (idempotent)."""
    if _STATE["registered"]:
        return
    if not env_bga_path():
        return
    _STATE["registered"] = True
    _ensure_custom_op_registered()
    _patch_gpu_model_runner()
    _patch_prefix_cache_salt()
