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
    from beryl.format import TokenGate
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
    from beryl_triton.bop_sidecar import resolve_think_token_ids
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
    from beryl.format import TokenGate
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
    from beryl_triton.bop_sidecar import resolve_think_token_ids
    from beryl_triton.sidecar import BGARuntimeSidecar, _canonical_device

_TRUE_STRS = frozenset({"1", "true", "yes", "on"})
_PER_REQ_MODES = frozenset({"per_request", "per-request", "request"})
_GENERATION_SUFFIXES = ("/chat/completions", "/completions", "/messages", "/responses")

_ATTN_ATTRS = ("self_attn", "linear_attn", "attn", "mixer", "attention")
_MLP_ATTRS = ("mlp", "feed_forward", "block_sparse_moe", "ffn")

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
    "digest_by_path": {},    # path_str -> residual_digest | None
    "telemetry_started": False,
    "req_gate_by_id": {},    # req_id -> 0 | 1
    "req_tail_k_by_id": {},  # req_id -> int
    "patched_runner": False,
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


def current_residual_digest(bga_path: str | None = None) -> str | None:
    """Return cached 12-hex residual-only digest for the active Beryl artifact (None for probe-only)."""
    path = bga_path if bga_path is not None else env_bga_path()
    if not path:
        return None
    if path in _STATE["digest_by_path"]:
        return _STATE["digest_by_path"][path]
    for sc in _STATE["sidecars"].values():
        if sc.path == path:
            _STATE["digest_by_path"][path] = sc.residual_digest
            return sc.residual_digest
    try:
        bundle = load_bundle(path, require_stateless=True)
        _STATE["digest_by_path"][path] = bundle.residual_digest
        return bundle.residual_digest
    except Exception:
        return None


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
    """Return or lazily initialize the persistent device-resident BGA/BOP sidecar."""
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
        _STATE["digest_by_path"][path] = sc.residual_digest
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

    Covers both residual `.bga` sites and read-only `.bop` observation sites seamlessly.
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
    n_sites = sidecar.n_sites
    for layer_idx, layer in enumerate(layers):
        attn_site = 2 * layer_idx
        mlp_site = 2 * layer_idx + 1
        attn_mod = _find_child(layer, _ATTN_ATTRS)
        mlp_mod = _find_child(layer, _MLP_ATTRS)

        if attn_mod is not None and attn_site < n_sites and sidecar.site_active(attn_site):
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

        if mlp_mod is not None and mlp_site < n_sites and sidecar.site_active(mlp_site):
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


def _infer_in_think_from_ids(
    token_ids: Sequence[int],
    think_start_id: int | None,
    think_end_id: int,
) -> bool:
    if think_start_id is not None:
        last_start = -1
        last_end = -1
        for pos, tok in enumerate(token_ids):
            if tok == think_start_id:
                last_start = pos
            elif tok == think_end_id:
                last_end = pos
        return last_start > last_end
    return think_end_id not in token_ids


def _resolve_vllm_in_think_flags(
    input_batch: Any,
    req_ids: Sequence[str],
    think_start_id: int | None,
    think_end_id: int,
) -> list[bool]:
    """Infer per-request `<think>` active state from vLLM's `input_batch` (fail-closed False)."""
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
        out_ids: list[int] | None = None
        prompt_tail: list[int] = []
        if tok_cpu is not None and n_prompt_arr is not None:
            r_idx = idx_map[rid] if isinstance(idx_map, Mapping) and rid in idx_map else idx
            try:
                p_len = int(n_prompt_arr[r_idx])
                if p_len > 0:
                    p_row = tok_cpu[r_idx, max(0, p_len - 16) : p_len]
                    prompt_tail = p_row.tolist() if hasattr(p_row, "tolist") else [int(t) for t in p_row]
            except Exception:
                prompt_tail = []

        if isinstance(req_out_map, Mapping) and rid in req_out_map:
            cand = req_out_map[rid]
            if isinstance(cand, (list, tuple)):
                out_ids = [int(t) for t in cand]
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
                    row = tok_cpu[r_idx, p_len:t_len]
                    out_ids = row.tolist() if hasattr(row, "tolist") else [int(t) for t in row]
                elif t_len == p_len:
                    out_ids = []
            except Exception:
                out_ids = None

        if out_ids is None:
            flags.append(False)
        else:
            flags.append(_infer_in_think_from_ids(prompt_tail + out_ids, think_start_id, think_end_id))
    return flags


def apply_bop_to_logits(
    sidecar: BGARuntimeSidecar,
    logits: torch.Tensor,
    req_ids: Sequence[str],
    *,
    think_end_id: int,
    in_think_flags: Sequence[bool] | None = None,
) -> torch.Tensor:
    """Apply per-request `.bop` soft `</think>` logit nudging to batch logits (`0-ULP` when 0).

    Fails closed (0-ULP bypass) whenever `logits.shape[0] != len(req_ids)` (such as
    multi-row speculative verification batches without per-branch alignment) or when
    `in_think_flags` is omitted.
    """
    if sidecar.bop is None or not sidecar.enabled:
        return logits
    if not req_ids or logits.ndim != 2 or int(logits.shape[0]) != len(req_ids):
        return logits
    if in_think_flags is None or len(in_think_flags) != len(req_ids):
        return logits
    scores = sidecar.bop.last_scores(len(req_ids))
    if scores.size < len(req_ids):
        return logits
    biases = [
        sidecar.bop.step_request(
            rid,
            float(scores[idx]),
            in_think=bool(in_think_flags[idx]),
        )
        for idx, rid in enumerate(req_ids)
    ]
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
) -> list[int]:
    """Build per-token ``TokenGate`` bitmasks for a vLLM v1 continuous-batching step.

    Stage rules (matching SGLang & Basalt BGX3 semantics):
      - Request disabled (``gate == 0``): ``0`` (strict 0-ULP bypass).
      - Prompt context token (``pos < num_prompt - tail_k``): ``ENABLE | IN_PREFILL``.
      - Trailing semantic boundary tokens (``num_prompt - tail_k <= pos < num_prompt``): ``ENABLE | IN_ANSWER``.
      - Decode / verification token (``pos >= num_prompt``): ``ENABLE | IN_ANSWER``.
    """
    tok_gates: list[int] = []
    pre_flag = int(TokenGate.ENABLE | TokenGate.IN_PREFILL)
    ans_flag = int(TokenGate.ENABLE | TokenGate.IN_ANSWER)
    default_tail_k = (
        int(prefill_tail_tokens)
        if isinstance(prefill_tail_tokens, int)
        else resolve_prefill_tail_tokens(None)
    )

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

        if isinstance(prefill_tail_tokens, Mapping):
            tail_k = int(prefill_tail_tokens.get(rid, default_tail_k))
        elif isinstance(prefill_tail_tokens, Sequence) and not isinstance(prefill_tail_tokens, (str, bytes)):
            tail_k = int(prefill_tail_tokens[idx])
        else:
            tail_k = default_tail_k
        tail_k = max(0, tail_k)

        n_prompt = int(num_prompt_tokens[idx])
        n_comp = int(num_computed_tokens[idx])
        boundary = max(0, n_prompt - tail_k)
        for j in range(n_sched):
            pos = n_comp + j
            if pos < n_prompt and (tail_k == 0 or pos < boundary):
                tok_gates.append(pre_flag)
            else:
                tok_gates.append(ans_flag)
    return tok_gates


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
            return {"type": "http.disconnect"}

        prov = PROVENANCE_CHAT_TEMPLATE if path.endswith("/chat/completions") else PROVENANCE_UNKNOWN
        tok = _CURRENT_REQ_GATE.set(gate)
        tok_prov = _CURRENT_REQ_PROVENANCE.set(prov)
        try:
            return await self.app(scope, _replay_receive, send)
        finally:
            _CURRENT_REQ_PROVENANCE.reset(tok_prov)
            _CURRENT_REQ_GATE.reset(tok)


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
                ver_str = f"v{sc.table.version}" if sc.table is not None else "probe_only"
                print(
                    f"[beryl-vllm] Attached {len(handles)} active hooks on {self.device} "
                    f"({ver_str}, bop={int(sc.has_bop)}, digest={sc.residual_digest or 'none'}, "
                    f"per_req={env_per_request()})",
                    flush=True,
                )
        return res

    def _wrapped_prepare_inputs(self, scheduler_output, num_scheduled_tokens, *args, **kwargs):
        path = env_bga_path()
        if path:
            sc = _STATE["sidecars"].get(str(_canonical_device(self.device)))
            if sc is not None:
                def_gate = env_default_gate()
                explicit_env_k = parse_prefill_tail_spec(os.environ.get("BERYL_PREFILL_TAIL_TOKENS"))
                fallback_tk = int(explicit_env_k) if explicit_env_k is not None else 0
                for req_data in getattr(scheduler_output, "scheduled_new_reqs", []) or []:
                    rid = getattr(req_data, "req_id", None)
                    if rid is not None:
                        _STATE["req_gate_by_id"][rid] = _parse_gate_from_request_data(req_data, def_gate)
                        frozen_k = parse_cache_salt_tail_tokens(getattr(req_data, "cache_salt", None))
                        _STATE["req_tail_k_by_id"][rid] = (
                            int(frozen_k) if frozen_k is not None else fallback_tk
                        )
                for rid in getattr(scheduler_output, "finished_req_ids", []) or []:
                    _STATE["req_gate_by_id"].pop(rid, None)
                    _STATE["req_tail_k_by_id"].pop(rid, None)
                    if sc.bop is not None:
                        sc.bop.finish_request(str(rid))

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
                            tk_list = [
                                int(_STATE["req_tail_k_by_id"].get(r, fallback_tk)) for r in active_ids
                            ]
                            tok_gates = build_vllm_token_gates(
                                active_ids,
                                num_sched_map,
                                p_list,
                                c_list,
                                req_gates=_STATE["req_gate_by_id"],
                                default_gate=def_gate,
                                prefill_tail_tokens=tk_list,
                            )
                            total_tok = int(getattr(scheduler_output, "total_num_scheduled_tokens", len(tok_gates)))
                            pad_to = max(total_tok, len(tok_gates))
                            if pad_to <= 512:
                                pad_to = max(pad_to, 512)
                            sc.update_token_gate(tok_gates, total_rows=pad_to)
        return orig_prepare_inputs(self, scheduler_output, num_scheduled_tokens, *args, **kwargs)

    # Optional BOP1 logits nudge hook on GPUModelRunner.sampler when BOP probe is active.
    orig_sample = getattr(GPUModelRunner, "_sample", None)
    if callable(orig_sample):
        def _wrapped_sample(self, logits, *args, **kwargs):
            sc = _STATE["sidecars"].get(str(_canonical_device(self.device)))
            if sc is not None and sc.bop is not None and isinstance(logits, torch.Tensor) and logits.ndim == 2:
                t_start, t_end = resolve_think_token_ids(getattr(self, "tokenizer", None))
                ib = getattr(self, "input_batch", None)
                req_ids = [str(r) for r in getattr(ib, "req_ids", [])] if ib is not None else []
                if t_end is not None and req_ids and int(logits.shape[0]) == len(req_ids):
                    in_think_flags = _resolve_vllm_in_think_flags(ib, req_ids, t_start, t_end)
                    apply_bop_to_logits(
                        sc,
                        logits,
                        req_ids,
                        think_end_id=t_end,
                        in_think_flags=in_think_flags,
                    )
            return orig_sample(self, logits, *args, **kwargs)

        GPUModelRunner._sample = _wrapped_sample

    GPUModelRunner.load_model = _wrapped_load_model
    GPUModelRunner._prepare_inputs = _wrapped_prepare_inputs
    _STATE["patched_runner"] = True
    return True


def _patch_prefix_cache_salt() -> bool:
    """Stamp content-hashed `cache_salt` for per-request and prompt-tail KV isolation."""
    if _STATE["patched_processor"] or not (env_per_request() or bool(current_residual_digest())):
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
        digest = current_residual_digest()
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
        if int(gate) == 0 or not digest:
            salt = compose_cache_salt(gate, digest=None, existing_salt=existing_salt)
        else:
            tail_k = resolve_prefill_tail_tokens(
                tok_obj, prompt_token_ids=p_ids, provenance=prov
            )
            p_hash = compute_prompt_identity_hash(p_ids) if (tail_k > 0 and p_ids is not None) else None
            salt = compose_cache_salt(
                gate,
                digest=digest,
                existing_salt=existing_salt,
                prefill_tail_tokens=tail_k,
                prompt_hash=p_hash,
            )
        if hasattr(res, "cache_salt"):
            res.cache_salt = salt
        return res

    InputProcessor.process_inputs = _wrapped_process_inputs
    _STATE["patched_processor"] = True
    return True


def _patch_api_server() -> bool:
    """Attach fail-closed HTTP gate middleware to vLLM's OpenAI FastAPI app when available."""
    if _STATE["patched_api_server"] or not env_per_request():
        return False
    try:
        import vllm.entrypoints.openai.api_server as api_srv
    except Exception:
        return False
    orig_build_app = getattr(api_srv, "build_app", None)
    if callable(orig_build_app) and not getattr(orig_build_app, "_beryl_wrapped", False):
        def _wrapped_build_app(*args, **kwargs):
            app = orig_build_app(*args, **kwargs)
            if app is not None and hasattr(app, "add_middleware") and not getattr(app, "_beryl_mw", False):
                app.add_middleware(BerylVLLMAsgiMiddleware)
                app._beryl_mw = True
            return app

        _wrapped_build_app._beryl_wrapped = True
        api_srv.build_app = _wrapped_build_app
        _STATE["patched_api_server"] = True
        return True
    return False


def register() -> None:
    """Official ``vllm.general_plugins`` entry point (idempotent)."""
    if _STATE["registered"]:
        return
    if not env_bga_path():
        return
    parse_prefill_tail_spec(os.environ.get("BERYL_PREFILL_TAIL_TOKENS"))
    _STATE["registered"] = True
    _ensure_custom_op_registered()
    _patch_gpu_model_runner()
    _patch_prefix_cache_salt()
    _patch_api_server()
