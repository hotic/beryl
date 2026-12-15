"""SGLang per-request 0/1 BGA soft-gate and RadixCache isolation hook.

Features:
- Zero-fork integration via `sys.meta_path` import hook (`sitecustomize.py`).
- Strict fail-closed startup validation when per-request mode is enabled.
- Pure ASGI middleware stripping control fields before FastAPI/Pydantic parsing
  and enforcing dual-signal validation (single-value HTTP header + strict int JSON key).
- Native RadixCache / HybridCache prefix isolation via `TokenizerManager.generate_request`
  forcing `obj.cache_salt = "__beryl_gate:{0|1}__"`.
- CUDA Graph safety: fixed-address `token_gate_mask` updated in-place before replay
  with automatic padding-tail zeroing.
- TP > 1 layer-boundary interception supporting AllReduce-before-BGA placement.
"""

from __future__ import annotations

import contextlib
import contextvars
import importlib
import importlib.abc
import importlib.util
import json
import os
from pathlib import Path
import socket
import struct
import sys
import threading
from typing import Any, Callable, Sequence

import torch

from beryl.format import BGA_VALID_MAGICS, TokenGate
from beryl_triton.sidecar import BGARuntimeSidecar, _canonical_device

DEFAULT_HEADER_NAME = "x-beryl-gate"
DEFAULT_BODY_FIELD = "beryl_gate"
CACHE_SALT_PREFIX = "__beryl_gate:"
CACHE_SALT_GATE0 = "__beryl_gate:0__"
CACHE_SALT_GATE1 = "__beryl_gate:1__"

_GENERATION_PATHS = frozenset({
    "/v1/chat/completions",
    "/v1/completions",
    "/generate",
    "/v1/responses",
    "/v1/messages",
})
_MIXED_FIELDS_LOWER = frozenset({
    "vllm_xargs",
    "cache_salt",
    "bga2",
    "bga3",
    "x-beryl-gate",
})
_TRUE_STRS = frozenset({"1", "true", "yes", "on"})
_PER_REQ_MODES = frozenset({"per_request", "per-request", "request"})
_MISSING = object()

_CURRENT_REQ_GATE: contextvars.ContextVar[int | None] = contextvars.ContextVar(
    "beryl_sglang_gate", default=None
)

_STATE: dict[str, Any] = {
    "installed": False,
    "sidecars": {},        # device_str -> BGARuntimeSidecar
    "patched_mods": set(),
    "active_fb": None,
    "telemetry_started": False,
    "capture_buf": {},     # site_id -> numpy float32 [N]
}


def _env_lower(name: str) -> str:
    return os.environ.get(name, "").strip().lower()


def env_bga_path() -> str:
    return os.environ.get("BERYL_BGA_PATH", "").strip()


def env_per_request() -> bool:
    if _env_lower("BERYL_PER_REQUEST") in _TRUE_STRS:
        return True
    if _env_lower("BERYL_MODE") in _PER_REQ_MODES:
        return True
    return False


def env_default_gate() -> int:
    raw = _env_lower("BERYL_DEFAULT_GATE")
    if raw in ("0", "false", "off", "no", "stock"):
        return 0
    if raw in ("1", "true", "on", "yes", "beryl"):
        return 1
    return 0 if env_per_request() else 1


def env_trace_batch() -> bool:
    return _env_lower("BERYL_TRACE_BATCH") in _TRUE_STRS


def env_tp_sync_mode() -> str:
    return _env_lower("BERYL_TP_SYNC") or "rank0_coeff"


def env_header_name() -> str:
    return _env_lower("BERYL_GATE_HEADER") or DEFAULT_HEADER_NAME


def env_body_field() -> str:
    return os.environ.get("BERYL_GATE_FIELD", "").strip() or DEFAULT_BODY_FIELD


def env_telemetry_sock() -> str:
    return os.environ.get("BERYL_TELEMETRY_SOCK", "").strip()


def env_capture_dir() -> str:
    return os.environ.get("BERYL_CAPTURE_DIR", "").strip()


def _maybe_capture_last_token(hidden_states: torch.Tensor, site: int, forward_batch: Any) -> None:
    """Capture last prefill token hidden state per site when BERYL_CAPTURE_DIR is set."""
    if not env_capture_dir():
        return
    if hidden_states.ndim < 2 or hidden_states.shape[0] == 0:
        return
    if hidden_states.is_cuda and torch.cuda.is_current_stream_capturing():
        return
    fwd_mode = getattr(forward_batch, "forward_mode", None)
    if fwd_mode is None or not hasattr(fwd_mode, "is_extend") or not fwd_mode.is_extend():
        return
    _STATE["capture_buf"][int(site)] = hidden_states[-1].detach().to(torch.float32).cpu().numpy()


def _start_telemetry_server_once() -> None:
    """Start an optional Unix-socket telemetry listener inside the model worker process."""
    sock_path = env_telemetry_sock()
    if not sock_path or _STATE["telemetry_started"]:
        return
    _STATE["telemetry_started"] = True

    def _serve() -> None:
        p = Path(sock_path)
        try:
            p.unlink(missing_ok=True)
        except OSError:
            pass
        srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            srv.bind(sock_path)
            srv.listen(8)
        except OSError as exc:
            print(f"[beryl-sglang] telemetry socket bind failed ({sock_path}): {exc}", flush=True)
            return
        while True:
            try:
                conn, _ = srv.accept()
            except OSError:
                break
            with conn:
                try:
                    raw = conn.recv(512).decode("utf-8", errors="replace").strip()
                    cmd = raw.upper()
                    if cmd == "RESET":
                        for sc in list(_STATE["sidecars"].values()):
                            sc.reset_telemetry()
                        _STATE["capture_buf"].clear()
                        resp = {"ok": True}
                    elif cmd.startswith("CAPTURE_SAVE "):
                        import numpy as np

                        out_name = raw.split(" ", 1)[1].strip()
                        cap_dir = env_capture_dir()
                        if not cap_dir:
                            resp = {"ok": False, "error": "BERYL_CAPTURE_DIR not set"}
                        else:
                            buf = _STATE["capture_buf"]
                            if not buf:
                                resp = {"ok": False, "error": "capture buffer empty"}
                            else:
                                max_site = max(buf.keys()) + 1
                                dim = next(iter(buf.values())).shape[0]
                                arr = np.zeros((max_site, dim), dtype=np.float32)
                                for s_idx, vec in buf.items():
                                    arr[s_idx] = vec
                                out_p = Path(cap_dir) / out_name
                                out_p.parent.mkdir(parents=True, exist_ok=True)
                                np.save(out_p, arr)
                                n_cap = len(buf)
                                buf.clear()
                                resp = {"ok": True, "path": str(out_p), "shape": list(arr.shape), "sites": n_cap}
                    else:
                        snap = {k: sc.get_telemetry() for k, sc in list(_STATE["sidecars"].items())}
                        resp = {"ok": True, "devices": snap}
                    conn.sendall((json.dumps(resp) + "\n").encode("utf-8"))
                except Exception as exc:
                    try:
                        conn.sendall((json.dumps({"ok": False, "error": str(exc)}) + "\n").encode("utf-8"))
                    except OSError:
                        pass

    t = threading.Thread(target=_serve, name="beryl-telemetry", daemon=True)
    t.start()


def validate_startup_env() -> str | None:
    """Validate startup env and BGA header; fails closed in per-request mode."""
    path_str = env_bga_path()
    per_req = env_per_request()
    if not path_str:
        if per_req:
            raise RuntimeError(
                "Beryl per-request mode enabled (BERYL_PER_REQUEST=1) but BERYL_BGA_PATH is unset"
            )
        return None
    p = Path(path_str)
    if not p.is_file():
        if per_req:
            raise RuntimeError(f"Beryl BGA sidecar not found: {path_str}")
        return None
    raw_hdr = p.read_bytes()[:32]
    if len(raw_hdr) < 32:
        raise RuntimeError(f"Beryl BGA sidecar truncated (<32 bytes): {path_str}")
    magic, ver, n_layers, n_embd, _flags, _gen, n_axes, _ = struct.unpack_from("<8I", raw_hdr, 0)
    if magic not in BGA_VALID_MAGICS or ver not in (1, 2, 3) or n_layers <= 0 or n_embd <= 0:
        raise RuntimeError(
            f"Beryl invalid header in {path_str}: "
            f"magic={hex(magic)} ver={ver} L={n_layers} N={n_embd} A={n_axes}"
        )
    return path_str


def parse_single_gate_header(
    raw_headers: Sequence[tuple[bytes, bytes]],
    *,
    header_name: str | None = None,
) -> tuple[bool, int]:
    """Parse single-value gate header; duplicate or comma-joined headers fail closed."""
    target = (header_name or env_header_name()).lower()
    vals: list[str] = []
    for k, v in raw_headers:
        ks = k.decode("latin1").lower() if isinstance(k, (bytes, bytearray)) else str(k).lower()
        if ks == target:
            vs = v.decode("latin1") if isinstance(v, (bytes, bytearray)) else str(v)
            vals.append(vs)
    if len(vals) != 1:
        return False, 0
    raw = vals[0]
    if "," in raw:
        return False, 0
    s = raw.strip()
    if s == "1":
        return True, 1
    if s == "0":
        return True, 0
    return False, 0


def parse_and_strip_request(
    payload: dict[str, Any],
    raw_headers: Sequence[tuple[bytes, bytes]],
    *,
    per_request: bool | None = None,
    header_name: str | None = None,
    body_field: str | None = None,
) -> tuple[int | None, bool]:
    """Validate and strip per-request control fields from an incoming JSON body.

    Returns ``(gate, mutated)``:
    - When ``per_request=True``: ``gate`` is ``1`` iff single-value header == ``"1"``,
      top-level strict ``int`` body field == ``1``, and no conflicting control fields exist.
    - When ``per_request=False``: ``gate`` is ``None`` while still stripping control keys.
    """
    if per_request is None:
        per_request = env_per_request()
    field = body_field or env_body_field()
    field_lower = field.lower()
    hdr_name = (header_name or env_header_name()).lower()
    mixed_set = _MIXED_FIELDS_LOWER | {hdr_name}

    mixed = False
    mutated = False
    body_val: Any = _MISSING

    for k in list(payload.keys()):
        kl = k.lower()
        if k == field:
            body_val = payload.pop(k)
            mutated = True
        elif kl == field_lower or kl in mixed_set:
            payload.pop(k)
            mixed = True
            mutated = True

    eb = payload.get("extra_body")
    if isinstance(eb, dict):
        for k in list(eb.keys()):
            kl = k.lower()
            if kl == field_lower or kl in mixed_set:
                eb.pop(k)
                mixed = True
                mutated = True

    if not per_request:
        return None, mutated

    hdr_ok, hdr_gate = parse_single_gate_header(raw_headers, header_name=hdr_name)
    body_ok = (type(body_val) is int) and (body_val in (0, 1))
    gate = 1 if (not mixed and hdr_ok and body_ok and hdr_gate == 1 and body_val == 1) else 0
    return gate, mutated


def make_cache_salt(gate: int) -> str:
    return CACHE_SALT_GATE1 if int(gate) == 1 else CACHE_SALT_GATE0


def parse_cache_salt_gate(cache_salt: Any, *, default_gate: int = 0) -> int:
    """Resolve per-request gate from `Req.cache_salt`; fails closed unless exact salt matches."""
    if isinstance(cache_salt, str):
        if cache_salt == CACHE_SALT_GATE1:
            return 1
        if cache_salt == CACHE_SALT_GATE0:
            return 0
    return 1 if int(default_gate) == 1 else 0


def _is_middle_prefill_chunk(req: Any) -> bool:
    """Return True if a prefill request still has trailing prompt chunks pending."""
    if int(getattr(req, "is_chunked", 0) or 0) > 0:
        return True
    if int(getattr(req, "inflight_middle_chunks", 0) or 0) > 0:
        return True
    ext_end = getattr(req, "extend_end", None)
    fill_ids = getattr(req, "fill_ids", None)
    if ext_end is not None and fill_ids is not None and int(ext_end) < len(fill_ids):
        return True
    return False


def build_token_gates_for_batch(
    batch: Any,
    *,
    total_tokens: int | None = None,
    default_gate: int = 0,
    encode_stage_bits: bool = True,
) -> tuple[list[int], list[int]]:
    """Expand `ScheduleBatch` into `(req_gates, token_gates)` across DECODE/EXTEND/TARGET_VERIFY.

    When ``encode_stage_bits=True`` (BGA3 stage-aware mode):
    - Disabled requests receive ``0`` (``TokenGate.BYPASS``).
    - Decode and speculative target-verify tokens receive ``ENABLE | IN_ANSWER`` (``0x09``).
    - Prefill (extend) prompt context tokens receive ``ENABLE | IN_PREFILL`` (``0x05``), while
      the final decision token of the last prompt chunk (emitting the first generated token)
      receives ``ENABLE | IN_ANSWER`` (``0x09``).
    """
    reqs = getattr(batch, "reqs", None) or []
    req_gates = [parse_cache_salt_gate(getattr(r, "cache_salt", None), default_gate=default_gate) for r in reqs]
    if not req_gates:
        return [], []

    fwd_mode = getattr(batch, "forward_mode", None)
    is_idle = bool(fwd_mode is not None and hasattr(fwd_mode, "is_idle") and fwd_mode.is_idle())
    if is_idle:
        return req_gates, []

    is_decode = bool(fwd_mode is not None and hasattr(fwd_mode, "is_decode") and fwd_mode.is_decode())
    is_target_verify = bool(
        fwd_mode is not None and hasattr(fwd_mode, "is_target_verify") and fwd_mode.is_target_verify()
    )

    g_decode = int(TokenGate.ENABLE | TokenGate.IN_ANSWER) if encode_stage_bits else int(TokenGate.ENABLE)
    g_prefill = int(TokenGate.ENABLE | TokenGate.IN_PREFILL) if encode_stage_bits else int(TokenGate.ENABLE)

    if is_target_verify:
        spec_info = getattr(batch, "spec_info", None)
        draft_num = getattr(spec_info, "draft_token_num", None) if spec_info is not None else None
        if draft_num is None and total_tokens is not None and len(req_gates) > 0:
            if total_tokens % len(req_gates) == 0:
                draft_num = total_tokens // len(req_gates)
        k = max(1, int(draft_num or 1))
        token_gates: list[int] = []
        for g in req_gates:
            token_gates.extend([g_decode if g else 0] * k)
        return req_gates, token_gates

    if is_decode:
        return req_gates, [g_decode if g else 0 for g in req_gates]

    extend_lens = getattr(batch, "extend_lens", None)
    if extend_lens is not None and len(extend_lens) == len(req_gates):
        token_gates = []
        for r, g, ln in zip(reqs, req_gates, extend_lens):
            n = int(ln.item()) if isinstance(ln, torch.Tensor) else int(ln)
            if n <= 0:
                continue
            if not g:
                token_gates.extend([0] * n)
            elif not encode_stage_bits or _is_middle_prefill_chunk(r):
                token_gates.extend([g_prefill] * n)
            else:
                if n > 1:
                    token_gates.extend([g_prefill] * (n - 1))
                token_gates.append(g_decode)
        return req_gates, token_gates

    if total_tokens is not None and len(req_gates) == 1:
        n = int(total_tokens)
        if not req_gates[0]:
            return req_gates, [0] * n
        if not encode_stage_bits or _is_middle_prefill_chunk(reqs[0]):
            return req_gates, [g_prefill] * n
        return req_gates, ([g_prefill] * max(0, n - 1)) + ([g_decode] if n > 0 else [])

    return req_gates, [g_decode if g else 0 for g in req_gates]


class BerylAsgiMiddleware:
    """Pure ASGI middleware validating and stripping per-request gate fields before Pydantic."""

    def __init__(self, app: Any) -> None:
        self.app = app

    async def __call__(self, scope: dict[str, Any], receive: Callable, send: Callable):
        if scope.get("type") != "http":
            return await self.app(scope, receive, send)
        method = str(scope.get("method", "")).upper()
        path = str(scope.get("path", "")).rstrip("/")
        if method not in ("POST", "PUT") or path not in _GENERATION_PATHS:
            return await self.app(scope, receive, send)

        chunks: list[bytes] = []
        more_body = True
        while more_body:
            msg = await receive()
            if msg.get("type") == "http.disconnect":
                return await self.app(scope, receive, send)
            body_part = msg.get("body", b"")
            if body_part:
                chunks.append(body_part)
            more_body = bool(msg.get("more_body", False))
        raw_body = b"".join(chunks)

        per_req = env_per_request()
        gate: int | None = 0 if per_req else None
        out_body = raw_body

        if raw_body:
            try:
                parsed = json.loads(raw_body.decode("utf-8"))
            except Exception:
                parsed = None
            if isinstance(parsed, dict):
                gate, mutated = parse_and_strip_request(
                    parsed, scope.get("headers") or (), per_request=per_req
                )
                if mutated:
                    out_body = json.dumps(parsed, ensure_ascii=False).encode("utf-8")

        if per_req:
            scope.setdefault("state", {})["beryl_gate"] = gate
            if env_trace_batch():
                print(f"[beryl-sglang-req] path={path} gate={gate}", flush=True)

        body_sent = False

        async def _replay_receive():
            nonlocal body_sent
            if not body_sent:
                body_sent = True
                return {"type": "http.request", "body": out_body, "more_body": False}
            return await receive()

        token = _CURRENT_REQ_GATE.set(gate)
        try:
            return await self.app(scope, _replay_receive, send)
        finally:
            _CURRENT_REQ_GATE.reset(token)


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
        from beryl.format import StageMask

        if any(m != StageMask.ALL for m in sc.table.axis_stage_masks) and not sc.per_request_gate:
            sc.set_per_request(True)
        _STATE["sidecars"][key] = sc
        _start_telemetry_server_once()
        n_act = sum(1 for x in sc.table.active_sites if x)
        print(
            f"[beryl-sglang] loaded {path_str} "
            f"(ver={sc.table.version}, mode={'per_request' if per_req else 'global'}, "
            f"default_gate={def_gate}, active_sites={n_act}/{len(sc.table.active_sites)}, "
            f"axes={sc.table.n_axes}, L={sc.table.n_layers}, N={sc.table.n_embd}, "
            f"use_triton={sc.use_triton})",
            flush=True,
        )
    if expected_layers is not None and sc.table.n_layers != expected_layers:
        raise RuntimeError(
            f"Beryl layer mismatch: table has {sc.table.n_layers}, model has {expected_layers}"
        )
    if expected_embd is not None and sc.table.n_embd != expected_embd:
        raise RuntimeError(
            f"Beryl hidden_size mismatch: table has {sc.table.n_embd}, model has {expected_embd}"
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
    if "http_server" in _STATE["patched_mods"]:
        return
    app = getattr(mod, "app", None)
    if app is None:
        return
    app.add_middleware(BerylAsgiMiddleware)
    _STATE["patched_mods"].add("http_server")


def _patch_tokenizer_manager(mod: Any) -> None:
    if "tokenizer_manager" in _STATE["patched_mods"]:
        return
    cls = getattr(mod, "TokenizerManager", None)
    if cls is None or not hasattr(cls, "generate_request"):
        return
    orig_gen = cls.generate_request

    def _wrapped_generate_request(self, obj, request=None):
        if env_per_request() and hasattr(obj, "cache_salt"):
            gate = _CURRENT_REQ_GATE.get()
            if gate is None and request is not None:
                scope_state = getattr(request, "scope", {}).get("state", {})
                gate = scope_state.get("beryl_gate")
            if gate is None:
                gate = env_default_gate()
            salt = make_cache_salt(gate)
            if isinstance(getattr(obj, "cache_salt", None), list):
                obj.cache_salt = [salt for _ in obj.cache_salt]
            else:
                obj.cache_salt = salt
        return orig_gen(self, obj, request=request)

    cls.generate_request = _wrapped_generate_request
    _STATE["patched_mods"].add("tokenizer_manager")


def _patch_forward_batch_info(mod: Any) -> None:
    if "forward_batch_info" in _STATE["patched_mods"]:
        return
    cls = getattr(mod, "ForwardBatch", None)
    if cls is None or not hasattr(cls, "init_new"):
        return
    orig_init_new = cls.init_new.__func__

    @classmethod
    def _wrapped_init_new(c, batch, model_runner, *args, **kwargs):
        fb = orig_init_new(c, batch, model_runner, *args, **kwargs)
        if env_bga_path() and not getattr(model_runner, "is_draft_worker", False):
            in_ids = getattr(fb, "input_ids", None)
            total_tok = int(in_ids.shape[0]) if isinstance(in_ids, torch.Tensor) else None
            def_g = 0 if env_per_request() else env_default_gate()
            req_gates, tok_gates = build_token_gates_for_batch(
                batch, total_tokens=total_tok, default_gate=def_g
            )
            fb._beryl_req_gates = req_gates
            fb._beryl_token_gates = tok_gates
        return fb

    cls.init_new = _wrapped_init_new
    _STATE["patched_mods"].add("forward_batch_info")


def _patch_model_runner(mod: Any) -> None:
    if "model_runner" in _STATE["patched_mods"]:
        return
    cls = getattr(mod, "ModelRunner", None)
    if cls is None or not hasattr(cls, "_forward_raw"):
        return
    orig_forward_raw = cls._forward_raw

    def _wrapped_forward_raw(self, forward_batch, *args, **kwargs):
        if getattr(self, "is_draft_worker", False):
            return orig_forward_raw(self, forward_batch, *args, **kwargs)

        prev_fb = _STATE["active_fb"]
        _STATE["active_fb"] = forward_batch
        try:
            if env_bga_path():
                in_ids = getattr(forward_batch, "input_ids", None)
                dev = (
                    in_ids.device
                    if isinstance(in_ids, torch.Tensor)
                    else torch.device(getattr(self, "device", "cuda"))
                )
                sc = _STATE["sidecars"].get(str(dev))
                if sc is None:
                    sc = get_or_create_sidecar(dev)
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
            return orig_forward_raw(self, forward_batch, *args, **kwargs)
        finally:
            _STATE["active_fb"] = prev_fb
            if hasattr(forward_batch, "_beryl_pending_site"):
                forward_batch._beryl_pending_site = None

    cls._forward_raw = _wrapped_forward_raw
    _STATE["patched_mods"].add("model_runner")


def _patch_layer_boundary_prepare(mod: Any) -> None:
    """Insert BGA after AllReduce and before residual addition in TP > 1 layer boundaries."""
    if "layer_boundary_prepare" in _STATE["patched_mods"]:
        return
    orig_rur = getattr(mod, "_reduce_update_read", None)
    if orig_rur is None:
        return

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
    if "layer_boundary_residual_batch" in _STATE["patched_mods"]:
        return
    orig_final_norm = getattr(mod, "final_norm", None)
    if orig_final_norm is None:
        return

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
        raw_hdr = Path(env_bga_path()).read_bytes()[:32]
        _, _, tbl_l, tbl_n, _, _, _, _ = struct.unpack_from("<8I", raw_hdr, 0)
        if tbl_l != int(n_layers) or tbl_n != int(n_embd):
            raise RuntimeError(
                f"Beryl {label} shape mismatch: table ({tbl_l}, {tbl_n}) vs model ({n_layers}, {n_embd})"
            )


def _patch_qwen4_exp(mod: Any) -> None:
    if "qwen4_exp" in _STATE["patched_mods"]:
        return
    mixin = getattr(mod, "Qwen4ExpLayerExtensionMixin", None)
    if mixin is None:
        return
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
        if not sc.table.active_sites[site]:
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
    if "qwen3_5" in _STATE["patched_mods"]:
        return
    cls_lin = getattr(mod, "Qwen3_5LinearDecoderLayer", None)
    cls_attn = getattr(mod, "Qwen3_5AttentionDecoderLayer", None)
    if cls_lin is None and cls_attn is None:
        return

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
                        if sc.table.active_sites[_site]:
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
                            if sc.table.active_sites[self._site]:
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
