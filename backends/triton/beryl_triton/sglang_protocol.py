"""Pure-Python SGLang per-request BGA/BOP protocol, env validation, and ASGI middleware.

Kept free of PyTorch/Triton imports so request validation, RadixCache salt rules,
batch token-gate expansion, and ASGI middleware can be tested and reused without GPU dependencies.
"""

from __future__ import annotations

import contextvars
import json
import os
from typing import Any, Callable, Sequence

from beryl.bundle import BerylBundle, load_bundle
from beryl.format import TokenGate
from beryl.http_gate import (
    CACHE_SALT_GATE0,
    CACHE_SALT_GATE1,
    CACHE_SALT_PREFIX,
    DEFAULT_GATE_FIELD as DEFAULT_BODY_FIELD,
    DEFAULT_GATE_HEADER as DEFAULT_HEADER_NAME,
    GateProtocolError,
    compose_cache_salt,
    make_cache_salt,
    parse_cache_salt_gate,
    parse_single_gate_header as _parse_single_gate_header_strict,
    resolve_http_gate,
)

_GENERATION_PATHS = frozenset({
    "/v1/chat/completions",
    "/v1/completions",
    "/generate",
    "/v1/responses",
    "/v1/messages",
})
_TRUE_STRS = frozenset({"1", "true", "yes", "on"})
_PER_REQ_MODES = frozenset({"per_request", "per-request", "request"})

_CURRENT_REQ_GATE: contextvars.ContextVar[int | None] = contextvars.ContextVar(
    "beryl_sglang_gate", default=None
)
_CACHED_DIGEST: dict[str, str | None] = {}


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


def current_residual_digest() -> str | None:
    """Return cached 12-hex residual-only digest for the active `BERYL_BGA_PATH`, if any."""
    path_str = env_bga_path()
    if not path_str:
        return None
    if path_str in _CACHED_DIGEST:
        return _CACHED_DIGEST[path_str]
    try:
        bundle = load_bundle(path_str, require_stateless=True)
    except Exception:
        return None
    _CACHED_DIGEST[path_str] = bundle.residual_digest
    return bundle.residual_digest


def set_cached_residual_digest(path_str: str, digest: str | None) -> None:
    _CACHED_DIGEST[path_str] = digest


def validate_startup_env() -> str | None:
    """Validate startup env and bundle integrity (`.bga`, `.bop`, or dir); fails closed."""
    path_str = env_bga_path()
    per_req = env_per_request()
    if not path_str:
        if per_req:
            raise RuntimeError(
                "Beryl per-request mode enabled (BERYL_PER_REQUEST=1) but BERYL_BGA_PATH is unset"
            )
        return None
    try:
        bundle: BerylBundle = load_bundle(path_str, require_stateless=True)
    except FileNotFoundError as exc:
        if per_req:
            raise RuntimeError(f"Beryl artifact not found: {path_str}") from exc
        return None
    except ValueError as exc:
        raise RuntimeError(f"Beryl invalid artifact at {path_str}: {exc}") from exc

    _CACHED_DIGEST[path_str] = bundle.residual_digest
    return path_str


def parse_single_gate_header(
    raw_headers: Sequence[tuple[bytes, bytes]],
    *,
    header_name: str | None = None,
) -> tuple[bool, int]:
    """Parse single-value gate header; returns `(present_and_valid, gate)`."""
    try:
        val = _parse_single_gate_header_strict(
            raw_headers, header_name=(header_name or env_header_name())
        )
    except GateProtocolError:
        return False, 0
    if val is None:
        return False, 0
    return True, val


def parse_and_strip_request(
    payload: dict[str, Any],
    raw_headers: Sequence[tuple[bytes, bytes]],
    *,
    per_request: bool | None = None,
    header_name: str | None = None,
    body_field: str | None = None,
) -> tuple[int | None, bool]:
    """Validate and strip per-request gate controls using the unified Beryl HTTP protocol.

    Accepts `X-Beryl-Gate` header OR JSON body `beryl_gate` (0 or 1), or both when equal.
    Raises `GateProtocolError` (HTTP 400) on invalid types, duplicate/comma headers,
    spoofed control keys (`cache_salt`, `extra_body.beryl_gate`), or header/body conflicts.
    """
    if per_request is None:
        per_request = env_per_request()
    field = body_field or env_body_field()
    hdr_name = (header_name or env_header_name()).lower()

    if not per_request:
        # Still strip control keys cleanly when per-request mode is disabled.
        mutated = False
        if isinstance(payload, dict) and field in payload:
            payload.pop(field, None)
            mutated = True
        return None, mutated

    resolved, mutated = resolve_http_gate(
        raw_headers,
        payload,
        header_name=hdr_name,
        body_field=field,
        strip_control_fields=True,
    )
    gate = env_default_gate() if resolved is None else resolved
    return gate, mutated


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
            n = int(ln.item()) if hasattr(ln, "item") else int(ln)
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


class BerylAsgiMiddleware:
    """Fail-closed ASGI middleware validating and stripping per-request gate fields before Pydantic."""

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
        gate: int | None = env_default_gate() if per_req else None
        out_body = raw_body

        parsed: dict[str, Any] | None = None
        if raw_body:
            try:
                decoded = json.loads(raw_body.decode("utf-8"))
                if isinstance(decoded, dict):
                    parsed = decoded
            except Exception:
                parsed = None

        try:
            if parsed is not None:
                gate, mutated = parse_and_strip_request(
                    parsed, scope.get("headers") or (), per_request=per_req
                )
                if mutated:
                    out_body = json.dumps(parsed, ensure_ascii=False).encode("utf-8")
            elif per_req:
                resolved, _ = resolve_http_gate(
                    scope.get("headers") or (),
                    None,
                    header_name=env_header_name(),
                    body_field=env_body_field(),
                )
                gate = env_default_gate() if resolved is None else resolved
        except GateProtocolError as exc:
            await _send_json_error(send, 400, str(exc))
            return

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
