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
    PROVENANCE_CHAT_TEMPLATE,
    PROVENANCE_UNKNOWN,
    GateProtocolError,
    compose_cache_salt,
    compute_prompt_identity_hash,
    make_cache_salt,
    parse_cache_salt_gate,
    parse_cache_salt_tail_tokens,
    parse_prefill_tail_spec,
    parse_single_gate_header as _parse_single_gate_header_strict,
    resolve_http_gate,
    resolve_prefill_tail_tokens,
)

__all__ = [
    "BerylAsgiMiddleware",
    "CACHE_SALT_GATE0",
    "CACHE_SALT_GATE1",
    "CACHE_SALT_PREFIX",
    "DEFAULT_BODY_FIELD",
    "DEFAULT_HEADER_NAME",
    "GateProtocolError",
    "PROVENANCE_CHAT_TEMPLATE",
    "PROVENANCE_UNKNOWN",
    "_CURRENT_REQ_GATE",
    "_CURRENT_REQ_PROVENANCE",
    "build_token_gates_for_batch",
    "compose_cache_salt",
    "compute_prompt_identity_hash",
    "current_residual_digest",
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
    "make_cache_salt",
    "parse_and_strip_request",
    "parse_cache_salt_gate",
    "parse_cache_salt_tail_tokens",
    "parse_single_gate_header",
    "resolve_prefill_tail_tokens",
    "set_cached_residual_digest",
    "validate_startup_env",
]

_GENERATION_PATHS = frozenset({
    "/v1/chat/completions",
    "/v1/completions",
    "/generate",
    "/v1/responses",
    "/v1/messages",
})
_CHAT_TEMPLATE_PATHS = frozenset({
    "/v1/chat/completions",
})
_TRUE_STRS = frozenset({"1", "true", "yes", "on"})
_PER_REQ_MODES = frozenset({"per_request", "per-request", "request"})

_CURRENT_REQ_GATE: contextvars.ContextVar[int | None] = contextvars.ContextVar(
    "beryl_sglang_gate", default=None
)
_CURRENT_REQ_PROVENANCE: contextvars.ContextVar[str] = contextvars.ContextVar(
    "beryl_sglang_provenance", default=PROVENANCE_UNKNOWN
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
    """Validate startup env and `.bga` file integrity; fails closed."""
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

    parse_prefill_tail_spec(os.environ.get("BERYL_PREFILL_TAIL_TOKENS"))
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
    """Validate and strip per-request gate controls using the unified Beryl HTTP protocol."""
    if per_request is None:
        per_request = env_per_request()
    field = body_field or env_body_field()
    hdr_name = (header_name or env_header_name()).lower()

    if not per_request:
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


def freeze_request_cache_salt(
    *,
    gate: int,
    digest: str | None,
    existing_salt: str | None = None,
    tokenizer: Any = None,
    prompt_token_ids: Sequence[int] | None = None,
    provenance: str = PROVENANCE_UNKNOWN,
    spec: str | int | None = None,
) -> tuple[str, int]:
    """Freeze `(cache_salt, tail_k)` once for a tokenized request.

    - Probe-only `.bga` (`digest is None`) returns `(__beryl_gate:{0|1}__, 0)` with full
      cross-prompt prefix-cache sharing intact.
    - Residual `.bga` (`digest` present) with `gate == 1` resolves `tail_k` once on the
      tokenized `prompt_token_ids`, stamps `:tk<K>`, and whenever `tail_k > 0` stamps
      `:ph<sha256(prompt_token_ids)[:12]>` so `P` and `P + suffix` never cross-contaminate
      KV/SSM cache entries across mutated prompt-tail positions.
    """
    if int(gate) == 0 or not digest:
        return compose_cache_salt(gate, digest=None, existing_salt=existing_salt), 0
    tail_k = resolve_prefill_tail_tokens(
        tokenizer,
        prompt_token_ids=prompt_token_ids,
        spec=spec,
        provenance=provenance,
    )
    p_hash = (
        compute_prompt_identity_hash(prompt_token_ids)
        if (tail_k > 0 and prompt_token_ids is not None)
        else None
    )
    salt = compose_cache_salt(
        gate,
        digest=digest,
        existing_salt=existing_salt,
        prefill_tail_tokens=tail_k,
        prompt_hash=p_hash,
    )
    return salt, tail_k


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


def _extract_req_prompt_ids(req: Any) -> Sequence[int] | None:
    for attr in ("origin_input_ids", "origin_input_ids_unpadded", "fill_ids"):
        ids = getattr(req, attr, None)
        if ids is not None and hasattr(ids, "__len__") and len(ids) > 0:
            return ids
    return None


def _build_prefill_chunk_gates(
    req: Any,
    chunk_len: int,
    *,
    tail_k: int,
    g_prefill: int,
    g_decode: int,
) -> list[int]:
    """Assign `g_prefill` / `g_decode` across an extend chunk of `chunk_len` tokens by absolute position.

    - Original prompt body positions `pos < orig_len - tail_k` receive `g_prefill`.
    - Trailing template boundary positions `orig_len - tail_k <= pos < orig_len` receive `g_decode`.
    - All already-generated positions `pos >= orig_len` (e.g. KV-preemption re-prefill or mixed-batch
      running decode rows) unconditionally receive `g_decode`, even when `tail_k == 0`.
    """
    k_eff = max(0, int(tail_k))
    ext_end = getattr(req, "extend_end", None)
    orig_ids = getattr(req, "origin_input_ids", None)
    if orig_ids is None:
        orig_ids = getattr(req, "origin_input_ids_unpadded", None)
    fill_ids = getattr(req, "fill_ids", None)

    orig_len: int | None = None
    chunk_end: int | None = None
    if orig_ids is not None and hasattr(orig_ids, "__len__") and len(orig_ids) > 0:
        orig_len = len(orig_ids)
        if ext_end is not None:
            chunk_end = int(ext_end)
        elif fill_ids is not None and hasattr(fill_ids, "__len__") and len(fill_ids) >= chunk_len:
            chunk_end = len(fill_ids)
        elif not _is_middle_prefill_chunk(req):
            chunk_end = max(orig_len, chunk_len)
    elif ext_end is not None and fill_ids is not None and hasattr(fill_ids, "__len__"):
        orig_len = len(fill_ids)
        chunk_end = int(ext_end)

    if orig_len is not None and chunk_end is not None and chunk_len <= chunk_end:
        chunk_start = chunk_end - chunk_len
        boundary = max(0, orig_len - k_eff)
        return [g_decode if (chunk_start + j) >= boundary else g_prefill for j in range(chunk_len)]

    if _is_middle_prefill_chunk(req) or k_eff <= 0:
        return [g_prefill] * chunk_len
    n_pre = max(0, chunk_len - k_eff)
    return ([g_prefill] * n_pre) + ([g_decode] * (chunk_len - n_pre))


def extract_next_token_logits(runner_output: Any) -> Any:
    """Unwrap `next_token_logits` across SGLang `LogitsProcessorOutput`, tuples, and `ModelRunnerOutput`."""
    if runner_output is None:
        return None
    holder = getattr(runner_output, "logits_output", None)
    if holder is None:
        holder = runner_output
    if isinstance(holder, tuple) and holder:
        holder = holder[0]
    return getattr(holder, "next_token_logits", None)


def _resolve_req_frozen_tail_k(
    req: Any,
    *,
    tokenizer: Any = None,
    spec: str | int | None = None,
    provenance: str = PROVENANCE_UNKNOWN,
) -> int:
    frozen = parse_cache_salt_tail_tokens(getattr(req, "cache_salt", None))
    if frozen is not None:
        return frozen
    attr_k = getattr(req, "_beryl_tail_k", None)
    if isinstance(attr_k, int) and attr_k >= 0:
        return attr_k
    return resolve_prefill_tail_tokens(
        tokenizer,
        prompt_token_ids=_extract_req_prompt_ids(req),
        spec=spec,
        provenance=provenance,
    )


def build_token_gates_for_batch(
    batch: Any,
    *,
    total_tokens: int | None = None,
    default_gate: int = 0,
    encode_stage_bits: bool = True,
    tokenizer: Any = None,
    prefill_tail_tokens: str | int | None = None,
    provenance: str = PROVENANCE_UNKNOWN,
    forward_mode: Any = None,
    spec_info: Any = None,
) -> tuple[list[int], list[int]]:
    """Expand `ScheduleBatch` into `(req_gates, token_gates)` across DECODE/EXTEND/MIXED/TARGET_VERIFY."""
    reqs = getattr(batch, "reqs", None) or []
    req_gates = [parse_cache_salt_gate(getattr(r, "cache_salt", None), default_gate=default_gate) for r in reqs]
    if not req_gates:
        return [], []

    fwd_mode = forward_mode if forward_mode is not None else getattr(batch, "forward_mode", None)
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
        draft_num: int | None = None
        if total_tokens is not None and len(req_gates) > 0 and (total_tokens % len(req_gates)) == 0:
            draft_num = total_tokens // len(req_gates)
        if draft_num is None:
            s_info = spec_info if spec_info is not None else getattr(batch, "spec_info", None)
            draft_num = getattr(s_info, "draft_token_num", None) if s_info is not None else None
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
        for r, g, ln in zip(reqs, req_gates, extend_lens, strict=True):
            n = int(ln.item()) if hasattr(ln, "item") else int(ln)
            if n <= 0:
                continue
            if not g:
                token_gates.extend([0] * n)
            elif not encode_stage_bits:
                token_gates.extend([g_prefill] * n)
            else:
                tail_k = _resolve_req_frozen_tail_k(
                    r, tokenizer=tokenizer, spec=prefill_tail_tokens, provenance=provenance
                )
                token_gates.extend(
                    _build_prefill_chunk_gates(r, n, tail_k=tail_k, g_prefill=g_prefill, g_decode=g_decode)
                )
        return req_gates, token_gates

    if total_tokens is not None and len(req_gates) == 1:
        n = int(total_tokens)
        if not req_gates[0]:
            return req_gates, [0] * n
        if not encode_stage_bits:
            return req_gates, [g_prefill] * n
        tail_k = _resolve_req_frozen_tail_k(
            reqs[0], tokenizer=tokenizer, spec=prefill_tail_tokens, provenance=provenance
        )
        return req_gates, _build_prefill_chunk_gates(
            reqs[0], n, tail_k=tail_k, g_prefill=g_prefill, g_decode=g_decode
        )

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

        provenance = (
            PROVENANCE_CHAT_TEMPLATE if path in _CHAT_TEMPLATE_PATHS else PROVENANCE_UNKNOWN
        )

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

        st = scope.setdefault("state", {})
        st["beryl_provenance"] = provenance
        if per_req:
            st["beryl_gate"] = gate
            if env_trace_batch():
                print(f"[beryl-sglang-req] path={path} gate={gate} prov={provenance}", flush=True)

        body_sent = False

        async def _replay_receive():
            nonlocal body_sent
            if not body_sent:
                body_sent = True
                return {"type": "http.request", "body": out_body, "more_body": False}
            return await receive()

        tok_gate = _CURRENT_REQ_GATE.set(gate)
        tok_prov = _CURRENT_REQ_PROVENANCE.set(provenance)
        try:
            return await self.app(scope, _replay_receive, send)
        finally:
            _CURRENT_REQ_PROVENANCE.reset(tok_prov)
            _CURRENT_REQ_GATE.reset(tok_gate)
