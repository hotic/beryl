"""Shared pure-Python per-request HTTP gate and Prefix-Cache salt contract.

Used identically across SGLang, vLLM, and oMLX so all serving backends accept
either `X-Beryl-Gate` header or JSON body `beryl_gate`, fail closed with HTTP 400
on invalid or conflicting inputs, and salt Prefix/Radix caches with the
residual-only content digest.
"""

from __future__ import annotations

from typing import Any, Sequence

DEFAULT_GATE_HEADER = "x-beryl-gate"
DEFAULT_GATE_FIELD = "beryl_gate"
CACHE_SALT_PREFIX = "__beryl_gate:"
CACHE_SALT_GATE0 = "__beryl_gate:0__"
CACHE_SALT_GATE1 = "__beryl_gate:1__"

_MIXED_FIELDS_LOWER = frozenset({
    "vllm_xargs",
    "cache_salt",
    "bga2",
    "bga3",
    "x-beryl-gate",
})
_MISSING = object()


class GateProtocolError(ValueError):
    """Raised when a client sends malformed, duplicate, spoofed, or conflicting gate controls."""


def make_cache_salt(gate: int, digest: str | None = None) -> str:
    """Format canonical Prefix/Radix cache isolation salt.

    When `gate == 1` and `digest` is provided (12-hex residual-only SHA-256), embeds
    the digest so hot-swapping residual weights never cross-contaminates KV caches while
    tuning read-only `.bop` probes preserves full prefix-cache hit rates.
    """
    if int(gate) == 0:
        return CACHE_SALT_GATE0
    if digest:
        return f"{CACHE_SALT_PREFIX}1:{digest}__"
    return CACHE_SALT_GATE1


def _is_beryl_salt_token(tok: str) -> bool:
    if tok == CACHE_SALT_GATE0 or tok == CACHE_SALT_GATE1:
        return True
    return tok.startswith(f"{CACHE_SALT_PREFIX}1:") and tok.endswith("__")


def compose_cache_salt(
    gate: int,
    digest: str | None = None,
    existing_salt: str | None = None,
) -> str:
    """Compose Beryl's isolation salt with an optional upstream/tenant `existing_salt`.

    Preserves caller-provided cache isolation domains instead of overwriting them or
    skipping Beryl's own gate isolation. Any prior trailing Beryl salt segment is
    replaced idempotently.
    """
    beryl_salt = make_cache_salt(gate, digest=digest)
    if not isinstance(existing_salt, str) or not existing_salt.strip():
        return beryl_salt
    base = existing_salt.strip()
    if _is_beryl_salt_token(base):
        return beryl_salt
    head, sep, tail = base.rpartition("|")
    if sep and _is_beryl_salt_token(tail):
        base = head.strip()
        if not base:
            return beryl_salt
    return f"{base}|{beryl_salt}"


def parse_cache_salt_gate(cache_salt: Any, *, default_gate: int = 0) -> int:
    """Resolve 0/1 gate from a standalone or composed Beryl cache salt string."""
    if isinstance(cache_salt, str):
        token = cache_salt.rpartition("|")[2] if "|" in cache_salt else cache_salt
        if token == CACHE_SALT_GATE0:
            return 0
        if token == CACHE_SALT_GATE1:
            return 1
        if token.startswith(f"{CACHE_SALT_PREFIX}1:") and token.endswith("__"):
            return 1
    return 1 if int(default_gate) == 1 else 0


def parse_gate_value(raw: Any, *, allow_str: bool = False) -> int:
    """Strictly parse a 0/1 gate value, rejecting booleans and non-binary inputs."""
    if isinstance(raw, bool):
        raise GateProtocolError("beryl_gate must be integer 0 or 1, not boolean")
    if isinstance(raw, int) and raw in (0, 1):
        return int(raw)
    if allow_str and isinstance(raw, str):
        if "," in raw:
            raise GateProtocolError(f"Comma-joined gate header is not allowed: {raw!r}")
        s = raw.strip()
        if s in ("0", "1"):
            return int(s)
    raise GateProtocolError(f"Invalid beryl_gate value {raw!r}; expected 0 or 1")


def parse_single_gate_header(
    raw_headers: Sequence[tuple[bytes | str, bytes | str]],
    *,
    header_name: str = DEFAULT_GATE_HEADER,
) -> int | None:
    """Parse optional single-value gate header; raises `GateProtocolError` on duplicates or invalid values."""
    target = header_name.strip().lower()
    vals: list[str] = []
    for k, v in raw_headers:
        ks = k.decode("latin1").lower() if isinstance(k, (bytes, bytearray)) else str(k).lower()
        if ks == target:
            vs = v.decode("latin1") if isinstance(v, (bytes, bytearray)) else str(v)
            vals.append(vs)
    if not vals:
        return None
    if len(vals) > 1:
        raise GateProtocolError(f"Duplicate {header_name} header")
    return parse_gate_value(vals[0], allow_str=True)


def resolve_http_gate(
    raw_headers: Sequence[tuple[bytes | str, bytes | str]],
    payload: dict[str, Any] | None,
    *,
    header_name: str = DEFAULT_GATE_HEADER,
    body_field: str = DEFAULT_GATE_FIELD,
    strip_control_fields: bool = True,
) -> tuple[int | None, bool]:
    """Validate and strip per-request gate controls across HTTP headers and JSON body.

    Unified contract across SGLang, vLLM, and oMLX:
    - Accepts either the HTTP header (`X-Beryl-Gate: 0|1`) OR top-level JSON field
      (`beryl_gate: 0|1`), or both when they agree.
    - Raises `GateProtocolError` (HTTP 400) on duplicate/malformed headers, non-int/boolean
      body fields, spoofed `cache_salt`/`extra_body` gate keys, or conflicting header vs body.
    - Returns `(gate_or_none, body_mutated)` where `None` means the caller applies its default gate.
    """
    hdr_name = header_name.strip().lower()
    field = body_field.strip() or DEFAULT_GATE_FIELD
    field_lower = field.lower()
    mixed_set = _MIXED_FIELDS_LOWER | {hdr_name}

    hdr_gate = parse_single_gate_header(raw_headers, header_name=hdr_name)
    body_gate: int | None = None
    mutated = False

    if isinstance(payload, dict):
        body_val: Any = _MISSING
        for k in list(payload.keys()):
            kl = k.lower()
            if k == field:
                body_val = payload.pop(k) if strip_control_fields else payload[k]
                mutated = mutated or strip_control_fields
            elif kl == field_lower or kl in mixed_set:
                if strip_control_fields:
                    payload.pop(k)
                    mutated = True
                raise GateProtocolError(f"Disallowed or ambiguous control field {k!r} in request body")

        eb = payload.get("extra_body")
        if isinstance(eb, dict):
            for k in list(eb.keys()):
                kl = k.lower()
                if kl == field_lower or kl in mixed_set:
                    if strip_control_fields:
                        eb.pop(k)
                        mutated = True
                    raise GateProtocolError(f"Control field {k!r} is not permitted inside extra_body")

        if body_val is not _MISSING and body_val is not None:
            body_gate = parse_gate_value(body_val, allow_str=False)

    if hdr_gate is not None and body_gate is not None and hdr_gate != body_gate:
        raise GateProtocolError(
            f"Conflicting {header_name} header ({hdr_gate}) and body {field} ({body_gate})"
        )

    resolved = hdr_gate if hdr_gate is not None else body_gate
    return resolved, mutated
