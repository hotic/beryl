"""Shared pure-Python per-request HTTP gate and Prefix-Cache salt contract.

Used across serving backends so HTTP entrypoints accept either `X-Beryl-Gate` header
or JSON body `beryl_gate`, fail closed with HTTP 400 on invalid or conflicting inputs,
freeze per-request prefill tail window `K` once after tokenization, and isolate
Prefix/Radix caches cleanly across residual digests and prompt-end boundary positions.
"""

from __future__ import annotations

import hashlib
import os
import struct
from typing import Any, Sequence
import weakref

DEFAULT_GATE_HEADER = "x-beryl-gate"
DEFAULT_GATE_FIELD = "beryl_gate"
PREFILL_TAIL_ENV = "BERYL_PREFILL_TAIL_TOKENS"
MAX_PREFILL_TAIL_TOKENS = 64
CACHE_SALT_PREFIX = "__beryl_gate:"
CACHE_SALT_GATE0 = "__beryl_gate:0__"
CACHE_SALT_GATE1 = "__beryl_gate:1__"

PROVENANCE_CHAT_TEMPLATE = "chat_template"
PROVENANCE_UNKNOWN = "unknown"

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


def parse_prefill_tail_spec(raw: str | int | None) -> int | None:
    """Parse `BERYL_PREFILL_TAIL_TOKENS` specification (`None`/`'auto'` or integer `0..64`)."""
    if raw is None:
        return None
    if isinstance(raw, bool):
        raise GateProtocolError("prefill_tail_tokens must be 'auto' or an integer in 0..64, not boolean")
    if isinstance(raw, int):
        if 0 <= raw <= MAX_PREFILL_TAIL_TOKENS:
            return int(raw)
        raise GateProtocolError(
            f"prefill_tail_tokens {raw} out of range [0, {MAX_PREFILL_TAIL_TOKENS}]"
        )
    if isinstance(raw, str):
        s = raw.strip().lower()
        if not s or s == "auto":
            return None
        if s.lstrip("+").isdigit() and not s.startswith("-"):
            val = int(s)
            if 0 <= val <= MAX_PREFILL_TAIL_TOKENS:
                return val
        raise GateProtocolError(
            f"Invalid {PREFILL_TAIL_ENV}={raw!r}; expected 'auto' or integer in 0..{MAX_PREFILL_TAIL_TOKENS}"
        )
    raise GateProtocolError(f"Invalid prefill_tail_tokens type: {type(raw).__name__}")


def _template_fingerprint(tokenizer: Any) -> Any:
    tpl = getattr(tokenizer, "chat_template", None)
    if isinstance(tpl, dict):
        return tuple(sorted((str(k), str(v)) for k, v in tpl.items()))
    return str(tpl) if tpl is not None else None


_TEMPLATE_SUFFIX_CACHE: dict[int, tuple[Any, Any, tuple[tuple[int, ...], ...]]] = {}


def _encode_rendered_chat(
    tokenizer: Any,
    messages: list[dict[str, str]],
    extra_kwargs: dict[str, Any],
) -> list[int] | None:
    apply_fn = getattr(tokenizer, "apply_chat_template", None)
    if not callable(apply_fn):
        return None
    try:
        rendered = apply_fn(messages, tokenize=False, add_generation_prompt=True, **extra_kwargs)
    except TypeError:
        if extra_kwargs:
            return None
        try:
            toks = apply_fn(messages, tokenize=True, add_generation_prompt=True)
            if isinstance(toks, (list, tuple)) and toks and isinstance(toks[0], int):
                return [int(t) for t in toks]
        except Exception:
            return None
        return None
    except Exception:
        return None

    if not isinstance(rendered, str) or not rendered:
        return None
    enc_fn = getattr(tokenizer, "encode", None)
    if not callable(enc_fn):
        return None
    try:
        ids = enc_fn(rendered, add_special_tokens=False)
    except TypeError:
        ids = enc_fn(rendered)
    except Exception:
        return None
    if isinstance(ids, (list, tuple)) and ids:
        return [int(t) for t in ids]
    return None


def detect_chat_template_tail_suffixes(tokenizer: Any) -> tuple[tuple[int, ...], ...]:
    """Detect single-turn assistant-header / empty-think template token suffixes for `tokenizer`.

    Computes the Longest Common Suffix of two distinct sentinel user messages so BPE merges
    at the user-text boundary are excluded. Cache entries incorporate `tokenizer.chat_template`
    so runtime `chat_template` mutations invalidate stale suffixes automatically.
    """
    if tokenizer is None:
        return ()
    key = id(tokenizer)
    fp = _template_fingerprint(tokenizer)
    cached = _TEMPLATE_SUFFIX_CACHE.get(key)
    if cached is not None:
        ref_or_obj, cached_fp, sfx = cached
        alive = ref_or_obj() if isinstance(ref_or_obj, weakref.ref) else ref_or_obj
        if alive is tokenizer and cached_fp == fp:
            return sfx

    msg_a = [{"role": "user", "content": "alpha"}]
    msg_b = [{"role": "user", "content": "orbit."}]
    found: list[tuple[int, ...]] = []
    for kw in ({"enable_thinking": False}, {"enable_thinking": True}, {}):
        ids_a = _encode_rendered_chat(tokenizer, msg_a, kw)
        ids_b = _encode_rendered_chat(tokenizer, msg_b, kw)
        if not ids_a or not ids_b:
            continue
        lim = min(len(ids_a), len(ids_b), 32)
        lcs = 0
        while lcs < lim and ids_a[-1 - lcs] == ids_b[-1 - lcs]:
            lcs += 1
        if lcs >= 1:
            cand = tuple(ids_a[-lcs:])
            if cand not in found:
                found.append(cand)

    found.sort(key=len, reverse=True)
    result = tuple(found)
    if len(_TEMPLATE_SUFFIX_CACHE) >= 64:
        _TEMPLATE_SUFFIX_CACHE.clear()
    try:
        holder: Any = weakref.ref(tokenizer)
    except TypeError:
        holder = tokenizer
    _TEMPLATE_SUFFIX_CACHE[key] = (holder, fp, result)
    return result


def resolve_prefill_tail_tokens(
    tokenizer: Any = None,
    *,
    prompt_token_ids: Sequence[int] | None = None,
    spec: str | int | None = None,
    provenance: str = PROVENANCE_UNKNOWN,
) -> int:
    """Resolve how many trailing prompt tokens receive `IN_ANSWER` stage gating.

    Contract:
    - Explicit integer (`spec` or `BERYL_PREFILL_TAIL_TOKENS=K`): returns `K` (`0..64`).
    - `'auto'` (default): returns `len(sfx)` ONLY when `provenance == 'chat_template'`,
      `prompt_token_ids` is provided, and `prompt_token_ids` ends with a detected chat-template
      suffix `sfx`. When provenance is unknown / raw completion, `prompt_token_ids` is absent,
      or no supported template suffix matches, returns `0` so unconfirmed prompt tokens are
      never treated as generation-stage boundary tokens.
    """
    raw = os.environ.get(PREFILL_TAIL_ENV) if spec is None else spec
    explicit = parse_prefill_tail_spec(raw)
    if explicit is not None:
        return explicit
    if provenance != PROVENANCE_CHAT_TEMPLATE or prompt_token_ids is None:
        return 0
    n_tok = len(prompt_token_ids)
    if n_tok <= 0:
        return 0
    suffixes = detect_chat_template_tail_suffixes(tokenizer)
    if not suffixes:
        return 0
    max_len = min(n_tok, len(suffixes[0]))
    tail = tuple(int(t) for t in prompt_token_ids[n_tok - max_len :])
    for sfx in suffixes:
        k = len(sfx)
        if len(tail) >= k and tail[-k:] == sfx:
            return k
    return 0


def compute_prompt_identity_hash(prompt_token_ids: Sequence[int]) -> str:
    """Compute a 12-hex SHA-256 identity hash over the exact original prompt token sequence."""
    h = hashlib.sha256()
    n = len(prompt_token_ids)
    h.update(struct.pack("<Q", n))
    if n > 0:
        h.update(struct.pack(f"<{n}q", *(int(t) for t in prompt_token_ids)))
    return h.hexdigest()[:12]


def make_cache_salt(
    gate: int,
    digest: str | None = None,
    *,
    prefill_tail_tokens: int | None = None,
    prompt_hash: str | None = None,
) -> str:
    """Format canonical Prefix/Radix cache isolation salt.

    - `gate == 0`: `__beryl_gate:0__`.
    - `gate == 1` with `digest is None` (probe-only `.bga`, `0-ULP` hidden states):
      `__beryl_gate:1__` (full cross-prompt prefix-cache sharing preserved).
    - `gate == 1` with `digest` (residual steering active):
      - Stamps frozen `:tk<K>` when `prefill_tail_tokens` is provided.
      - When `K > 0` (stage mask depends on prompt-end position), incorporates `:ph<prompt_hash>`
        so `P` and `P + suffix` never share KV/SSM cache entries across mutated tail positions.
    """
    if int(gate) == 0:
        return CACHE_SALT_GATE0
    if not digest:
        return CACHE_SALT_GATE1

    parts = [f"{CACHE_SALT_PREFIX}1:{digest}"]
    if prefill_tail_tokens is not None:
        k_val = int(prefill_tail_tokens)
        parts.append(f"tk{k_val}")
        if k_val > 0 and prompt_hash:
            parts.append(f"ph{prompt_hash}")
    elif prompt_hash:
        parts.append(f"ph{prompt_hash}")
    return ":".join(parts) + "__"


def _is_beryl_salt_token(tok: str) -> bool:
    if tok == CACHE_SALT_GATE0 or tok == CACHE_SALT_GATE1:
        return True
    return tok.startswith(f"{CACHE_SALT_PREFIX}1:") and tok.endswith("__")


def compose_cache_salt(
    gate: int,
    digest: str | None = None,
    existing_salt: str | None = None,
    *,
    prefill_tail_tokens: int | None = None,
    prompt_hash: str | None = None,
) -> str:
    """Compose Beryl's isolation salt with an optional upstream/tenant `existing_salt`."""
    beryl_salt = make_cache_salt(
        gate,
        digest=digest,
        prefill_tail_tokens=prefill_tail_tokens,
        prompt_hash=prompt_hash,
    )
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


def parse_cache_salt_tail_tokens(cache_salt: Any) -> int | None:
    """Extract the frozen per-request `K` (`:tk<K>`) from a Beryl cache salt, or `None` if absent."""
    if not isinstance(cache_salt, str):
        return None
    token = cache_salt.rpartition("|")[2] if "|" in cache_salt else cache_salt
    if not (token.startswith(f"{CACHE_SALT_PREFIX}1:") and token.endswith("__")):
        return None
    body = token[len(f"{CACHE_SALT_PREFIX}1:") : -2]
    for seg in body.split(":"):
        if seg.startswith("tk") and seg[2:].isdigit():
            val = int(seg[2:])
            if 0 <= val <= MAX_PREFILL_TAIL_TOKENS:
                return val
    return None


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
    """Validate and strip per-request gate controls across HTTP headers and JSON body."""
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
