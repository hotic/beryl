"""Pure-Python SGLang per-request BGA/BOP protocol, env validation, and ASGI middleware.

Kept free of PyTorch/Triton imports so request validation, RadixCache salt rules,
batch token-gate expansion, and ASGI middleware can be tested and reused without GPU dependencies.
"""

from __future__ import annotations

import contextvars
import json
import os
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from beryl.bundle import BerylBundle, load_bundle, probe_artifact_geometry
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
    "build_lowrank_rows_for_batch",
    "build_token_gates_for_batch",
    "compose_cache_salt",
    "compute_prompt_identity_hash",
    "current_has_lowrank",
    "current_is_stage_sensitive",
    "current_residual_digest",
    "env_bga_map",
    "env_bga_path",
    "env_body_field",
    "env_capture_dir",
    "env_default_gate",
    "env_has_bga_config",
    "env_header_name",
    "env_per_request",
    "env_telemetry_sock",
    "env_think_close_seq",
    "env_tp_sync_mode",
    "env_trace_batch",
    "extract_next_token_logits",
    "find_think_close_cut",
    "freeze_request_cache_salt",
    "infer_in_think_reverse",
    "make_cache_salt",
    "parse_and_strip_request",
    "parse_bga_map",
    "parse_cache_salt_gate",
    "parse_cache_salt_tail_tokens",
    "parse_single_gate_header",
    "resolve_bga_path_for_model",
    "resolve_prefill_tail_tokens",
    "set_active_bga_path",
    "set_cached_residual_digest",
    "truncate_spec_tokens_at_think_close",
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
_CACHED_META: dict[str, tuple[bool, bool]] = {}  # path -> (is_stage_sensitive, has_lowrank)
_ACTIVE_BGA_PATH: list[tuple[str | None, tuple[str, str]]] = [(None, ("", ""))]


def _env_lower(name: str) -> str:
    return os.environ.get(name, "").strip().lower()


def env_bga_path() -> str:
    return os.environ.get("BERYL_BGA_PATH", "").strip()


def env_bga_map() -> str:
    return os.environ.get("BERYL_BGA_MAP", "").strip()


def env_has_bga_config() -> bool:
    return bool(env_bga_path() or env_bga_map())


def env_think_close_seq() -> tuple[int, ...] | None:
    """Parse optional `BERYL_THINK_CLOSE_SEQ` env override (e.g. `101,102,103`)."""
    raw = os.environ.get("BERYL_THINK_CLOSE_SEQ", "").strip()
    if not raw:
        return None
    parts = [p.strip() for p in raw.replace(" ", ",").split(",") if p.strip()]
    if not parts:
        return None
    seq: list[int] = []
    for p in parts:
        if not p.isdigit():
            raise ValueError(f"Invalid BERYL_THINK_CLOSE_SEQ token id {p!r}; expected non-negative integers")
        seq.append(int(p))
    return tuple(seq)


def set_active_bga_path(path_str: str | None) -> None:
    sig = (env_bga_path(), env_bga_map())
    _ACTIVE_BGA_PATH[0] = (str(path_str).strip() if path_str else None, sig)


def parse_bga_map(raw: str | None) -> dict[str, str]:
    """Parse `BERYL_BGA_MAP` from a JSON file path, JSON object string, or `pattern=path,...`."""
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
            raise ValueError("BERYL_BGA_MAP JSON string must be an object mapping model patterns to .bga paths")
        return {str(k).strip(): str(v).strip() for k, v in data.items() if str(k).strip() and str(v).strip()}
    mapping: dict[str, str] = {}
    for entry in s.split(","):
        entry = entry.strip()
        if not entry or "=" not in entry:
            continue
        k, v = entry.split("=", 1)
        ks = k.strip()
        vs = v.strip()
        if ks and vs:
            mapping[ks] = vs
    return mapping


def _geom_compatible(path: Path, n_layers: int | None, n_embd: int | None) -> bool:
    if n_layers is None and n_embd is None:
        return True
    dims = probe_artifact_geometry(path)
    if dims is None:
        return True
    sc_l, sc_n = dims
    if n_layers is not None and sc_l != int(n_layers):
        return False
    if n_embd is not None and sc_n != int(n_embd):
        return False
    return True


def resolve_bga_path_for_model(
    model_name: str | None = None,
    n_layers: int | None = None,
    n_embd: int | None = None,
    *,
    bga_path: str | None = None,
    bga_map: Mapping[str, str] | str | None = None,
) -> str | None:
    """Resolve the active `.bga` path from `BERYL_BGA_MAP` (priority) and `BERYL_BGA_PATH`.

    Matching order inside `BERYL_BGA_MAP`:
    1. Exact model name or basename match (`pat == model_name` or `pat == basename`).
    2. Case-insensitive substring match (longest pattern first).
    3. Geometry match `(n_layers, n_embd)` when `model_name` is omitted.
    4. Wildcard `"*"` fallback entry.
    5. Single-entry map fallback when neither `model_name` nor geometry is provided.
    Falls back to `BERYL_BGA_PATH` with optional `(n_layers, n_embd)` compatibility check.
    """
    if isinstance(bga_map, Mapping):
        mapping = {str(k).strip(): str(v).strip() for k, v in bga_map.items() if str(k).strip() and str(v).strip()}
    elif isinstance(bga_map, str):
        mapping = parse_bga_map(bga_map)
    else:
        mapping = parse_bga_map(env_bga_map())

    name_str = str(model_name or "").strip()
    name_base = Path(name_str).name if name_str else ""

    if mapping:
        non_wild = [(k, v) for k, v in mapping.items() if k != "*"]
        if name_str:
            name_low = name_str.lower()
            base_low = name_base.lower()
            for pat, cand in non_wild:
                if pat == name_str or pat == name_base or pat.lower() in (name_low, base_low):
                    cp = Path(cand).expanduser()
                    if _geom_compatible(cp, n_layers, n_embd):
                        return str(cp)
            for pat, cand in sorted(non_wild, key=lambda kv: len(kv[0]), reverse=True):
                if pat.lower() in name_low:
                    cp = Path(cand).expanduser()
                    if _geom_compatible(cp, n_layers, n_embd):
                        return str(cp)
        elif n_layers is not None or n_embd is not None:
            for _, cand in non_wild:
                cp = Path(cand).expanduser()
                dims = probe_artifact_geometry(cp)
                if dims is not None and _geom_compatible(cp, n_layers, n_embd):
                    return str(cp)

        if "*" in mapping:
            cp = Path(mapping["*"]).expanduser()
            if _geom_compatible(cp, n_layers, n_embd):
                return str(cp)

        if not name_str and n_layers is None and n_embd is None and len(mapping) == 1:
            return str(Path(next(iter(mapping.values()))).expanduser())

    single = bga_path if bga_path is not None else env_bga_path()
    if single and single.strip():
        cp = Path(single.strip()).expanduser()
        if _geom_compatible(cp, n_layers, n_embd):
            return str(cp)
        return None
    return None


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


def _load_cached_meta(path_str: str) -> tuple[str | None, bool, bool]:
    if path_str in _CACHED_DIGEST and path_str in _CACHED_META:
        st_sens, has_lr = _CACHED_META[path_str]
        return _CACHED_DIGEST[path_str], st_sens, has_lr
    try:
        bundle = load_bundle(path_str, require_stateless=True)
    except Exception:
        return _CACHED_DIGEST.get(path_str), True, False
    _CACHED_DIGEST[path_str] = bundle.residual_digest
    _CACHED_META[path_str] = (bundle.is_stage_sensitive, bundle.has_lowrank)
    return bundle.residual_digest, bundle.is_stage_sensitive, bundle.has_lowrank


def _effective_meta_path(path_str: str | None = None) -> str | None:
    if path_str:
        return path_str
    bound_path, bound_sig = _ACTIVE_BGA_PATH[0]
    cur_sig = (env_bga_path(), env_bga_map())
    if bound_path and bound_sig == cur_sig:
        return bound_path
    resolved = resolve_bga_path_for_model()
    if resolved:
        return resolved
    return env_bga_path() or None


def current_residual_digest(path_str: str | None = None) -> str | None:
    """Return cached 12-hex residual-only digest for the active `.bga`, if any."""
    resolved = _effective_meta_path(path_str)
    if not resolved:
        return None
    if resolved in _CACHED_DIGEST:
        return _CACHED_DIGEST[resolved]
    digest, _, _ = _load_cached_meta(resolved)
    return digest


def current_is_stage_sensitive(path_str: str | None = None) -> bool:
    """Return True iff the active `.bga` bundle uses stage-dependent gates or `BRL1` boundary writes."""
    resolved = _effective_meta_path(path_str)
    if not resolved:
        return False
    _, st_sens, _ = _load_cached_meta(resolved)
    return st_sens


def current_has_lowrank(path_str: str | None = None) -> bool:
    """Return True iff the active `.bga` bundle embeds a `BRL1` low-rank chunk."""
    resolved = _effective_meta_path(path_str)
    if not resolved:
        return False
    _, _, has_lr = _load_cached_meta(resolved)
    return has_lr


def set_cached_residual_digest(
    path_str: str,
    digest: str | None,
    *,
    is_stage_sensitive: bool | None = None,
    has_lowrank: bool | None = None,
) -> None:
    _CACHED_DIGEST[path_str] = digest
    if is_stage_sensitive is not None and has_lowrank is not None:
        _CACHED_META[path_str] = (bool(is_stage_sensitive), bool(has_lowrank))


def validate_startup_env() -> str | None:
    """Validate startup env (`BERYL_BGA_PATH` / `BERYL_BGA_MAP`) and `.bga` integrity; fails closed."""
    path_str = env_bga_path()
    map_raw = env_bga_map()
    per_req = env_per_request()
    if not path_str and not map_raw:
        if per_req:
            raise RuntimeError(
                "Beryl per-request mode enabled (BERYL_PER_REQUEST=1) but neither "
                "BERYL_BGA_PATH nor BERYL_BGA_MAP is set"
            )
        return None

    validated_paths: list[str] = []
    if path_str:
        try:
            bundle: BerylBundle = load_bundle(path_str, require_stateless=True)
        except FileNotFoundError as exc:
            if per_req:
                raise RuntimeError(f"Beryl artifact not found: {path_str}") from exc
        except ValueError as exc:
            raise RuntimeError(f"Beryl invalid artifact at {path_str}: {exc}") from exc
        else:
            _CACHED_DIGEST[path_str] = bundle.residual_digest
            _CACHED_META[path_str] = (bundle.is_stage_sensitive, bundle.has_lowrank)
            validated_paths.append(path_str)

    if map_raw:
        try:
            mapping = parse_bga_map(map_raw)
        except Exception as exc:
            raise RuntimeError(f"Beryl invalid BERYL_BGA_MAP: {exc}") from exc
        if not mapping and not validated_paths and per_req:
            raise RuntimeError("BERYL_BGA_MAP parsed to an empty mapping under BERYL_PER_REQUEST=1")
        for cand in mapping.values():
            cp = str(Path(cand).expanduser())
            try:
                bundle_m = load_bundle(cp, require_stateless=True)
            except FileNotFoundError as exc:
                if per_req:
                    raise RuntimeError(f"Beryl artifact not found in BERYL_BGA_MAP: {cp}") from exc
                continue
            except ValueError as exc:
                raise RuntimeError(f"Beryl invalid artifact in BERYL_BGA_MAP at {cp}: {exc}") from exc
            _CACHED_DIGEST[cp] = bundle_m.residual_digest
            _CACHED_META[cp] = (bundle_m.is_stage_sensitive, bundle_m.has_lowrank)
            validated_paths.append(cp)

    if not validated_paths:
        if per_req:
            raise RuntimeError("No valid Beryl .bga artifact resolved from BERYL_BGA_PATH / BERYL_BGA_MAP")
        return None

    parse_prefill_tail_spec(os.environ.get("BERYL_PREFILL_TAIL_TOKENS"))
    return path_str if (path_str and path_str in validated_paths) else validated_paths[0]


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


def _advance_seq_prefix(seq: Sequence[int], matched: int, tok: int) -> int:
    """Exact KMP prefix transition matching `backends/cuda/include/beryl/think_boundary.hpp`."""
    n = len(seq)
    if n <= 0:
        return 0
    if matched < 0 or matched >= n:
        matched = 0
    if tok == int(seq[matched]):
        return matched + 1
    for k in range(matched, 0, -1):
        if int(seq[k - 1]) != tok:
            continue
        ok = True
        for i in range(k - 1):
            if int(seq[i]) != int(seq[matched - (k - 1) + i]):
                ok = False
                break
        if ok:
            return k
    return 0


def find_think_close_cut(
    token_ids: Sequence[int],
    think_end_id: int | None,
    think_close_seq: Sequence[int] | None = None,
    prev_matched: int = 0,
) -> tuple[int, int]:
    """Scan `token_ids` (skipping `< 0` padding) for single-token or KMP multi-token `</think>`.

    Returns `(cut_index, new_matched)`:
    - If closed at `token_ids[cut_index]`, returns `(cut_index, 0)`.
    - Otherwise returns `(-1, new_matched)` with updated KMP prefix state for cross-step persistence.
    """
    has_single = think_end_id is not None and int(think_end_id) >= 0
    close_seq = (
        tuple(int(t) for t in think_close_seq)
        if think_close_seq is not None and len(think_close_seq) > 0
        else ()
    )
    if (not has_single and not close_seq) or token_ids is None or len(token_ids) == 0:
        return -1, int(prev_matched) if close_seq else 0
    t_end = int(think_end_id) if has_single else -1
    matched = int(prev_matched)
    seq_n = len(close_seq)
    if matched < 0 or (seq_n > 0 and matched >= seq_n):
        matched = 0
    for idx, tok_raw in enumerate(token_ids):
        tok = int(tok_raw)
        if tok < 0:
            continue
        hit = has_single and tok == t_end
        if not hit and seq_n > 0:
            matched = _advance_seq_prefix(close_seq, matched, tok)
            if matched == seq_n:
                hit = True
        if hit:
            return idx, 0
    return -1, matched if seq_n > 0 else 0


def truncate_spec_tokens_at_think_close(
    accepted_tokens: Sequence[int],
    in_think: bool,
    think_end_id: int | None,
    think_close_seq: Sequence[int] | None = None,
    *,
    prev_matched: int = 0,
) -> tuple[list[int], int, bool]:
    """Truncate speculative draft tokens accepted past `</think>` while `in_think` is active.

    Returns `(truncated_tokens, new_matched, hit_close)`:
    - Preserves cross-step KMP prefix progress even on 1-token steps (skipping `< 0` padding).
    - When `</think>` closes before the last accepted token, keeps tokens up to and including the
      closing boundary so subsequent answer tokens are re-decoded cleanly under `IN_ANSWER`.
    """
    out = [int(t) for t in accepted_tokens]
    if not in_think:
        return out, 0, False
    if not out:
        return out, int(prev_matched), False
    cut, new_matched = find_think_close_cut(
        out,
        think_end_id,
        think_close_seq=think_close_seq,
        prev_matched=prev_matched,
    )
    if cut >= 0:
        if cut < len(out) - 1:
            return out[: cut + 1], 0, True
        return out, 0, True
    return out, new_matched, False


def infer_in_think_reverse(
    prompt_ids: Sequence[int] | None,
    out_ids: Sequence[int] | None,
    think_start_id: int | None,
    think_end_id: int | None,
    think_close_seq: Sequence[int] | None = None,
) -> bool:
    """Determine whether generation is inside an unclosed `<think>` block.

    Supports single-token `think_end_id` (O(distance_from_tail) reverse scan) as well as
    multi-token `think_close_seq` (exact KMP matching, including pure `BERYL_THINK_CLOSE_SEQ`
    without a single-token `think_end_id`).
    """
    has_single = think_end_id is not None and int(think_end_id) >= 0
    close_seq = (
        tuple(int(t) for t in think_close_seq)
        if think_close_seq is not None and len(think_close_seq) > 0
        else ()
    )
    if not has_single and not close_seq:
        return False
    outs = () if out_ids is None else out_ids
    prompts = () if prompt_ids is None else prompt_ids
    t_end = int(think_end_id) if has_single else -1

    if not close_seq:
        if think_start_id is not None:
            for seq in (outs, prompts):
                for idx in range(len(seq) - 1, -1, -1):
                    tok = int(seq[idx])
                    if tok < 0:
                        continue
                    if tok == t_end:
                        return False
                    if tok == think_start_id:
                        return True
            return False
        for idx in range(len(outs) - 1, -1, -1):
            tok = int(outs[idx])
            if tok < 0:
                continue
            if tok == t_end:
                return False
        return True

    # Multi-token closing sequence path (exact KMP forward scan).
    seq_n = len(close_seq)
    if think_start_id is not None:
        in_th = False
        matched = 0
        for seq in (prompts, outs):
            for idx in range(len(seq)):
                tok = int(seq[idx])
                if tok < 0:
                    continue
                if tok == think_start_id:
                    in_th = True
                    matched = 0
                    continue
                if not in_th:
                    continue
                if has_single and tok == t_end:
                    in_th = False
                    matched = 0
                    continue
                matched = _advance_seq_prefix(close_seq, matched, tok)
                if matched == seq_n:
                    in_th = False
                    matched = 0
        return in_th

    # Without a `<think>` start token, treat generated tokens as inside think until closed.
    matched = 0
    for idx in range(len(outs)):
        tok = int(outs[idx])
        if tok < 0:
            continue
        if has_single and tok == t_end:
            return False
        matched = _advance_seq_prefix(close_seq, matched, tok)
        if matched == seq_n:
            return False
    return True


def freeze_request_cache_salt(
    *,
    gate: int,
    digest: str | None,
    existing_salt: str | None = None,
    tokenizer: Any = None,
    prompt_token_ids: Sequence[int] | None = None,
    provenance: str = PROVENANCE_UNKNOWN,
    spec: str | int | None = None,
    stage_sensitive: bool = True,
    has_lowrank: bool = False,
) -> tuple[str, int]:
    """Freeze `(cache_salt, tail_k)` once for a tokenized request.

    - Probe-only `.bga` (`digest is None`) returns `(__beryl_gate:{0|1}__, 0)` with full
      cross-prompt prefix-cache sharing intact.
    - Stage-invariant `.bga` (`stage_sensitive=False` and `has_lowrank=False`, e.g., `StageMask.ALL`
      BGA1/2/3) freezes `tail_k = 0` without `:ph<hash>` so shared system prompts retain 100%
      cross-request Prefix/Radix cache hits even on `/v1/chat/completions`.
    - Stage-sensitive or `BRL1` low-rank `.bga` resolves `tail_k` (`>= 1` when `has_lowrank`),
      stamps `:tk<K>`, and whenever `tail_k > 0` stamps `:ph<sha256(prompt_token_ids)[:12]>`.
    """
    eff_digest = digest or ("brl100000000" if has_lowrank else None)
    if int(gate) == 0 or not eff_digest:
        return compose_cache_salt(gate, digest=None, existing_salt=existing_salt), 0
    if not stage_sensitive and not has_lowrank:
        salt_all = compose_cache_salt(
            gate,
            digest=eff_digest,
            existing_salt=existing_salt,
            prefill_tail_tokens=0,
            prompt_hash=None,
        )
        return salt_all, 0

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
    g_think: int | None = None,
    g_generated: int | None = None,
    think_start_id: int | None = None,
    think_end_id: int | None = None,
    think_close_seq: Sequence[int] | None = None,
) -> list[int]:
    """Assign `g_prefill` / `g_decode` / `g_generated` across an extend chunk of `chunk_len` tokens.

    - Original prompt body positions `pos < orig_len - tail_k` receive `g_prefill`.
    - Trailing template boundary positions `orig_len - tail_k <= pos < orig_len` receive causal
      `g_think` (when inside an unclosed prompt `<think>`) or `g_decode`.
    - Already-generated positions `pos >= orig_len` (e.g. retraction re-prefill) receive their
      exact causal `IN_THINK` / `IN_ANSWER` stage at `pos` when token IDs are available.
    """
    g_gen = g_decode if g_generated is None else int(g_generated)
    g_th = g_gen if g_think is None else int(g_think)
    k_eff = max(0, int(tail_k))
    ext_end = getattr(req, "extend_end", None)
    orig_ids = getattr(req, "origin_input_ids", None)
    if orig_ids is None:
        orig_ids = getattr(req, "origin_input_ids_unpadded", None)
    fill_ids = getattr(req, "fill_ids", None)
    out_ids = getattr(req, "output_ids", None)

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
        out: list[int] = []
        for j in range(chunk_len):
            pos = chunk_start + j
            if pos >= orig_len:
                if think_end_id is not None or think_close_seq:
                    gen_offset = pos - orig_len
                    if out_ids is not None and hasattr(out_ids, "__len__") and gen_offset < len(out_ids):
                        in_th = infer_in_think_reverse(
                            orig_ids,
                            out_ids[: gen_offset + 1],
                            think_start_id,
                            think_end_id,
                            think_close_seq,
                        )
                        out.append(g_th if in_th else g_decode)
                        continue
                    if fill_ids is not None and hasattr(fill_ids, "__len__") and pos < len(fill_ids):
                        in_th = infer_in_think_reverse(
                            fill_ids[: pos + 1], (), think_start_id, think_end_id, think_close_seq
                        )
                        out.append(g_th if in_th else g_decode)
                        continue
                out.append(g_gen)
            elif pos >= boundary:
                if (
                    (think_end_id is not None or think_close_seq)
                    and orig_ids is not None
                    and hasattr(orig_ids, "__len__")
                    and pos < len(orig_ids)
                    and infer_in_think_reverse(
                        orig_ids[: pos + 1], (), think_start_id, think_end_id, think_close_seq
                    )
                ):
                    out.append(g_th)
                else:
                    out.append(g_decode)
            else:
                out.append(g_prefill)
        return out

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


def _expand_target_verify_gates(
    base_in_think: bool,
    draft_tokens: Sequence[int],
    *,
    g_think: int,
    g_answer: int,
    think_start_id: int | None,
    think_end_id: int | None,
    think_close_seq: Sequence[int] | None = None,
    prev_matched: int = 0,
    tree_next_token: Sequence[int] | None = None,
    tree_next_sibling: Sequence[int] | None = None,
) -> list[int]:
    """Compute causal `IN_THINK` / `IN_ANSWER` across `k` speculative verification draft tokens."""
    k = len(draft_tokens)
    close_seq = (
        tuple(int(t) for t in think_close_seq)
        if think_close_seq is not None and len(think_close_seq) > 0
        else ()
    )
    seq_n = len(close_seq)
    close_set = set(close_seq)

    def _step_chain(chain: Sequence[int]) -> list[bool]:
        th = base_in_think
        matched = int(prev_matched) if th and seq_n > 0 else 0
        states: list[bool] = []
        for tok_raw in chain:
            tok = int(tok_raw)
            if think_start_id is not None and tok == think_start_id:
                th = True
                matched = 0
            elif th:
                if think_end_id is not None and tok == think_end_id:
                    th = False
                    matched = 0
                elif seq_n > 0:
                    matched = _advance_seq_prefix(close_seq, matched, tok)
                    if matched == seq_n:
                        th = False
                        matched = 0
            states.append(th)
        return states

    has_boundary = any(
        (think_end_id is not None and int(t) == think_end_id)
        or (think_start_id is not None and int(t) == think_start_id)
        or (int(t) in close_set)
        for t in draft_tokens
    )
    if not has_boundary:
        return [g_think if base_in_think else g_answer] * k

    # Eagle tree speculative verification: reconstruct parent links from child/sibling adjacency.
    if (
        tree_next_token is not None
        and tree_next_sibling is not None
        and len(tree_next_token) == k
        and len(tree_next_sibling) == k
    ):
        parent = [-1] * k
        for u in range(k):
            child = int(tree_next_token[u])
            steps = 0
            while 0 <= child < k and steps < k:
                parent[child] = u
                child = int(tree_next_sibling[child])
                steps += 1
        out_tree: list[int] = []
        for j in range(k):
            chain: list[int] = []
            cur = j
            seen = 0
            while 0 <= cur < k and seen < k:
                chain.append(int(draft_tokens[cur]))
                cur = parent[cur]
                seen += 1
            chain.reverse()
            th = _step_chain(chain)[-1] if chain else base_in_think
            out_tree.append(g_think if th else g_answer)
        return out_tree

    # Linear MTP / multi-token draft chain.
    return [g_think if th else g_answer for th in _step_chain(draft_tokens)]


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
    req_in_think: Sequence[bool] | None = None,
    think_start_id: int | None = None,
    think_end_id: int | None = None,
    think_close_seq: Sequence[int] | None = None,
    req_kmp_matched: Sequence[int] | None = None,
    input_token_ids: Sequence[int] | None = None,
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

    g_answer = int(TokenGate.ENABLE | TokenGate.IN_ANSWER) if encode_stage_bits else int(TokenGate.ENABLE)
    g_think = int(TokenGate.ENABLE | TokenGate.IN_THINK) if encode_stage_bits else int(TokenGate.ENABLE)
    g_prefill = int(TokenGate.ENABLE | TokenGate.IN_PREFILL) if encode_stage_bits else int(TokenGate.ENABLE)

    def _is_think(idx: int) -> bool:
        return bool(encode_stage_bits and req_in_think is not None and idx < len(req_in_think) and req_in_think[idx])

    def _gen_flag(idx: int) -> int:
        return g_think if _is_think(idx) else g_answer

    if is_target_verify:
        s_info = spec_info if spec_info is not None else getattr(batch, "spec_info", None)
        draft_num: int | None = None
        if total_tokens is not None and len(req_gates) > 0 and (total_tokens % len(req_gates)) == 0:
            draft_num = total_tokens // len(req_gates)
        if draft_num is None:
            draft_num = getattr(s_info, "draft_token_num", None) if s_info is not None else None
        k = max(1, int(draft_num or 1))
        has_verify_ids = (
            encode_stage_bits
            and (think_end_id is not None or bool(think_close_seq))
            and input_token_ids is not None
            and len(input_token_ids) == len(req_gates) * k
        )
        r_next_tok = getattr(s_info, "retrive_next_token", None) if s_info is not None else None
        r_next_sib = getattr(s_info, "retrive_next_sibling", None) if s_info is not None else None
        token_gates: list[int] = []
        for idx, g in enumerate(req_gates):
            if not g:
                token_gates.extend([0] * k)
            elif has_verify_ids and (think_end_id is not None or bool(think_close_seq)) and input_token_ids is not None:
                tree_nt = None
                tree_ns = None
                if r_next_tok is not None and r_next_sib is not None:
                    try:
                        row_nt = r_next_tok[idx]
                        row_ns = r_next_sib[idx]
                        tree_nt = row_nt.tolist() if hasattr(row_nt, "tolist") else list(row_nt)
                        tree_ns = row_ns.tolist() if hasattr(row_ns, "tolist") else list(row_ns)
                    except Exception:
                        tree_nt = None
                        tree_ns = None
                prev_m = (
                    int(req_kmp_matched[idx])
                    if req_kmp_matched is not None and idx < len(req_kmp_matched)
                    else 0
                )
                token_gates.extend(
                    _expand_target_verify_gates(
                        _is_think(idx),
                        input_token_ids[idx * k : (idx + 1) * k],
                        g_think=g_think,
                        g_answer=g_answer,
                        think_start_id=think_start_id,
                        think_end_id=think_end_id,
                        think_close_seq=think_close_seq,
                        prev_matched=prev_m,
                        tree_next_token=tree_nt,
                        tree_next_sibling=tree_ns,
                    )
                )
            else:
                token_gates.extend([_gen_flag(idx)] * k)
        return req_gates, token_gates

    if is_decode:
        return req_gates, [_gen_flag(idx) if g else 0 for idx, g in enumerate(req_gates)]

    extend_lens = getattr(batch, "extend_lens", None)
    if extend_lens is not None and len(extend_lens) == len(req_gates):
        token_gates = []
        for idx, (r, g, ln) in enumerate(zip(reqs, req_gates, extend_lens, strict=True)):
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
                    _build_prefill_chunk_gates(
                        r,
                        n,
                        tail_k=tail_k,
                        g_prefill=g_prefill,
                        g_decode=g_answer,
                        g_think=g_think,
                        g_generated=_gen_flag(idx),
                        think_start_id=think_start_id,
                        think_end_id=think_end_id,
                        think_close_seq=think_close_seq,
                    )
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
            reqs[0],
            n,
            tail_k=tail_k,
            g_prefill=g_prefill,
            g_decode=g_answer,
            g_think=g_think,
            g_generated=_gen_flag(0),
            think_start_id=think_start_id,
            think_end_id=think_end_id,
            think_close_seq=think_close_seq,
        )

    return req_gates, [_gen_flag(idx) if g else 0 for idx, g in enumerate(req_gates)]


def build_lowrank_rows_for_batch(
    batch: Any,
    req_gates: Sequence[int] | None = None,
    *,
    total_tokens: int | None = None,
    default_gate: int = 0,
    forward_mode: Any = None,
    spec_info: Any = None,
) -> tuple[list[str | None], list[bool]]:
    """Expand `ScheduleBatch` into `(row_req_ids, row_is_prompt_boundary)` for `BRL1` execution."""
    reqs = getattr(batch, "reqs", None) or []
    if not reqs:
        return [], []
    if req_gates is None:
        req_gates = [
            parse_cache_salt_gate(getattr(r, "cache_salt", None), default_gate=default_gate)
            for r in reqs
        ]
    if not req_gates:
        return [], []
    rids = [str(getattr(r, "rid", idx)) for idx, r in enumerate(reqs)]

    fwd_mode = forward_mode if forward_mode is not None else getattr(batch, "forward_mode", None)
    if fwd_mode is not None and hasattr(fwd_mode, "is_idle") and fwd_mode.is_idle():
        return [], []

    is_decode = bool(fwd_mode is not None and hasattr(fwd_mode, "is_decode") and fwd_mode.is_decode())
    is_target_verify = bool(
        fwd_mode is not None and hasattr(fwd_mode, "is_target_verify") and fwd_mode.is_target_verify()
    )

    if is_target_verify:
        draft_num: int | None = None
        if total_tokens is not None and len(req_gates) > 0 and (total_tokens % len(req_gates)) == 0:
            draft_num = total_tokens // len(req_gates)
        if draft_num is None:
            s_info = spec_info if spec_info is not None else getattr(batch, "spec_info", None)
            draft_num = getattr(s_info, "draft_token_num", None) if s_info is not None else None
        k = max(1, int(draft_num or 1))
        row_ids: list[str | None] = []
        for rid, g in zip(rids, req_gates):
            row_ids.extend([rid if g else None] * k)
        return row_ids, [False] * len(row_ids)

    if is_decode:
        return [rid if g else None for rid, g in zip(rids, req_gates)], [False] * len(rids)

    def _expand_prefill_req(req: Any, rid: str, chunk_len: int) -> tuple[list[str | None], list[bool]]:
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
            bnd_pos = max(0, orig_len - 1)
            out_rids: list[str | None] = []
            out_bnds: list[bool] = []
            for j in range(chunk_len):
                pos = chunk_start + j
                if pos < bnd_pos:
                    out_rids.append(None)
                    out_bnds.append(False)
                elif pos == bnd_pos:
                    out_rids.append(rid)
                    out_bnds.append(True)
                else:
                    out_rids.append(rid)
                    out_bnds.append(False)
            return out_rids, out_bnds

        if _is_middle_prefill_chunk(req) or chunk_len <= 0:
            return [None] * chunk_len, [False] * chunk_len
        return ([None] * (chunk_len - 1)) + [rid], ([False] * (chunk_len - 1)) + [True]

    extend_lens = getattr(batch, "extend_lens", None)
    if extend_lens is not None and len(extend_lens) == len(req_gates):
        all_rids: list[str | None] = []
        all_bnds: list[bool] = []
        for r, rid, g, ln in zip(reqs, rids, req_gates, extend_lens, strict=True):
            n = int(ln.item()) if hasattr(ln, "item") else int(ln)
            if n <= 0:
                continue
            if not g:
                all_rids.extend([None] * n)
                all_bnds.extend([False] * n)
            else:
                rr, bb = _expand_prefill_req(r, rid, n)
                all_rids.extend(rr)
                all_bnds.extend(bb)
        return all_rids, all_bnds

    if total_tokens is not None and len(req_gates) == 1:
        n = int(total_tokens)
        if not req_gates[0]:
            return [None] * n, [False] * n
        return _expand_prefill_req(reqs[0], rids[0], n)

    return [rid if g else None for rid, g in zip(rids, req_gates)], [False] * len(rids)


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
