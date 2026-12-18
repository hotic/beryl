"""Zero-fork oMLX (jundot/omlx) integration: multi-model attachment, RAM/SSD prefix-cache salting, and HTTP gate middleware."""

from __future__ import annotations

from contextvars import ContextVar
import importlib.abc
import importlib.machinery
import json
import logging
import os
from pathlib import Path
import sys
from typing import Any, Callable, Optional, Tuple

from beryl.bundle import load_bundle, probe_artifact_geometry
from beryl.http_gate import GateProtocolError, resolve_http_gate
from .bop_sidecar import infer_mlx_in_think
from .hooks import (
    _extract_row_offsets,
    _wrap_loader_fn,
    get_sidecar_for_cache,
    install_mlx_hooks,
    parse_bga_map,
    patch_mlx_lm_generate,
    wrap_mlx_lm_api_handler,
    wrap_mlx_lm_response_generator,
)
from .sidecar import (
    ForwardStepContext,
    MLXBgaSidecar,
    env_bool,
    get_request_gate,
    reset_batch_row_gates,
    reset_batch_row_in_think,
    reset_forward_context_resolver,
    reset_forward_fail_closed,
    reset_request_gate,
    reset_request_in_think,
    set_batch_row_gates,
    set_batch_row_in_think,
    set_forward_context_resolver,
    set_forward_fail_closed,
    set_request_gate,
    set_request_in_think,
)

logger = logging.getLogger("beryl.omlx")

# Dynamic phase signal set while oMLX's `batch_generator` executes forwards.
_OMLX_STEP_PHASE: ContextVar[Optional[str]] = ContextVar("beryl_omlx_step_phase", default=None)
_FINISHED_STATUSES = frozenset({"finished", "aborted", "cancelled", "canceled", "completed", "stopped"})
_BLOCKED_MODULE_ROOTS = ("mlx_lm", "mlx_vlm", "omlx")


def _wrap_compute_block_hash(orig_fn: Callable) -> Callable:
    """Wrap `omlx.cache.paged_cache.compute_block_hash` to isolate RAM/SSD KV blocks per sidecar & gate."""
    if getattr(orig_fn, "_beryl_wrapped", False):
        return orig_fn

    def _salted_compute_block_hash(
        parent_hash,
        token_ids,
        extra_keys: Optional[Tuple[Any, ...]] = None,
        model_name: Optional[str] = None,
    ):
        sidecar = get_sidecar_for_cache(model_name)
        if sidecar is not None:
            has_beryl_salt = bool(
                extra_keys and any(isinstance(k, str) and k.startswith("__beryl_gate:") for k in extra_keys)
            )
            if not has_beryl_salt:
                salt = sidecar.cache_salt()
                extra_keys = (salt,) if extra_keys is None else (tuple(extra_keys) + (salt,))
        return orig_fn(parent_hash, token_ids, extra_keys=extra_keys, model_name=model_name)

    _salted_compute_block_hash._beryl_wrapped = True
    _salted_compute_block_hash._beryl_orig = orig_fn
    return _salted_compute_block_hash


class BerylOMLXMiddleware:
    """Fail-closed ASGI middleware for oMLX's FastAPI/Starlette server.

    Delegates parsing to the shared `beryl.http_gate.resolve_http_gate` protocol:
    accepts `X-Beryl-Gate` header OR JSON body `beryl_gate` (0 or 1), rejects invalid
    or conflicting controls with HTTP 400, strips `beryl_gate` before upstream Pydantic
    validation, and propagates the gate via ContextVar to layer execution and KV cache salting.
    """

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return

        path = scope.get("path", "")
        method = scope.get("method", "").upper()
        new_receive = receive
        payload: Optional[dict[str, Any]] = None
        raw_body = b""
        is_gen_post = method == "POST" and any(
            path.endswith(suffix)
            for suffix in ("/chat/completions", "/completions", "/messages", "/responses")
        )
        if is_gen_post:
            chunks = []
            while True:
                msg = await receive()
                if msg.get("type") == "http.disconnect":
                    await self.app(scope, receive, send)
                    return
                chunks.append(msg.get("body", b""))
                if not msg.get("more_body", False):
                    break
            raw_body = b"".join(chunks)
            if raw_body:
                try:
                    decoded = json.loads(raw_body)
                    if isinstance(decoded, dict):
                        payload = decoded
                except Exception:
                    payload = None

        try:
            gate, mutated = resolve_http_gate(
                scope.get("headers", ()),
                payload,
                strip_control_fields=True,
            )
        except GateProtocolError as exc:
            await _send_json_error(send, 400, str(exc))
            return

        if is_gen_post:
            out_body = json.dumps(payload).encode("utf-8") if (mutated and payload is not None) else raw_body
            delivered = False

            async def _replay_receive():
                nonlocal delivered
                if not delivered:
                    delivered = True
                    return {"type": "http.request", "body": out_body, "more_body": False}
                # Delegate subsequent polls to the real ASGI receive so StreamingResponse disconnect watchers work.
                return await receive()

            new_receive = _replay_receive

        tok = set_request_gate(gate)
        try:
            await self.app(scope, new_receive, send)
        finally:
            reset_request_gate(tok)


async def _send_json_error(send, status: int, detail: str) -> None:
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


def install_omlx_hooks() -> list[str]:
    """Install zero-fork hooks into `oMLX` (model loading, RAM/SSD cache salting, and HTTP gate)."""
    installed = install_mlx_hooks()

    # 1. Hook oMLX's own model loader wrapper (`lm_load_compat`).
    try:
        import omlx.utils.model_loading as omlx_ml

        for attr in ("lm_load_compat", "vlm_load_compat"):
            fn = getattr(omlx_ml, attr, None)
            if callable(fn) and not getattr(fn, "_beryl_wrapped", False):
                setattr(omlx_ml, attr, _wrap_loader_fn(fn))
                installed.append(f"omlx.utils.model_loading.{attr}")
    except Exception:
        pass

    # 2. Hook oMLX's RAM + SSD Paged Prefix Cache block hashing for strict KV isolation.
    salted_hash = None
    try:
        import omlx.cache.paged_cache as omlx_pc

        orig = getattr(omlx_pc, "compute_block_hash", None)
        if callable(orig):
            salted_hash = _wrap_compute_block_hash(orig)
            omlx_pc.compute_block_hash = salted_hash
            installed.append("omlx.cache.paged_cache.compute_block_hash")
    except Exception:
        pass

    if salted_hash is not None:
        for mod_name in ("omlx.cache.prefix_cache", "omlx.cache.paged_ssd_cache"):
            try:
                mod = __import__(mod_name, fromlist=["*"])
                if hasattr(mod, "compute_block_hash"):
                    setattr(mod, "compute_block_hash", salted_hash)
                    installed.append(f"{mod_name}.compute_block_hash")
            except Exception:
                pass

    # 3. Install per-request ASGI middleware on oMLX's FastAPI server app when enabled.
    if env_bool("BERYL_PER_REQUEST", False):
        try:
            import omlx.server as omlx_srv

            app = getattr(omlx_srv, "app", None)
            if app is not None and hasattr(app, "add_middleware") and not getattr(app, "_beryl_mw_installed", False):
                app.add_middleware(BerylOMLXMiddleware)
                setattr(app, "_beryl_mw_installed", True)
                installed.append("omlx.server.app.BerylOMLXMiddleware")
        except Exception:
            pass

    if installed:
        logger.info("beryl-omlx: installed hooks: %s", ", ".join(installed))
    return installed


_WATCHED_MODULES = frozenset(
    {
        "mlx_lm",
        "mlx_lm.utils",
        "mlx_lm.generate",
        "mlx_lm.server",
        "mlx_vlm",
        "mlx_vlm.utils",
        "mlx_vlm.generate",
        "omlx.utils.model_loading",
        "omlx.cache.paged_cache",
        "omlx.cache.prefix_cache",
        "omlx.cache.paged_ssd_cache",
        "omlx.request",
        "omlx.scheduler",
        "omlx.server",
    }
)


def _resolve_omlx_req_id(req: Any) -> str:
    """Resolve and cache a stable string request ID for an oMLX Request object."""
    cached = getattr(req, "_beryl_req_id", None)
    if isinstance(cached, str) and cached:
        return cached
    for attr in ("request_id", "rid", "uid"):
        val = getattr(req, attr, None)
        if val is not None:
            s = str(val).strip()
            if s:
                try:
                    setattr(req, "_beryl_req_id", s)
                except Exception:
                    pass
                return s
    rid = f"omlx_{id(req)}"
    try:
        setattr(req, "_beryl_req_id", rid)
    except Exception:
        pass
    return rid


def _patch_mlx_lm_server(module: Any) -> list[str]:
    patched: list[str] = []
    if env_bool("BERYL_PER_REQUEST", False):
        if wrap_mlx_lm_api_handler(getattr(module, "APIHandler", None)):
            patched.append("mlx_lm.server.APIHandler.do_POST")

    if wrap_mlx_lm_response_generator(getattr(module, "ResponseGenerator", None)):
        patched.append("mlx_lm.server.ResponseGenerator")
    return patched


def _patch_omlx_request(module: Any) -> list[str]:
    patched: list[str] = []
    req_cls = getattr(module, "Request", None)
    if req_cls is None or getattr(req_cls, "_beryl_req_wrapped", False):
        return patched

    # Capture per-request gate and stable req_id on the FastAPI asyncio task when Request is instantiated.
    # Wrap `__init__` directly so both dataclasses (with or without `__post_init__`) and plain classes work.
    orig_init = req_cls.__init__

    def _beryl_init(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        if not hasattr(self, "_beryl_gate"):
            self._beryl_gate = get_request_gate()
        if not hasattr(self, "_beryl_req_id"):
            _resolve_omlx_req_id(self)

    req_cls.__init__ = _beryl_init

    # Inject per-request Beryl cache salt into oMLX's official extra_keys prefix-cache path.
    orig_prop = getattr(req_cls, "vlm_extra_keys_for_cache", None)

    @property
    def _beryl_vlm_extra_keys_for_cache(self):
        base = orig_prop.fget(self) if isinstance(orig_prop, property) and orig_prop.fget else None
        sidecar = get_sidecar_for_cache(getattr(self, "model_name", None))
        if sidecar is None:
            return base
        gate = getattr(self, "_beryl_gate", None)
        if gate is None:
            gate = 1 if sidecar.default_enabled else 0
        raw_p = getattr(self, "prompt_token_ids", None)
        p_ids = list(raw_p) if isinstance(raw_p, (list, tuple)) else None
        salt = sidecar.cache_salt(gate=gate, prompt_token_ids=p_ids)
        if base is None:
            return (salt,)
        if salt in base:
            return base
        return tuple(base) + (salt,)

    req_cls.vlm_extra_keys_for_cache = _beryl_vlm_extra_keys_for_cache
    req_cls._beryl_req_wrapped = True
    patched.append("omlx.request.Request")
    return patched


def _is_req_finished(req: Any) -> bool:
    is_fin = getattr(req, "is_finished", None)
    if callable(is_fin):
        try:
            if bool(is_fin()):
                return True
        except Exception:
            pass
    if getattr(req, "finished", False) is True:
        return True
    status = getattr(req, "status", None)
    if status is not None:
        st_name = str(getattr(status, "name", status)).strip().lower()
        if st_name in _FINISHED_STATUSES:
            return True
    return False


def _extract_prefill_entries(sched: Any) -> list[tuple[Any, Any]]:
    entries: list[tuple[Any, Any]] = []
    prefill_states = getattr(sched, "_prefill_states", None)
    if isinstance(prefill_states, dict) and prefill_states:
        for st in prefill_states.values():
            req = getattr(st, "request", None)
            if req is not None:
                entries.append((req, st))
    return entries


def _extract_bg_batch_uids(bg: Any, bsz: Optional[int], seqlen: int) -> tuple[Optional[list[Any]], Optional[str]]:
    """Probe upstream oMLX / mlx-lm BatchGenerator for active batch UIDs (`_generation_batch`, `_prompt_batch`, `active_batch`)."""
    if bg is None:
        return None, None
    order = (
        (("_prompt_batch", "prompt"), ("_generation_batch", "generation"), ("active_batch", "active"))
        if seqlen > 1
        else (("_generation_batch", "generation"), ("_prompt_batch", "prompt"), ("active_batch", "active"))
    )
    fallback: tuple[Optional[list[Any]], Optional[str]] = (None, None)
    for attr, kind in order:
        batch = getattr(bg, attr, None)
        if batch is None:
            continue
        uids = getattr(batch, "uids", None)
        if uids is None:
            continue
        uid_list = list(uids)
        if not uid_list:
            continue
        if bsz is None or len(uid_list) == bsz:
            return uid_list, kind
        if fallback[0] is None:
            fallback = (uid_list, kind)
    return fallback


def _collect_candidate_requests(sched: Any) -> list[Any]:
    seen_ids: set[int] = set()
    out: list[Any] = []

    def _add(req: Any) -> None:
        if req is None:
            return
        oid = id(req)
        if oid not in seen_ids:
            seen_ids.add(oid)
            out.append(req)

    for attr in ("running", "requests", "waiting", "paused", "swapped"):
        container = getattr(sched, attr, None)
        if not container:
            continue
        items = container.values() if isinstance(container, dict) else container
        for r in items:
            _add(r)
    for req, _st in _extract_prefill_entries(sched):
        _add(req)
    return out


def _resolve_decode_reqs_strict(
    sched: Any,
    *,
    bsz: Optional[int] = None,
    seqlen: int = 1,
) -> tuple[list[Any], Optional[str], bool]:
    """Map BatchGenerator active UIDs to Request objects; fail closed on any unmapped UID.

    Priority matches upstream `jundot/omlx`:
    1. `sched.uid_to_request_id` + `sched.requests` (or candidate request_id index)
    2. `request.batch_uid`
    3. `request.uid` / `request.request_id` / `request.rid` / `request._beryl_req_id`
    """
    running = getattr(sched, "running", None)
    running_reqs = (
        list(running.values()) if isinstance(running, dict) else list(running)
    ) if running else []

    bg = getattr(sched, "batch_generator", None)
    uids, batch_kind = _extract_bg_batch_uids(bg, bsz, seqlen)
    if uids is not None:
        if bsz is not None and len(uids) != bsz:
            return [], batch_kind, True

        candidates = _collect_candidate_requests(sched)
        uid_to_req_id = getattr(sched, "uid_to_request_id", None)
        sched_requests = getattr(sched, "requests", None)

        by_req_id: dict[Any, Any] = {}
        by_batch_uid: dict[Any, Any] = {}
        by_other_id: dict[Any, Any] = {}
        if isinstance(sched_requests, dict):
            for k, r in sched_requests.items():
                if r is not None:
                    by_req_id[k] = r
                    by_req_id[str(k)] = r
        for r in candidates:
            b_uid = getattr(r, "batch_uid", None)
            if b_uid is not None:
                by_batch_uid[b_uid] = r
                by_batch_uid[str(b_uid)] = r
            for attr in ("request_id", "rid", "_beryl_req_id"):
                val = getattr(r, attr, None)
                if val is not None:
                    by_req_id.setdefault(val, r)
                    by_req_id.setdefault(str(val), r)
            for attr in ("uid", "request_id", "rid", "_beryl_req_id"):
                val = getattr(r, attr, None)
                if val is not None:
                    by_other_id.setdefault(val, r)
                    by_other_id.setdefault(str(val), r)

        ordered: list[Any] = []
        for u in uids:
            matched = None
            if isinstance(uid_to_req_id, dict):
                rid = uid_to_req_id.get(u)
                if rid is None:
                    rid = uid_to_req_id.get(str(u))
                if rid is not None:
                    matched = by_req_id.get(rid)
                    if matched is None:
                        matched = by_req_id.get(str(rid))
            if matched is None:
                matched = by_batch_uid.get(u)
                if matched is None:
                    matched = by_batch_uid.get(str(u))
            if matched is None:
                matched = by_other_id.get(u)
                if matched is None:
                    matched = by_other_id.get(str(u))
            if matched is None:
                # Fail closed: never silently fall back to `running` order when a UID cannot be mapped!
                return [], batch_kind, True
            ordered.append(matched)
        return ordered, batch_kind, False

    if bsz is not None and running_reqs and len(running_reqs) != bsz:
        return [], None, True
    return running_reqs, None, False


def _req_output_len(req: Any) -> int:
    for attr in ("output_token_ids", "generated_tokens", "output_tokens"):
        seq = getattr(req, attr, None)
        if seq is not None and hasattr(seq, "__len__"):
            return int(len(seq))
    n = getattr(req, "num_generated_tokens", None)
    if isinstance(n, int) and n >= 0:
        return n
    return 0


def _make_fail_closed_context(bsz: int) -> ForwardStepContext:
    n = max(1, int(bsz))
    return ForwardStepContext(
        request_gate=0,
        batch_row_gates=(0,) * n if n > 1 else None,
        request_in_think=False,
        batch_row_in_think=(False,) * n if n > 1 else None,
        batch_req_ids=None,
        batch_is_prompt_boundary=(False,) * n,
        batch_sample_valid=(False,) * n,
        is_prefill=False,
        fail_closed=True,
    )


def _collect_active_req_ids(sched: Any) -> set[str]:
    active: set[str] = set()
    for req, _st in _extract_prefill_entries(sched):
        if not _is_req_finished(req):
            active.add(_resolve_omlx_req_id(req))
    for attr in ("running", "requests", "waiting", "paused", "swapped"):
        container = getattr(sched, attr, None)
        if not container:
            continue
        items = container.values() if isinstance(container, dict) else container
        for req in items:
            if req is not None and not _is_req_finished(req):
                active.add(_resolve_omlx_req_id(req))
    return active


def _collect_finished_from_step_output(step_output: Any) -> set[str]:
    done: set[str] = set()
    if step_output is None:
        return done
    for attr in ("finished_requests", "completed_requests", "aborted_requests"):
        items = getattr(step_output, attr, None)
        if items:
            for r in items:
                if isinstance(r, str):
                    done.add(r)
                elif r is not None:
                    done.add(_resolve_omlx_req_id(r))
    for attr in ("finished_req_ids", "aborted_req_ids", "completed_req_ids"):
        ids = getattr(step_output, attr, None)
        if ids:
            for rid in ids:
                if rid is not None:
                    done.add(str(rid))
    if isinstance(step_output, (list, tuple)):
        for item in step_output:
            if item is not None and _is_req_finished(item):
                done.add(_resolve_omlx_req_id(item))
    return done


def _is_prefill_final_chunk(
    req: Any,
    prefill_state: Any,
    seqlen: int,
    cache_offset: Optional[int],
) -> bool:
    """Return True iff this prefill forward contains the final prompt boundary token `len(P) - 1`."""
    for holder in (prefill_state, req):
        if holder is None:
            continue
        for flag_attr in ("is_prompt_boundary", "is_final_chunk", "is_last_chunk"):
            val = getattr(holder, flag_attr, None)
            if isinstance(val, bool):
                return val
        more = getattr(holder, "has_more_chunks", None)
        if isinstance(more, bool):
            return not more

    total: Optional[int] = None
    for holder in (prefill_state, req):
        if holder is None:
            continue
        for len_attr in ("total_tokens", "total_prompt_tokens", "prompt_len", "num_prompt_tokens"):
            val = getattr(holder, len_attr, None)
            if isinstance(val, int) and val > 0:
                total = val
                break
        if total is not None:
            break
    if total is None:
        for holder in (prefill_state, req):
            if holder is None:
                continue
            for seq_attr in ("prompt_token_ids", "prompt_tokens", "tokens"):
                seq = getattr(holder, seq_attr, None)
                if seq is not None and hasattr(seq, "__len__") and len(seq) > 0:
                    total = int(len(seq))
                    break
            if total is not None:
                break

    if prefill_state is not None and total is not None:
        chunk_end = getattr(prefill_state, "chunk_end", None)
        if isinstance(chunk_end, int):
            return chunk_end >= total

    cursor: Optional[int] = None
    for holder in (prefill_state, req):
        if holder is None:
            continue
        for cur_attr in (
            "processed_tokens",
            "num_processed_tokens",
            "prefill_offset",
            "chunk_offset",
            "offset",
            "num_computed_tokens",
        ):
            val = getattr(holder, cur_attr, None)
            if isinstance(val, int) and val >= 0:
                cursor = val
                break
        if cursor is not None:
            break
    if cursor is None and cache_offset is not None:
        cursor = cache_offset

    if total is not None:
        base = cursor if cursor is not None else 0
        return (base + max(0, seqlen)) >= total

    if prefill_state is not None:
        rem = getattr(prefill_state, "remaining_tokens", None)
        if isinstance(rem, int):
            return seqlen >= rem
        if rem is not None and hasattr(rem, "__len__"):
            rem_len = len(rem)
            return rem_len == 0 or seqlen >= rem_len

    return True


def _match_single_prefill_entry(
    entries: list[tuple[Any, Any]],
    inp: Any,
    cache: Any,
) -> Optional[list[tuple[Any, Any]]]:
    if len(entries) <= 1:
        return entries
    if cache is not None:
        matches = [
            e
            for e in entries
            if getattr(e[1], "prompt_cache", None) is cache or getattr(e[1], "cache", None) is cache
        ]
        if len(matches) == 1:
            return matches
    if inp is not None and hasattr(inp, "tolist"):
        try:
            raw = inp.tolist()
            toks = raw[0] if (isinstance(raw, list) and raw and isinstance(raw[0], list)) else raw
            if isinstance(toks, list) and toks and isinstance(toks[0], int):
                seqlen = len(toks)
                tok_matches: list[tuple[Any, Any]] = []
                for req, st in entries:
                    p_seq = (
                        getattr(st, "prompt_tokens", None)
                        or getattr(req, "prompt_token_ids", None)
                        or getattr(req, "tokens", None)
                    )
                    if p_seq is None:
                        continue
                    cur = 0
                    for attr in ("processed_tokens", "num_processed_tokens", "prefill_offset", "offset"):
                        v = getattr(st, attr, None)
                        if isinstance(v, int) and v >= 0:
                            cur = v
                            break
                    if list(p_seq[cur : cur + seqlen]) == toks:
                        tok_matches.append((req, st))
                if len(tok_matches) == 1:
                    return tok_matches
        except Exception:
            pass
    return None


def _patch_omlx_scheduler(module: Any) -> list[str]:
    patched: list[str] = []
    sched_cls = getattr(module, "Scheduler", None)
    if sched_cls is None or getattr(sched_cls, "_beryl_sched_wrapped", False):
        return patched

    orig_step = getattr(sched_cls, "step", None)
    if not callable(orig_step):
        return patched

    def _resolve_req_gate(req: Any, default_gate: int) -> int:
        g = getattr(req, "_beryl_gate", None)
        return default_gate if g is None else (1 if g else 0)

    def _infer_omlx_req_in_think(req: Any, sidecar: MLXBgaSidecar) -> bool:
        t_start, t_end = sidecar.think_token_ids
        if t_end is None:
            return False
        p_toks = getattr(req, "prompt_token_ids", None) or getattr(req, "tokens", None) or ()
        o_toks = getattr(req, "output_token_ids", None) or getattr(req, "generated_tokens", None) or ()
        combined = list(p_toks) + list(o_toks)
        return infer_mlx_in_think(combined, t_start, t_end, assume_in_think=False)

    def _has_boundary_seen(req: Any, rid: str, boundary_seen: set[str]) -> bool:
        return (rid in boundary_seen) or bool(getattr(req, "_beryl_boundary_seen", False))

    def _mark_boundary_seen(req: Any, rid: str, boundary_seen: set[str]) -> None:
        boundary_seen.add(rid)
        try:
            setattr(req, "_beryl_boundary_seen", True)
        except Exception:
            pass

    def _build_phase_context(
        entries: list[tuple[Any, Any]],
        sidecar: MLXBgaSidecar,
        default_g: int,
        *,
        is_prefill: bool,
        seqlen: int,
        boundary_seen: set[str],
        mark_boundary: bool,
        cache: Any = None,
    ) -> Optional[ForwardStepContext]:
        if not entries:
            return None
        reqs = [r for r, _ in entries]
        bsz = len(reqs)
        req_ids = tuple(_resolve_omlx_req_id(r) for r in reqs)
        thinks = tuple(_infer_omlx_req_in_think(r, sidecar) for r in reqs)
        req_th = thinks[0] if bsz == 1 else any(thinks)
        row_ths = None if bsz == 1 else thinks

        cache_offsets: Optional[list[int]] = None
        if cache is not None:
            cache0 = cache[0] if (isinstance(cache, (list, tuple)) and len(cache) > 0) else cache
            if cache0 is not None and hasattr(cache0, "offset"):
                cache_offsets = _extract_row_offsets(cache0, bsz)

        if is_prefill:
            bnd_list: list[bool] = []
            for i, (r, st) in enumerate(entries):
                is_fin = _is_prefill_final_chunk(
                    r,
                    st,
                    seqlen,
                    cache_offsets[i] if cache_offsets is not None else None,
                )
                bnd_list.append(is_fin)
                if is_fin and mark_boundary:
                    _mark_boundary_seen(r, req_ids[i], boundary_seen)
            bnds = tuple(bnd_list)
            sample_valids = bnds
        else:
            # In upstream `jundot/omlx`, external chunked prefill runs `tokens[:-1]` and inserts
            # `last_token = tokens[-1:]` into `BatchGenerator`. Its first `seqlen == 1` step
            # (with `output_tokens == []` and not yet `_beryl_boundary_seen`) IS the prompt boundary!
            bnd_list = []
            for i, (r, _st) in enumerate(entries):
                is_first_last_tok = (
                    seqlen == 1
                    and not _has_boundary_seen(r, req_ids[i], boundary_seen)
                    and _req_output_len(r) == 0
                )
                bnd_list.append(is_first_last_tok)
                if is_first_last_tok and mark_boundary:
                    _mark_boundary_seen(r, req_ids[i], boundary_seen)
            bnds = tuple(bnd_list)
            sample_valids = (True,) * bsz

        if not sidecar.per_request:
            req_g = 1 if sidecar.default_enabled else 0
            row_gs = None
        else:
            gates = tuple(_resolve_req_gate(r, default_g) for r in reqs)
            if len(set(gates)) == 1:
                req_g = gates[0]
                row_gs = None
            else:
                req_g = 1
                row_gs = gates

        return ForwardStepContext(
            request_gate=req_g,
            batch_row_gates=row_gs,
            request_in_think=req_th,
            batch_row_in_think=row_ths,
            batch_req_ids=req_ids,
            batch_is_prompt_boundary=bnds,
            batch_sample_valid=sample_valids,
            is_prefill=is_prefill,
        )

    def _maybe_wrap_batch_generator(bg: Any) -> None:
        if bg is None or getattr(bg, "_beryl_omlx_bg_wrapped", False):
            return
        for m_name in ("next", "next_generated", "_next"):
            orig_m = getattr(bg, m_name, None)
            if callable(orig_m):
                def _wrapped_m(*m_args, _orig=orig_m, **m_kwargs):
                    tok = _OMLX_STEP_PHASE.set("batch_gen")
                    try:
                        return _orig(*m_args, **m_kwargs)
                    finally:
                        _OMLX_STEP_PHASE.reset(tok)

                setattr(bg, m_name, _wrapped_m)
        setattr(bg, "_beryl_omlx_bg_wrapped", True)

    def _beryl_step(self, *args, **kwargs):
        sidecar = getattr(getattr(self, "model", None), "_beryl_sidecar", None) or get_sidecar_for_cache(
            getattr(self, "model_name", None)
        )
        if sidecar is None:
            return orig_step(self, *args, **kwargs)

        tracked: Optional[set[str]] = getattr(self, "_beryl_tracked_req_ids", None)
        if tracked is None:
            tracked = set()
            setattr(self, "_beryl_tracked_req_ids", tracked)
        boundary_seen: Optional[set[str]] = getattr(self, "_beryl_boundary_seen", None)
        if boundary_seen is None:
            boundary_seen = set()
            setattr(self, "_beryl_boundary_seen", boundary_seen)
        tracked.update(_collect_active_req_ids(self))

        default_g = 1 if sidecar.default_enabled else 0
        prefill_entries = _extract_prefill_entries(self)
        decode_reqs, decode_kind, decode_failed = _resolve_decode_reqs_strict(self, bsz=None, seqlen=1)
        waiting = getattr(self, "waiting", None)
        waiting_entries = (
            [(r, None) for r in list(waiting)[:1]]
            if (not prefill_entries and not decode_reqs and not decode_failed and waiting)
            else []
        )

        # Baseline ContextVars for the first active phase (never marks boundary_seen until forward executes).
        if prefill_entries:
            init_ctx = _build_phase_context(
                prefill_entries,
                sidecar,
                default_g,
                is_prefill=True,
                seqlen=1,
                boundary_seen=boundary_seen,
                mark_boundary=False,
            )
        elif decode_failed:
            init_ctx = _make_fail_closed_context(1)
        elif decode_reqs:
            init_ctx = _build_phase_context(
                [(r, None) for r in decode_reqs],
                sidecar,
                default_g,
                is_prefill=(decode_kind == "prompt"),
                seqlen=1,
                boundary_seen=boundary_seen,
                mark_boundary=False,
            )
        else:
            init_ctx = _build_phase_context(
                waiting_entries,
                sidecar,
                default_g,
                is_prefill=True,
                seqlen=1,
                boundary_seen=boundary_seen,
                mark_boundary=False,
            )

        forward_counter = [0]
        _maybe_wrap_batch_generator(getattr(self, "batch_generator", None))

        def _resolve_for_forward(inp: Any, cache: Any = None) -> Optional[ForwardStepContext]:
            _maybe_wrap_batch_generator(getattr(self, "batch_generator", None))
            bsz = 1
            seqlen = 1
            shape = getattr(inp, "shape", None)
            if isinstance(shape, (tuple, list)):
                if len(shape) >= 2:
                    bsz = int(shape[0])
                    seqlen = int(shape[1])
                elif len(shape) == 1:
                    bsz = 1
                    seqlen = int(shape[0])

            cur_pre = _extract_prefill_entries(self)
            cur_dec, bg_kind, bg_failed = _resolve_decode_reqs_strict(self, bsz=bsz, seqlen=seqlen)
            cur_wait = [(r, None) for r in list(getattr(self, "waiting", None) or ())[:1]]

            fwd_idx = forward_counter[0]
            forward_counter[0] = fwd_idx + 1
            phase = _OMLX_STEP_PHASE.get()

            chosen_is_prefill = False
            chosen: list[tuple[Any, Any]]
            if phase == "batch_gen":
                if bg_failed:
                    return _make_fail_closed_context(bsz)
                if cur_dec:
                    chosen = [(r, None) for r in cur_dec]
                    chosen_is_prefill = (bg_kind == "prompt") or (seqlen > 1)
                else:
                    return _make_fail_closed_context(bsz)
            elif phase == "prefill" and cur_pre:
                chosen = cur_pre
                chosen_is_prefill = True
            elif cur_pre and (cur_dec or bg_failed):
                if seqlen > 1 and (len(cur_pre) == bsz or bsz == 1):
                    chosen = cur_pre
                    chosen_is_prefill = True
                elif seqlen == 1 and not bg_failed and len(cur_dec) == bsz and len(cur_pre) != bsz:
                    chosen = [(r, None) for r in cur_dec]
                    chosen_is_prefill = bg_kind == "prompt"
                elif seqlen == 1 and len(cur_pre) == bsz and (bg_failed or len(cur_dec) != bsz):
                    chosen = cur_pre
                    chosen_is_prefill = True
                else:
                    # In oMLX Scheduler.step(), chunked prefill runs before batch_generator decode.
                    if fwd_idx == 0:
                        chosen = cur_pre
                        chosen_is_prefill = True
                    elif bg_failed:
                        return _make_fail_closed_context(bsz)
                    else:
                        chosen = [(r, None) for r in cur_dec]
                        chosen_is_prefill = (bg_kind == "prompt") or (seqlen > 1)
            elif cur_pre:
                chosen = cur_pre
                chosen_is_prefill = True
            elif bg_failed:
                return _make_fail_closed_context(bsz)
            elif cur_dec:
                chosen = [(r, None) for r in cur_dec]
                chosen_is_prefill = (bg_kind == "prompt") or (seqlen > 1)
            else:
                chosen = cur_wait
                chosen_is_prefill = True

            if chosen_is_prefill and bsz == 1 and len(chosen) > 1:
                matched = _match_single_prefill_entry(chosen, inp, cache)
                if matched is not None:
                    chosen = matched
                else:
                    return _make_fail_closed_context(bsz)

            if chosen and len(chosen) != bsz:
                return _make_fail_closed_context(bsz)

            for req, _st in chosen:
                tracked.add(_resolve_omlx_req_id(req))

            return _build_phase_context(
                chosen,
                sidecar,
                default_g,
                is_prefill=chosen_is_prefill,
                seqlen=seqlen,
                boundary_seen=boundary_seen,
                mark_boundary=True,
                cache=cache,
            )

        _resolve_for_forward._beryl_accepts_cache = True  # type: ignore[attr-defined]

        t_res = set_forward_context_resolver(_resolve_for_forward)
        t_fc = t_g = t_b = t_th = t_bth = None
        if init_ctx is not None:
            if init_ctx.fail_closed:
                t_fc = set_forward_fail_closed(True)
            t_g = set_request_gate(init_ctx.request_gate)
            t_b = set_batch_row_gates(init_ctx.batch_row_gates)
            t_th = set_request_in_think(bool(init_ctx.request_in_think))
            t_bth = set_batch_row_in_think(init_ctx.batch_row_in_think)

        step_output = None
        try:
            step_output = orig_step(self, *args, **kwargs)
            return step_output
        finally:
            reset_forward_context_resolver(t_res)
            if init_ctx is not None:
                reset_batch_row_in_think(t_bth)
                reset_request_in_think(t_th)
                reset_batch_row_gates(t_b)
                reset_request_gate(t_g)
                if t_fc is not None:
                    reset_forward_fail_closed(t_fc)

            active_after = _collect_active_req_ids(self)
            finished_out = _collect_finished_from_step_output(step_output)
            departed = (tracked - active_after) | finished_out
            for rid in departed:
                sidecar.finish_request(rid)
                tracked.discard(rid)
                boundary_seen.discard(rid)
            tracked.update(active_after - finished_out)

    sched_cls.step = _beryl_step
    sched_cls._beryl_sched_wrapped = True
    patched.append("omlx.scheduler.Scheduler.step")
    return patched


def _patch_loaded_module(fullname: str, module: Any) -> list[str]:
    patched: list[str] = []
    if fullname in ("mlx_lm", "mlx_vlm"):
        fn = getattr(module, "load", None)
        if callable(fn) and not getattr(fn, "_beryl_wrapped", False):
            setattr(module, "load", _wrap_loader_fn(fn))
            patched.append(f"{fullname}.load")
    elif fullname in ("mlx_lm.utils", "mlx_vlm.utils"):
        for attr in ("load", "load_model"):
            fn = getattr(module, attr, None)
            if callable(fn) and not getattr(fn, "_beryl_wrapped", False):
                setattr(module, attr, _wrap_loader_fn(fn))
                patched.append(f"{fullname}.{attr}")
    elif fullname in ("mlx_lm.generate", "mlx_vlm.generate"):
        patched.extend(patch_mlx_lm_generate(module))
    elif fullname == "mlx_lm.server":
        patched.extend(_patch_mlx_lm_server(module))
    elif fullname == "omlx.utils.model_loading":
        for attr in ("lm_load_compat", "vlm_load_compat"):
            fn = getattr(module, attr, None)
            if callable(fn) and not getattr(fn, "_beryl_wrapped", False):
                setattr(module, attr, _wrap_loader_fn(fn))
                patched.append(f"{fullname}.{attr}")
    elif fullname in ("omlx.cache.paged_cache", "omlx.cache.prefix_cache", "omlx.cache.paged_ssd_cache"):
        orig = getattr(module, "compute_block_hash", None)
        if callable(orig) and not getattr(orig, "_beryl_wrapped", False):
            setattr(module, "compute_block_hash", _wrap_compute_block_hash(orig))
            patched.append(f"{fullname}.compute_block_hash")
    elif fullname == "omlx.request":
        patched.extend(_patch_omlx_request(module))
    elif fullname == "omlx.scheduler":
        patched.extend(_patch_omlx_scheduler(module))
    elif fullname == "omlx.server" and env_bool("BERYL_PER_REQUEST", False):
        app = getattr(module, "app", None)
        if app is not None and hasattr(app, "add_middleware") and not getattr(app, "_beryl_mw_installed", False):
            app.add_middleware(BerylOMLXMiddleware)
            setattr(app, "_beryl_mw_installed", True)
            patched.append("omlx.server.app.BerylOMLXMiddleware")
    return patched


class _BerylPostImportLoader(importlib.abc.Loader):
    def __init__(self, orig_loader, fullname: str):
        self._orig = orig_loader
        self._fullname = fullname

    def create_module(self, spec):
        if hasattr(self._orig, "create_module"):
            return self._orig.create_module(spec)
        return None

    def exec_module(self, module):
        self._orig.exec_module(module)
        _patch_loaded_module(self._fullname, module)


class _BerylImportHook(importlib.abc.MetaPathFinder):
    """Lightweight lazy post-import hook so sitecustomize never eagerly imports mlx-lm or oMLX."""

    def __init__(self) -> None:
        self._in_progress: set[str] = set()

    def find_spec(self, fullname: str, path, target=None):
        if fullname not in _WATCHED_MODULES or fullname in self._in_progress:
            return None
        self._in_progress.add(fullname)
        try:
            for finder in sys.meta_path:
                if finder is self:
                    continue
                find_spec = getattr(finder, "find_spec", None)
                if find_spec is None:
                    continue
                spec = find_spec(fullname, path, target)
                if spec is not None and spec.loader is not None and hasattr(spec.loader, "exec_module"):
                    spec.loader = _BerylPostImportLoader(spec.loader, fullname)
                    return spec
            return None
        finally:
            self._in_progress.discard(fullname)


def _is_blocked_target_module(fullname: str) -> bool:
    return any(fullname == root or fullname.startswith(f"{root}.") for root in _BLOCKED_MODULE_ROOTS)


class _BerylFailClosedImportHook(importlib.abc.MetaPathFinder):
    """Fail-closed import blocker installed when Beryl env config is invalid under strict/per-request mode.

    CPython swallows exceptions raised directly inside `.pth` startup files; installing this
    finder guarantees any subsequent import of `mlx_lm`, `mlx_vlm`, or `omlx` fails loudly.
    """

    def __init__(self, reason: str) -> None:
        self.reason = reason

    def find_spec(self, fullname: str, path, target=None):
        if _is_blocked_target_module(fullname):
            raise RuntimeError(f"beryl-mlx fail-closed: {self.reason}")
        return None


def _install_fail_closed_hook(reason: str) -> None:
    sys.meta_path[:] = [
        f for f in sys.meta_path if not isinstance(f, (_BerylImportHook, _BerylFailClosedImportHook))
    ]
    sys.meta_path.insert(0, _BerylFailClosedImportHook(reason))


def _block_loaded_target_modules(reason: str) -> list[str]:
    blocked: list[str] = []

    def _fail(*_args, **_kwargs):
        raise RuntimeError(f"beryl-mlx fail-closed: {reason}")

    for fullname, mod in list(sys.modules.items()):
        if mod is None or not _is_blocked_target_module(fullname):
            continue
        for attr in ("load", "load_model", "lm_load_compat", "vlm_load_compat", "generate_step"):
            if callable(getattr(mod, attr, None)):
                setattr(mod, attr, _fail)
                blocked.append(f"{fullname}.{attr}")
        sched_cls = getattr(mod, "Scheduler", None)
        if sched_cls is not None and callable(getattr(sched_cls, "step", None)):
            sched_cls.step = _fail
            blocked.append(f"{fullname}.Scheduler.step")
    return blocked


def _validate_bootstrap_env() -> tuple[bool, Optional[str]]:
    """Inspect Beryl MLX env vars and return `(should_activate, fail_closed_reason)`."""
    raw_path = (os.environ.get("BERYL_BGA_PATH") or "").strip()
    raw_map = (os.environ.get("BERYL_BGA_MAP") or "").strip()
    per_req = env_bool("BERYL_PER_REQUEST", False)
    raw_mode = (os.environ.get("BERYL_MODE") or "").strip()
    mode_active = bool(raw_mode) and raw_mode.lower() not in ("0", "false", "off", "disabled", "none")

    if not (raw_path or raw_map or per_req or mode_active):
        return False, None

    strict = per_req or mode_active
    if strict and not raw_path and not raw_map:
        return (
            True,
            "BERYL_PER_REQUEST=1 / BERYL_MODE requires BERYL_BGA_PATH or BERYL_BGA_MAP to be set",
        )

    if raw_path:
        p = Path(raw_path).expanduser()
        if not p.is_file():
            if strict:
                return True, f"BERYL_BGA_PATH does not exist: {p}"
        else:
            if probe_artifact_geometry(p) is None:
                return True, f"BERYL_BGA_PATH is not a valid .bga artifact: {p}"
            if strict:
                try:
                    load_bundle(p, require_stateless=True)
                except Exception as exc:
                    return True, f"Invalid BERYL_BGA_PATH {p}: {exc}"

    if raw_map:
        try:
            mapping = parse_bga_map(raw_map)
        except Exception as exc:
            return True, f"Invalid BERYL_BGA_MAP: {exc}"
        if strict:
            if not mapping:
                return True, "BERYL_BGA_MAP is empty"
            valid_entries = 0
            for pat, cand in mapping.items():
                cp = Path(cand).expanduser()
                if not cp.is_file():
                    continue
                try:
                    load_bundle(cp, require_stateless=True)
                except Exception as exc:
                    return True, f"Invalid .bga in BERYL_BGA_MAP[{pat!r}]={cp}: {exc}"
                valid_entries += 1
            if valid_entries == 0:
                return True, f"BERYL_BGA_MAP contains no existing .bga artifact: {raw_map}"

    return True, None


def install_import_hook() -> bool:
    """Register lazy post-import hook on `sys.meta_path` (idempotent)."""
    if any(isinstance(f, _BerylImportHook) for f in sys.meta_path):
        return False
    sys.meta_path.insert(0, _BerylImportHook())
    return True


def bootstrap_from_env() -> list[str]:
    """Auto-install lazy post-import hooks (or fail-closed blocker on invalid strict config)."""
    active, fail_reason = _validate_bootstrap_env()
    if not active:
        return []
    if fail_reason is not None:
        _install_fail_closed_hook(fail_reason)
        blocked = _block_loaded_target_modules(fail_reason)
        return ["__fail_closed__", *blocked]

    install_import_hook()
    patched: list[str] = []
    for name in list(_WATCHED_MODULES):
        mod = sys.modules.get(name)
        if mod is not None:
            patched.extend(_patch_loaded_module(name, mod))
    return patched
