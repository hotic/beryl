"""Zero-fork oMLX (jundot/omlx) integration: multi-model attachment, RAM/SSD prefix-cache salting, and HTTP gate middleware."""

from __future__ import annotations

import importlib.abc
import importlib.machinery
import json
import logging
import os
import sys
from typing import Any, Callable, Optional, Tuple

from beryl.http_gate import GateProtocolError, resolve_http_gate
from .bop_sidecar import infer_mlx_in_think
from .hooks import (
    _wrap_loader_fn,
    get_sidecar_for_cache,
    install_mlx_hooks,
    patch_mlx_lm_generate,
    wrap_mlx_lm_api_handler,
    wrap_mlx_lm_response_generator,
)
from .sidecar import (
    ForwardContextTuple,
    MLXBgaSidecar,
    env_bool,
    get_request_gate,
    reset_batch_row_gates,
    reset_batch_row_in_think,
    reset_forward_context_resolver,
    reset_request_gate,
    reset_request_in_think,
    set_batch_row_gates,
    set_batch_row_in_think,
    set_forward_context_resolver,
    set_request_gate,
    set_request_in_think,
)

logger = logging.getLogger("beryl.omlx")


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
                return {"type": "http.disconnect"}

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
        "omlx.utils.model_loading",
        "omlx.cache.paged_cache",
        "omlx.cache.prefix_cache",
        "omlx.cache.paged_ssd_cache",
        "omlx.request",
        "omlx.scheduler",
        "omlx.server",
    }
)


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

    # Capture per-request gate on the FastAPI asyncio task when Request is instantiated.
    orig_post_init = getattr(req_cls, "__post_init__", None)

    def _beryl_post_init(self):
        if callable(orig_post_init):
            orig_post_init(self)
        if not hasattr(self, "_beryl_gate"):
            self._beryl_gate = get_request_gate()

    req_cls.__post_init__ = _beryl_post_init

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
        salt = sidecar.cache_salt(gate=gate)
        if base is None:
            return (salt,)
        if salt in base:
            return base
        return tuple(base) + (salt,)

    req_cls.vlm_extra_keys_for_cache = _beryl_vlm_extra_keys_for_cache
    req_cls._beryl_req_wrapped = True
    patched.append("omlx.request.Request")
    return patched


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

    def _extract_prefill_reqs(sched: Any) -> list[Any]:
        reqs: list[Any] = []
        prefill_states = getattr(sched, "_prefill_states", None)
        if isinstance(prefill_states, dict) and prefill_states:
            for st in prefill_states.values():
                req = getattr(st, "request", None)
                if req is not None:
                    reqs.append(req)
        return reqs

    def _extract_decode_reqs(sched: Any) -> list[Any]:
        reqs: list[Any] = []
        running = getattr(sched, "running", None)
        if running:
            if isinstance(running, dict):
                reqs.extend(running.values())
            else:
                reqs.extend(running)
        return reqs

    def _build_phase_context(
        reqs: list[Any], sidecar: MLXBgaSidecar, default_g: int
    ) -> Optional[ForwardContextTuple]:
        if not reqs:
            return None
        thinks = tuple(_infer_omlx_req_in_think(r, sidecar) for r in reqs)
        req_th = thinks[0] if len(thinks) == 1 else any(thinks)
        row_ths = None if len(thinks) == 1 else thinks
        if not sidecar.per_request:
            return (1 if sidecar.default_enabled else 0), None, req_th, row_ths
        gates = tuple(_resolve_req_gate(r, default_g) for r in reqs)
        if len(set(gates)) == 1:
            return gates[0], None, req_th, row_ths
        return 1, gates, req_th, row_ths

    def _maybe_wrap_batch_generator(bg: Any, phase_box: list[Optional[str]]) -> None:
        if bg is None or getattr(bg, "_beryl_omlx_bg_wrapped", False):
            return
        for m_name in ("next", "next_generated", "_next"):
            orig_m = getattr(bg, m_name, None)
            if callable(orig_m):
                def _wrapped_m(*m_args, _orig=orig_m, **m_kwargs):
                    prev = phase_box[0]
                    phase_box[0] = "decode"
                    try:
                        return _orig(*m_args, **m_kwargs)
                    finally:
                        phase_box[0] = prev

                setattr(bg, m_name, _wrapped_m)
        setattr(bg, "_beryl_omlx_bg_wrapped", True)

    def _beryl_step(self, *args, **kwargs):
        sidecar = getattr(getattr(self, "model", None), "_beryl_sidecar", None) or get_sidecar_for_cache(
            getattr(self, "model_name", None)
        )
        if sidecar is None:
            return orig_step(self, *args, **kwargs)

        default_g = 1 if sidecar.default_enabled else 0
        prefill_reqs = _extract_prefill_reqs(self)
        decode_reqs = _extract_decode_reqs(self)
        waiting = getattr(self, "waiting", None)
        waiting_reqs = list(waiting)[:1] if (not prefill_reqs and not decode_reqs and waiting) else []

        # Set baseline ContextVars for the first active phase in `step()` while ALSO installing
        # a per-forward `resolver` so a single `Scheduler.step()` executing BOTH chunked prefill
        # AND `batch_generator` decode resolves each `model(inputs, ...)` forward independently!
        initial_reqs = prefill_reqs or decode_reqs or waiting_reqs
        init_ctx = _build_phase_context(initial_reqs, sidecar, default_g)

        phase_box: list[Optional[str]] = [None]
        forward_counter = [0]
        _maybe_wrap_batch_generator(getattr(self, "batch_generator", None), phase_box)

        def _resolve_for_forward(inp: Any) -> Optional[ForwardContextTuple]:
            _maybe_wrap_batch_generator(getattr(self, "batch_generator", None), phase_box)
            cur_pre = _extract_prefill_reqs(self)
            cur_dec = _extract_decode_reqs(self)
            cur_wait = list(getattr(self, "waiting", None) or ())[:1]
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

            fwd_idx = forward_counter[0]
            forward_counter[0] = fwd_idx + 1

            if phase_box[0] == "decode" and cur_dec:
                chosen = cur_dec
            elif phase_box[0] == "prefill" and cur_pre:
                chosen = cur_pre
            elif cur_pre and cur_dec:
                if seqlen > 1 and len(cur_pre) == bsz:
                    chosen = cur_pre
                elif seqlen == 1 and len(cur_dec) == bsz and len(cur_pre) != bsz:
                    chosen = cur_dec
                elif seqlen == 1 and len(cur_pre) == bsz and len(cur_dec) != bsz:
                    chosen = cur_pre
                else:
                    # In oMLX Scheduler.step(), chunked prefill runs before batch_generator decode.
                    chosen = cur_pre if fwd_idx == 0 else cur_dec
            elif cur_pre:
                chosen = cur_pre
            elif cur_dec:
                chosen = cur_dec
            else:
                chosen = cur_wait
            return _build_phase_context(chosen, sidecar, default_g)

        t_res = set_forward_context_resolver(_resolve_for_forward)
        if init_ctx is None:
            try:
                return orig_step(self, *args, **kwargs)
            finally:
                reset_forward_context_resolver(t_res)

        req_g, row_gs, req_th, row_ths = init_ctx
        t_g = set_request_gate(req_g)
        t_b = set_batch_row_gates(row_gs)
        t_th = set_request_in_think(req_th)
        t_bth = set_batch_row_in_think(row_ths)
        try:
            return orig_step(self, *args, **kwargs)
        finally:
            reset_forward_context_resolver(t_res)
            reset_batch_row_in_think(t_bth)
            reset_request_in_think(t_th)
            reset_batch_row_gates(t_b)
            reset_request_gate(t_g)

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
    elif fullname == "mlx_lm.generate":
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


def install_import_hook() -> bool:
    """Register lazy post-import hook on `sys.meta_path` (idempotent)."""
    if any(isinstance(f, _BerylImportHook) for f in sys.meta_path):
        return False
    sys.meta_path.insert(0, _BerylImportHook())
    return True


def bootstrap_from_env() -> list[str]:
    """Auto-install lazy post-import hooks (and patch any already-loaded MLX/oMLX modules)."""
    if not (os.environ.get("BERYL_BGA_PATH") or os.environ.get("BERYL_BGA_MAP")):
        return []
    install_import_hook()
    patched: list[str] = []
    for name in list(_WATCHED_MODULES):
        mod = sys.modules.get(name)
        if mod is not None:
            patched.extend(_patch_loaded_module(name, mod))
    return patched
