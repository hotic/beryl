"""Zero-fork oMLX (jundot/omlx) integration: multi-model attachment, RAM/SSD prefix-cache salting, and HTTP gate middleware."""

from __future__ import annotations

import importlib.abc
import importlib.machinery
import json
import logging
import os
import sys
from typing import Any, Callable, Optional, Tuple

from .hooks import (
    _wrap_loader_fn,
    get_sidecar_for_cache,
    install_mlx_hooks,
)
from .sidecar import (
    MLXBgaSidecar,
    env_bool,
    get_request_gate,
    reset_batch_row_gates,
    reset_request_gate,
    set_batch_row_gates,
    set_request_gate,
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


def _parse_gate_value(raw: Any) -> Optional[int]:
    if raw is None:
        return None
    if isinstance(raw, bool):
        raise ValueError("beryl_gate must be integer 0 or 1, not boolean")
    if isinstance(raw, int) and raw in (0, 1):
        return raw
    if isinstance(raw, str) and raw.strip() in ("0", "1"):
        return int(raw.strip())
    raise ValueError(f"Invalid beryl_gate value: {raw!r}; expected 0 or 1")


class BerylOMLXMiddleware:
    """Fail-closed ASGI middleware for oMLX's FastAPI/Starlette server.

    Reads optional `X-Beryl-Gate` header or JSON body `beryl_gate` (0 or 1), strips
    `beryl_gate` before upstream Pydantic validation, and propagates the gate via ContextVar
    so both layer execution and oMLX's RAM/SSD prefix-cache hashing observe the exact same gate.
    """

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return

        # 1. Check X-Beryl-Gate header (fail closed on duplicate or invalid values).
        header_vals = [
            v.decode("latin1")
            for k, v in scope.get("headers", ())
            if k.lower() == b"x-beryl-gate"
        ]
        if len(header_vals) > 1:
            await _send_json_error(send, 400, "Duplicate X-Beryl-Gate header")
            return
        gate: Optional[int] = None
        if header_vals:
            try:
                gate = _parse_gate_value(header_vals[0])
            except ValueError as exc:
                await _send_json_error(send, 400, str(exc))
                return

        # 2. For POST JSON endpoints, optionally parse & strip `beryl_gate` from body.
        path = scope.get("path", "")
        method = scope.get("method", "").upper()
        new_receive = receive
        if method == "POST" and any(
            path.endswith(suffix)
            for suffix in ("/chat/completions", "/completions", "/messages", "/responses")
        ):
            chunks = []
            while True:
                msg = await receive()
                chunks.append(msg.get("body", b""))
                if not msg.get("more_body", False):
                    break
            raw_body = b"".join(chunks)
            out_body = raw_body
            if raw_body:
                try:
                    payload = json.loads(raw_body)
                except Exception:
                    payload = None
                if isinstance(payload, dict) and "beryl_gate" in payload:
                    try:
                        body_gate = _parse_gate_value(payload.pop("beryl_gate"))
                    except ValueError as exc:
                        await _send_json_error(send, 400, str(exc))
                        return
                    if gate is not None and body_gate is not None and gate != body_gate:
                        await _send_json_error(send, 400, "Conflicting X-Beryl-Gate header and body beryl_gate")
                        return
                    gate = body_gate
                    out_body = json.dumps(payload).encode("utf-8")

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
    if not env_bool("BERYL_PER_REQUEST", False):
        return patched

    handler_cls = getattr(module, "APIHandler", None)
    if handler_cls is not None and not getattr(handler_cls, "_beryl_post_wrapped", False):
        orig_do_post = handler_cls.do_POST

        def _beryl_do_post(self, *args, **kwargs):
            hdr = self.headers.get("X-Beryl-Gate") if getattr(self, "headers", None) else None
            gate: Optional[int] = None
            if hdr is not None and hdr.strip() in ("0", "1"):
                gate = int(hdr.strip())
            tok = set_request_gate(gate)
            try:
                return orig_do_post(self, *args, **kwargs)
            finally:
                reset_request_gate(tok)

        handler_cls.do_POST = _beryl_do_post
        handler_cls._beryl_post_wrapped = True
        patched.append("mlx_lm.server.APIHandler.do_POST")

    # Propagate per-request gate from HTTP thread -> ResponseGenerator's background _generation_thread.
    rg_cls = getattr(module, "ResponseGenerator", None)
    if rg_cls is not None and not getattr(rg_cls, "_beryl_rg_wrapped", False):
        orig_gen = rg_cls.generate

        def _beryl_rg_generate(self, request, generation_args, progress_callback=None):
            setattr(request, "_beryl_gate", get_request_gate())
            return orig_gen(self, request, generation_args, progress_callback)

        orig_next = getattr(rg_cls, "_next_request", None)
        if callable(orig_next):
            def _beryl_next_request(self, timeout=None):
                item = orig_next(self, timeout)
                if item is not None and isinstance(item, tuple) and len(item) >= 2:
                    req = item[1]
                    set_request_gate(getattr(req, "_beryl_gate", None))
                return item

            rg_cls._next_request = _beryl_next_request

        # Prevent cross-request batch mixing and prompt-cache bleed when per-request gating is active.
        if hasattr(rg_cls, "_is_batchable"):
            rg_cls._is_batchable = lambda self, args: False

        rg_cls.generate = _beryl_rg_generate
        rg_cls._beryl_rg_wrapped = True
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

    def _beryl_step(self, *args, **kwargs):
        sidecar = getattr(getattr(self, "model", None), "_beryl_sidecar", None) or get_sidecar_for_cache()
        if sidecar is None or not sidecar.per_request:
            return orig_step(self, *args, **kwargs)

        default_g = 1 if sidecar.default_enabled else 0
        active_reqs: list[Any] = []
        # Prefill states take precedence during chunked prefill; running holds active decode batch.
        prefill_states = getattr(self, "_prefill_states", None)
        if isinstance(prefill_states, dict) and prefill_states:
            for st in prefill_states.values():
                req = getattr(st, "request", None)
                if req is not None:
                    active_reqs.append(req)
        running = getattr(self, "running", None)
        if running:
            if isinstance(running, dict):
                active_reqs.extend(running.values())
            else:
                active_reqs.extend(running)
        if not active_reqs:
            waiting = getattr(self, "waiting", None)
            if waiting:
                active_reqs.extend(list(waiting)[:1])

        gates = [_resolve_req_gate(r, default_g) for r in active_reqs]
        if not gates:
            return orig_step(self, *args, **kwargs)

        unique_gates = set(gates)
        if len(unique_gates) == 1:
            t_g = set_request_gate(gates[0])
            t_b = set_batch_row_gates(None)
        else:
            t_g = set_request_gate(1)
            t_b = set_batch_row_gates(tuple(gates))
        try:
            return orig_step(self, *args, **kwargs)
        finally:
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
