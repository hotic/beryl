"""Optional auto-registration shim when running beryl-vllm via PYTHONPATH without pip install."""

from __future__ import annotations

import importlib.util
import os
import sys

# Chain to any downstream system/Homebrew sitecustomize.py first so site-packages stay intact.
_THIS_FILE = os.path.realpath(__file__)
_SEEN = getattr(sys, "_beryl_sitecustomize_seen", None)
if _SEEN is None:
    _SEEN = set()
    setattr(sys, "_beryl_sitecustomize_seen", _SEEN)
_SEEN.add(_THIS_FILE)
for _entry in list(sys.path):
    _cand = os.path.join(_entry or ".", "sitecustomize.py")
    if os.path.isfile(_cand):
        _real = os.path.realpath(_cand)
        if _real not in _SEEN:
            _SEEN.add(_real)
            _spec = importlib.util.spec_from_file_location("_beryl_chained_sitecustomize", _cand)
            if _spec is not None and _spec.loader is not None:
                _mod = importlib.util.module_from_spec(_spec)
                _spec.loader.exec_module(_mod)
            break

if (
    (os.environ.get("BERYL_BGA_PATH") or "").strip()
    or (os.environ.get("BERYL_BGA_MAP") or "").strip()
    or (os.environ.get("BERYL_PER_REQUEST") or "").strip().lower() in ("1", "true", "yes", "on")
    or (os.environ.get("BERYL_MODE") or "").strip().lower() in ("per_request", "per-request", "request")
):
    try:
        from beryl_vllm import register

        register()
    except Exception as exc:
        print(f"[beryl-vllm] sitecustomize register skipped: {exc}", flush=True)
