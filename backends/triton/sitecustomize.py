"""Zero-fork PYTHONPATH bootstrap for attaching Beryl BGA hooks into SGLang."""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path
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

_TRITON_DIR = str(Path(__file__).resolve().parent)
_PY_DIR = str(Path(__file__).resolve().parents[2] / "python")
for _p in (_PY_DIR, _TRITON_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

if (
    (os.environ.get("BERYL_BGA_PATH") or "").strip()
    or (os.environ.get("BERYL_BGA_MAP") or "").strip()
    or (os.environ.get("BERYL_PER_REQUEST") or "").strip().lower() in ("1", "true", "yes", "on")
    or (os.environ.get("BERYL_MODE") or "").strip().lower() in ("per_request", "per-request", "request")
):
    from beryl_triton.sglang_hook import install_sglang_hooks_from_pth  # noqa: E402

    install_sglang_hooks_from_pth()
