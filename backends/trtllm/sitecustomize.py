"""Optional auto-registration shim when running beryl-trtllm via PYTHONPATH without pip install."""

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

_SHOULD_ACTIVATE = bool(
    os.environ.get("BERYL_BGA_PATH", "").strip()
    or os.environ.get("BERYL_BGA_MAP", "").strip()
    or os.environ.get("BERYL_PER_REQUEST", "").strip().lower() in ("1", "true", "yes", "on")
    or os.environ.get("BERYL_MODE", "").strip().lower() in ("per_request", "per-request", "request")
)

if _SHOULD_ACTIVATE:
    _TRTLLM_DIR = Path(__file__).resolve().parent
    _REPO_ROOT = _TRTLLM_DIR.parents[1] if len(_TRTLLM_DIR.parents) > 1 else None
    for _cand_dir in (
        _TRTLLM_DIR,
        (_REPO_ROOT / "python") if _REPO_ROOT is not None else None,
        (_REPO_ROOT / "backends" / "triton") if _REPO_ROOT is not None else None,
    ):
        if _cand_dir is not None and _cand_dir.is_dir() and str(_cand_dir) not in sys.path:
            sys.path.insert(0, str(_cand_dir))
    from beryl_trtllm import install_trtllm_hooks_from_pth

    install_trtllm_hooks_from_pth()
