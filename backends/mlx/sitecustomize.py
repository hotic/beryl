"""Zero-fork PYTHONPATH bootstrap for mlx-lm, mlx-vlm, and oMLX."""

import importlib.util
import os
import sys

# Chain to any downstream system/Homebrew sitecustomize.py first so site-packages stay intact.
_THIS_FILE = os.path.realpath(__file__)
for _entry in list(sys.path):
    _cand = os.path.join(_entry or ".", "sitecustomize.py")
    if os.path.isfile(_cand) and os.path.realpath(_cand) != _THIS_FILE:
        _spec = importlib.util.spec_from_file_location("_beryl_chained_sitecustomize", _cand)
        if _spec is not None and _spec.loader is not None:
            _mod = importlib.util.module_from_spec(_spec)
            _spec.loader.exec_module(_mod)
        break

if os.environ.get("BERYL_BGA_PATH") or os.environ.get("BERYL_BGA_MAP"):
    from beryl_mlx.omlx_integration import bootstrap_from_env

    bootstrap_from_env()
