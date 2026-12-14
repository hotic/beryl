"""Zero-fork PYTHONPATH bootstrap for attaching Beryl BGA hooks into SGLang."""

from __future__ import annotations

from pathlib import Path
import sys

_TRITON_DIR = str(Path(__file__).resolve().parent)
_PY_DIR = str(Path(__file__).resolve().parents[2] / "python")
for _p in (_PY_DIR, _TRITON_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from beryl_triton.sglang_hook import install_sglang_hooks  # noqa: E402

install_sglang_hooks()
