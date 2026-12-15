"""Optional auto-registration shim when running beryl-vllm via PYTHONPATH without pip install."""

from __future__ import annotations

import os

if os.environ.get("BERYL_BGA_PATH", "").strip():
    try:
        from beryl_vllm import register

        register()
    except Exception as exc:
        print(f"[beryl-vllm] sitecustomize register skipped: {exc}", flush=True)
