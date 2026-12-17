#!/usr/bin/env python3
"""End-to-end directional `.bga` (`BGX3`) calibration CLI and library entry point.

Wraps `beryl.pipeline.calibrate_bga_from_activations` and `beryl calibrate`, supporting
both zero-PyTorch `--npz` activation archives and live `--model` HuggingFace capture
(including `--all-cov` full-stream whitening, `--protect-jsonl` SVD capability nullspaces,
and `--consensus staggered_veto` multi-prototype K-means continuous-Z guardrail vetoes).
"""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Sequence

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT / "python") not in sys.path:
    sys.path.insert(0, str(_ROOT / "python"))

from beryl.cli import main as _cli_main  # noqa: E402
from beryl.pipeline import calibrate_bga_from_activations  # noqa: E402

__all__ = ["calibrate_bga_from_activations", "main"]


def main(argv: Sequence[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    return _cli_main(["calibrate", *args])


if __name__ == "__main__":
    raise SystemExit(main())
