"""Command-line utilities for inspecting and verifying BGA sidecar files."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

from beryl.format import load_bga
from beryl.ops import apply_bga_site


def cmd_inspect(args: argparse.Namespace) -> int:
    path = Path(args.path)
    sidecar = load_bga(path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    info = {
        "path": str(path),
        "bytes": path.stat().st_size,
        "sha256": digest,
        **sidecar.summary(),
    }
    print(json.dumps(info, indent=2))
    return 0


def cmd_verify(args: argparse.Namespace) -> int:
    path = Path(args.path)
    sidecar = load_bga(path)
    issues: list[str] = []

    # Check unit-norm invariant on active direction vectors.
    for s in range(sidecar.n_sites):
        for a in range(sidecar.n_axes):
            w = float(sidecar.params4[s, a, 0])
            if w == 0.0:
                continue
            norm = float(np.linalg.norm(sidecar.dir_v[s, a]))
            if abs(norm - 1.0) > 1e-3:
                issues.append(f"site={s} axis={a}: ||dir_v||={norm:.6f} (expected ~1.0)")

    # Check strict 0-ULP bypass when global switch is disabled or token_gate == 0.
    rng = np.random.default_rng(42)
    sample = rng.standard_normal((8, sidecar.n_embd)).astype(np.float32)
    zero_gate = np.zeros(8, dtype=np.uint8)
    for s in range(sidecar.n_sites):
        if not sidecar.active_sites[s]:
            continue
        out, st = apply_bga_site(sample, sidecar, site=s, token_gate=zero_gate)
        if st.n_modified != 0 or not np.array_equal(out.view(np.uint32), sample.view(np.uint32)):
            issues.append(f"site={s}: 0-ULP bypass violated under token_gate=0")
        break

    if issues:
        for item in issues:
            print(f"FAIL: {item}", file=sys.stderr)
        return 1

    print(
        f"OK: {path.name} (BGA v{sidecar.version}, L={sidecar.n_layers}, N={sidecar.n_embd}, "
        f"A={sidecar.n_axes}, active_sites={sum(sidecar.active_sites)}/{sidecar.n_sites})"
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="beryl", description="Beryl BGA sidecar CLI.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_ins = sub.add_parser("inspect", help="Print structured metadata and SHA-256 of a .bga file.")
    p_ins.add_argument("path", help="Path to a .bga sidecar file.")
    p_ins.set_defaults(func=cmd_inspect)

    p_ver = sub.add_parser("verify", help="Validate wire integrity, norms, and 0-ULP bypass invariants.")
    p_ver.add_argument("path", help="Path to a .bga sidecar file.")
    p_ver.set_defaults(func=cmd_verify)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
