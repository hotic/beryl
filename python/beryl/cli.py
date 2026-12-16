"""Command-line utilities for packing, unpacking, inspecting, and verifying Beryl artifacts."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

from beryl.bundle import load_bundle, save_bundle
from beryl.format import save_bga
from beryl.ops import apply_bga_site
from beryl.probes import load_bop, save_bop


def cmd_inspect(args: argparse.Namespace) -> int:
    path = Path(args.path)
    bundle = load_bundle(path, allow_env_override=False)
    info: dict[str, object] = {
        "path": str(path),
        **bundle.summary(),
    }
    if path.is_file():
        raw = path.read_bytes()
        info["bytes"] = len(raw)
        info["sha256"] = hashlib.sha256(raw).hexdigest()
    print(json.dumps(info, indent=2))
    return 0


def cmd_verify(args: argparse.Namespace) -> int:
    path = Path(args.path)
    bundle = load_bundle(path, allow_env_override=False)
    issues: list[str] = []

    sidecar = bundle.sidecar
    if sidecar is not None:
        # Check stateless runtime compatibility unless explicitly waived for offline EMA research.
        if not args.allow_stateful and not sidecar.is_stateless_runtime_compatible:
            issues.append(
                "BGX3 AggGateSpec uses stateful cross-token EMA (ema_alpha != 1.0 or k_consec != 1), "
                "which is rejected by serving runtimes (pass --allow-stateful for offline artifacts)"
            )

        # Check unit-norm invariant on active direction vectors.
        for s in range(sidecar.n_sites):
            for a in range(sidecar.n_axes):
                w = float(sidecar.params4[s, a, 0])
                if w == 0.0:
                    continue
                norm = float(np.linalg.norm(sidecar.dir_v[s, a]))
                if abs(norm - 1.0) > 1e-3:
                    issues.append(f"site={s} axis={a}: ||dir_v||={norm:.6f} (expected ~1.0)")

        # Check strict 0-ULP bypass when token_gate == 0.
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

    if bundle.bop is not None:
        for i in range(len(bundle.bop.specs)):
            norm = float(np.linalg.norm(bundle.bop.vecs[i]))
            if not np.isfinite(norm) or norm <= 0.0:
                issues.append(f"bop probe[{i}]: invalid vector norm {norm}")

    if issues:
        for item in issues:
            print(f"FAIL: {item}", file=sys.stderr)
        return 1

    parts: list[str] = []
    if sidecar is not None:
        parts.append(
            f"BGA v{sidecar.version} A={sidecar.n_axes} "
            f"active={sum(sidecar.active_sites)}/{sidecar.n_sites}"
        )
    else:
        parts.append("probe-only")
    if bundle.bop is not None:
        parts.append(f"BOP1({len(bundle.bop.specs)} probes)")
    print(f"OK: {path.name} ({', '.join(parts)}, L={bundle.n_layers}, N={bundle.n_embd})")
    return 0


def cmd_pack(args: argparse.Namespace) -> int:
    sidecar = None
    bop = None

    if args.base:
        base_bundle = load_bundle(args.base, allow_env_override=False)
        sidecar = base_bundle.sidecar
        bop = base_bundle.bop

    if args.strip_bop:
        bop = None
    if args.bop:
        bop = load_bop(args.bop)

    if sidecar is None and bop is None:
        print("FAIL: pack requires at least one of base .bga or --bop", file=sys.stderr)
        return 1

    out = save_bundle(args.output, sidecar=sidecar, bop=bop, gen=args.gen)
    reloaded = load_bundle(out, allow_env_override=False)
    print(
        f"PACKED: {out} ({out.stat().st_size} bytes, "
        f"residual={reloaded.has_residual}, bop={reloaded.has_bop}, "
        f"digest={reloaded.residual_digest or 'none'})"
    )
    return 0


def cmd_unpack(args: argparse.Namespace) -> int:
    bundle = load_bundle(args.path, allow_env_override=False)
    written: list[str] = []
    if args.bga:
        if bundle.sidecar is None:
            print("FAIL: container has no residual BGA payload", file=sys.stderr)
            return 1
        save_bga(args.bga, bundle.sidecar)
        written.append(f"bga->{args.bga}")
    if args.bop:
        if bundle.bop is None:
            print("FAIL: container has no BOP1 probe payload", file=sys.stderr)
            return 1
        save_bop(args.bop, bundle.bop)
        written.append(f"bop->{args.bop}")
    if not written:
        print("FAIL: specify at least one output flag (--bga, --bop)", file=sys.stderr)
        return 1
    print(f"UNPACKED: {', '.join(written)}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="beryl",
        description="Beryl single-artifact (.bga / .bop) CLI.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_ins = sub.add_parser(
        "inspect",
        help="Print structured metadata and digests for a .bga, .bop, or bundle directory.",
    )
    p_ins.add_argument("path", help="Path to a .bga/.bop file or bundle directory.")
    p_ins.set_defaults(func=cmd_inspect)

    p_ver = sub.add_parser(
        "verify",
        help="Validate wire integrity, norms, stateless consensus, and 0-ULP bypass invariants.",
    )
    p_ver.add_argument("path", help="Path to a .bga/.bop file or bundle directory.")
    p_ver.add_argument(
        "--allow-stateful",
        action="store_true",
        help="Allow stateful cross-token EMA gates intended for offline Python evaluation.",
    )
    p_ver.set_defaults(func=cmd_verify)

    p_pack = sub.add_parser(
        "pack",
        help="Combine a .bga sidecar and/or .bop probe into one single self-contained .bga file.",
    )
    p_pack.add_argument("base", nargs="?", default=None, help="Optional base .bga file or bundle directory.")
    p_pack.add_argument("--bop", default=None, help="Embed or replace BOP1 overthinking probe (.bop).")
    p_pack.add_argument("--strip-bop", action="store_true", help="Remove any embedded BOP1 probe.")
    p_pack.add_argument("--gen", type=int, default=1, help="Generation counter for probe-only containers.")
    p_pack.add_argument("-o", "--output", required=True, help="Output unified .bga file path.")
    p_pack.set_defaults(func=cmd_pack)

    p_unp = sub.add_parser(
        "unpack",
        help="Extract standalone .bga and/or .bop components from a unified .bga container.",
    )
    p_unp.add_argument("path", help="Input unified .bga file or bundle directory.")
    p_unp.add_argument("--bga", default=None, help="Output path for residual-only .bga.")
    p_unp.add_argument("--bop", default=None, help="Output path for extracted .bop.")
    p_unp.set_defaults(func=cmd_unpack)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
