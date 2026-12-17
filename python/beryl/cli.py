"""Command-line utilities for inspecting, verifying, packing, and unpacking `.bga` files."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

from beryl.bundle import load_bundle, save_bundle
from beryl.format import save_bga
from beryl.lowrank import apply_lowrank_block, validate_lowrank_adapter
from beryl.ops import apply_bga_site


def cmd_inspect(args: argparse.Namespace) -> int:
    path = Path(args.path)
    bundle = load_bundle(path)
    raw = path.read_bytes()
    info: dict[str, object] = {
        "path": str(path),
        **bundle.summary(),
        "bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }
    print(json.dumps(info, indent=2))
    return 0


def cmd_verify(args: argparse.Namespace) -> int:
    path = Path(args.path)
    bundle = load_bundle(path)
    issues: list[str] = []

    sidecar = bundle.sidecar
    if sidecar is not None:
        if not args.allow_stateful and not sidecar.is_stateless_runtime_compatible:
            issues.append(
                "BGX3 AggGateSpec uses stateful cross-token EMA (ema_alpha != 1.0 or k_consec != 1), "
                "which is rejected by serving runtimes (pass --allow-stateful for offline artifacts)"
            )

        for s in range(sidecar.n_sites):
            for a in range(sidecar.n_axes):
                w = float(sidecar.params4[s, a, 0])
                if w == 0.0:
                    continue
                norm = float(np.linalg.norm(sidecar.dir_v[s, a]))
                if abs(norm - 1.0) > 1e-3:
                    issues.append(f"site={s} axis={a}: ||dir_v||={norm:.6f} (expected ~1.0)")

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
                issues.append(f"probe[{i}]: invalid vector norm {norm}")

    if bundle.lowrank is not None:
        try:
            validate_lowrank_adapter(bundle.lowrank, check_orthogonality=True)
        except ValueError as exc:
            issues.append(f"lowrank: {exc}")
        else:
            rng = np.random.default_rng(43)
            sample = rng.standard_normal((4, bundle.lowrank.n_embd)).astype(np.float32)
            out = apply_lowrank_block(sample, bundle.lowrank.blocks[0], req_enabled=False)
            if out is not sample or not np.array_equal(out.view(np.uint32), sample.view(np.uint32)):
                issues.append("lowrank: 0-ULP bypass violated when req_enabled=False")

    if issues:
        for item in issues:
            print(f"FAIL: {item}", file=sys.stderr)
        return 1

    parts: list[str] = []
    if sidecar is not None:
        parts.append(
            f"axes=v{sidecar.version}(A={sidecar.n_axes}, active={sum(sidecar.active_sites)}/{sidecar.n_sites})"
        )
    if bundle.bop is not None:
        parts.append(f"probe=BOP1({len(bundle.bop.specs)} sites)")
    if bundle.lowrank is not None:
        parts.append(f"lowrank=BRL1({len(bundle.lowrank.blocks)} sites)")
    print(f"OK: {path.name} ({', '.join(parts)}, L={bundle.n_layers}, N={bundle.n_embd})")
    return 0


def cmd_pack(args: argparse.Namespace) -> int:
    sidecar = None
    bop = None
    lowrank = None

    if args.base:
        base_bundle = load_bundle(args.base)
        sidecar = base_bundle.sidecar
        bop = base_bundle.bop
        lowrank = base_bundle.lowrank

    if args.strip_residual:
        sidecar = None
    if args.strip_probe:
        bop = None
    if args.strip_lowrank:
        lowrank = None

    if args.probe:
        probe_bundle = load_bundle(args.probe)
        if probe_bundle.bop is None:
            print(f"FAIL: --probe file has no embedded read-only probe: {args.probe}", file=sys.stderr)
            return 1
        bop = probe_bundle.bop

    if args.lowrank:
        lr_bundle = load_bundle(args.lowrank)
        if lr_bundle.lowrank is None:
            print(f"FAIL: --lowrank file has no embedded low-rank adapter: {args.lowrank}", file=sys.stderr)
            return 1
        lowrank = lr_bundle.lowrank

    if sidecar is None and bop is None and lowrank is None:
        print("FAIL: pack requires at least one component (base .bga, --probe, or --lowrank)", file=sys.stderr)
        return 1

    out = save_bundle(args.output, sidecar=sidecar, bop=bop, lowrank=lowrank, gen=args.gen)
    reloaded = load_bundle(out)
    print(
        f"PACKED: {out} ({out.stat().st_size} bytes, "
        f"residual={reloaded.has_residual}, probe={reloaded.has_bop}, lowrank={reloaded.has_lowrank}, "
        f"digest={reloaded.residual_digest or 'none'})"
    )
    return 0


def cmd_unpack(args: argparse.Namespace) -> int:
    bundle = load_bundle(args.path)
    written: list[str] = []
    if args.residual:
        if bundle.sidecar is None:
            print("FAIL: container has no directional axis payload", file=sys.stderr)
            return 1
        save_bga(args.residual, bundle.sidecar)
        written.append(f"residual->{args.residual}")
    if args.probe:
        if bundle.bop is None:
            print("FAIL: container has no read-only probe payload", file=sys.stderr)
            return 1
        save_bundle(args.probe, bop=bundle.bop, gen=bundle.bop.gen)
        written.append(f"probe->{args.probe}")
    if args.lowrank:
        if bundle.lowrank is None:
            print("FAIL: container has no low-rank payload", file=sys.stderr)
            return 1
        save_bundle(args.lowrank, lowrank=bundle.lowrank)
        written.append(f"lowrank->{args.lowrank}")
    if not written:
        print("FAIL: specify at least one output flag (--residual, --probe, --lowrank)", file=sys.stderr)
        return 1
    print(f"UNPACKED: {', '.join(written)}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="beryl",
        description="Beryl single-format (.bga) CLI.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_ins = sub.add_parser(
        "inspect",
        help="Print structured metadata and digests for a .bga file.",
    )
    p_ins.add_argument("path", help="Path to a .bga file.")
    p_ins.set_defaults(func=cmd_inspect)

    p_ver = sub.add_parser(
        "verify",
        help="Validate wire integrity, norms, orthogonality, stateless consensus, and 0-ULP invariants.",
    )
    p_ver.add_argument("path", help="Path to a .bga file.")
    p_ver.add_argument(
        "--allow-stateful",
        action="store_true",
        help="Allow stateful cross-token EMA gates intended for offline Python evaluation.",
    )
    p_ver.set_defaults(func=cmd_verify)

    p_pack = sub.add_parser(
        "pack",
        help="Combine directional axes, read-only probe, and/or low-rank blocks into one .bga file.",
    )
    p_pack.add_argument("base", nargs="?", default=None, help="Optional base .bga file.")
    p_pack.add_argument("--probe", default=None, help="Embed or replace read-only probe from a .bga file.")
    p_pack.add_argument("--lowrank", default=None, help="Embed or replace low-rank block from a .bga file.")
    p_pack.add_argument("--strip-residual", action="store_true", help="Remove directional axes.")
    p_pack.add_argument("--strip-probe", action="store_true", help="Remove embedded read-only probe.")
    p_pack.add_argument("--strip-lowrank", action="store_true", help="Remove embedded low-rank block.")
    p_pack.add_argument("--gen", type=int, default=1, help="Generation counter for tail-only .bga containers.")
    p_pack.add_argument("-o", "--output", required=True, help="Output unified .bga file path.")
    p_pack.set_defaults(func=cmd_pack)

    p_unp = sub.add_parser(
        "unpack",
        help="Extract single-purpose .bga files from a combined .bga container.",
    )
    p_unp.add_argument("path", help="Input .bga file.")
    p_unp.add_argument("--residual", default=None, help="Output path for directional-axes-only .bga.")
    p_unp.add_argument("--probe", default=None, help="Output path for probe-only .bga.")
    p_unp.add_argument("--lowrank", default=None, help="Output path for low-rank-only .bga.")
    p_unp.set_defaults(func=cmd_unpack)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
