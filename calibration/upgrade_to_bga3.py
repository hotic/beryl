#!/usr/bin/env python3
"""Upgrade any BGA v1/v2 sidecar into a BGA3 sidecar with BGX3 stage gating,
cross-layer consensus voting, and/or norm-preserving spherical rotation.

Zero retraining required: wraps existing calibrated detector/direction weights
with BGA3 hardware protections that eliminate single-site rogue spikes and
benign prefill lexical false positives.
"""

from __future__ import annotations

import argparse
import copy
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "python"))

from beryl.format import AggGateSpec, AxisMode, BGASidecar, StageMask, load_bga, save_bga  # noqa: E402


STAGE_CHOICES = {
    "all": StageMask.ALL,
    "decode": StageMask.DECODE,
    "answer": StageMask.ANSWER,
    "think": StageMask.THINK,
    "prefill": StageMask.PREFILL,
}


def upgrade_sidecar(
    src: BGASidecar,
    *,
    stage: str = "decode",
    min_votes: int = 0,
    spherical: bool = False,
    site_norms: np.ndarray | None = None,
    default_norm: float = 20.0,
    spherical_scale: float = 1.0,
) -> BGASidecar:
    """Create a BGA3 sidecar from an existing BGA1/2/3 sidecar."""
    p4 = src.params4.copy()
    dv = src.dir_v.copy()
    det = src.det_v.copy() if src.det_v is not None else None
    n_sites, n_axes, _ = p4.shape

    modes = list(src.axis_modes)
    if spherical:
        # Convert linear subtraction `y - w * max(dot_r - c, floor) * r` into an equivalent
        # norm-preserving geodesic rotation AWAY from +r (i.e. toward -r):
        #   flip dir_v <- -dir_v, keep det_v unchanged.
        # Account for non-unit det_v norms (e.g., raw LDA weights where thresh >> c):
        # anchor spherical baseline c_sph = 0.75 * thresh when det_v is scaled, and scale w into radians.
        for s in range(n_sites):
            nrm = float(site_norms[s]) if (site_norms is not None and site_norms[s] > 1e-3) else default_norm
            for a in range(n_axes):
                if p4[s, a, 0] != 0.0:
                    dv[s, a] = -dv[s, a]
                    det_nrm = float(np.linalg.norm(det[s, a])) if det is not None else 1.0
                    det_scale = max(det_nrm, 1.0)
                    th = float(p4[s, a, 3])
                    if det is not None and det_nrm > 1.5 and th > 0.0:
                        p4[s, a, 1] = 0.75 * th
                        p4[s, a, 0] = float(spherical_scale * p4[s, a, 0] / max(nrm * det_scale * 0.35, 1.0))
                    else:
                        p4[s, a, 0] = float(spherical_scale * p4[s, a, 0] / max(nrm * det_scale, 1.0))
        modes = [
            AxisMode.SPHERICAL_THINK_ONLY if m.think_only else AxisMode.SPHERICAL
            for m in modes
        ]

    smask = STAGE_CHOICES[stage]
    stage_masks = [smask] * n_axes if smask != StageMask.ALL else None

    agg_gates: list[AggGateSpec] = []
    if min_votes >= 2:
        for a in range(n_axes):
            taps = [s for s in range(n_sites) if p4[s, a, 0] != 0.0]
            if len(taps) < min_votes:
                continue
            mus = [float(p4[s, a, 3]) for s in taps]
            inv_sds = [-1.0] * len(taps)  # negative inv_sd selects exact K-of-M vote mode
            agg_gates.append(
                AggGateSpec(
                    axis_id=a,
                    tap_sites=np.array(taps, dtype=np.uint32),
                    tap_mu=np.array(mus, dtype=np.float32),
                    tap_inv_sd=np.array(inv_sds, dtype=np.float32),
                    ema_alpha=1.0,
                    agg_thresh=float(min_votes) - 0.5,
                    k_consec=1,
                    decay_rate=1,
                )
            )

    return BGASidecar(
        version=3,
        n_layers=src.n_layers,
        n_embd=src.n_embd,
        params4=p4,
        dir_v=dv,
        det_v=det,
        gen=src.gen + 1,
        axis_modes=modes,
        axis_stage_masks=stage_masks,
        agg_gates=agg_gates,
    )


def main() -> int:
    ap = argparse.ArgumentParser(description="Upgrade a BGA v1/v2 sidecar to BGA3 with BGX3 protections.")
    ap.add_argument("input", help="Source .bga path")
    ap.add_argument("output", help="Destination BGA3 .bga path")
    ap.add_argument("--stage", choices=tuple(STAGE_CHOICES.keys()), default="decode")
    ap.add_argument("--min-votes", type=int, default=2, help="Cross-layer consensus vote threshold (0 = disable).")
    ap.add_argument("--spherical", action="store_true", help="Convert linear axes to norm-preserving spherical rotation.")
    ap.add_argument("--norms-npz", default=None, help="Optional .npz containing `pos` [B, 2*L, N] for per-site ||y|| scaling.")
    ap.add_argument("--default-norm", type=float, default=20.0)
    ap.add_argument("--spherical-scale", type=float, default=1.0)
    args = ap.parse_args()

    src = load_bga(args.input)
    site_norms = None
    if args.norms_npz:
        d = np.load(args.norms_npz)
        arr = d["pos"] if "pos" in d else d[d.files[0]]
        site_norms = np.mean(np.linalg.norm(arr.astype(np.float32), axis=-1), axis=0)

    out = upgrade_sidecar(
        src,
        stage=args.stage,
        min_votes=args.min_votes,
        spherical=args.spherical,
        site_norms=site_norms,
        default_norm=args.default_norm,
        spherical_scale=args.spherical_scale,
    )
    save_bga(args.output, out)
    print(f"Upgraded {args.input} -> {args.output}: {out.summary()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
