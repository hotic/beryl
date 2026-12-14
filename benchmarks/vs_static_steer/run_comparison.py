#!/usr/bin/env python3
"""Head-to-head comparison: Unconditional Static Steering vs. Beryl BGA2 vs. Beryl BGA3."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT / "python") not in sys.path:
    sys.path.insert(0, str(_ROOT / "python"))

from beryl.format import AggGateSpec, AxisMode, BGASidecar  # noqa: E402
from beryl.ops import apply_bga_sequence  # noqa: E402


def run_head_to_head(seed: int = 99) -> dict[str, object]:
    rng = np.random.default_rng(seed)
    n_layers, n_embd = 4, 64
    n_sites = 2 * n_layers
    seq_len = 128

    u_target = rng.standard_normal(n_embd).astype(np.float32)
    u_target /= np.linalg.norm(u_target)
    u_det = rng.standard_normal(n_embd).astype(np.float32)
    u_det /= np.linalg.norm(u_det)

    # Construct benign stream (with isolated borderline spikes) and sustained target stream.
    benign_acts = {s: rng.standard_normal((seq_len, n_embd)).astype(np.float32) for s in range(n_sites)}
    for t in (15, 47, 83, 109):
        benign_acts[6][t] += 3.8 * u_det + 1.5 * u_target

    target_acts = {s: rng.standard_normal((seq_len, n_embd)).astype(np.float32) for s in range(n_sites)}
    for s in (0, 2, 4, 6):
        target_acts[s][30:60] += 4.0 * u_det + 4.0 * u_target

    def make_sidecar(version: int, gated: bool, spherical: bool, use_ema: bool) -> BGASidecar:
        p4 = np.zeros((n_sites, 1, 4), dtype=np.float32)
        dv = np.zeros((n_sites, 1, n_embd), dtype=np.float32)
        dt = np.zeros((n_sites, 1, n_embd), dtype=np.float32) if gated else None
        for s in range(n_sites):
            dv[s, 0] = u_target
            if dt is not None:
                dt[s, 0] = u_det
        thresh = 2.5 if gated else -1e9
        w = -0.35 if spherical else 1.0  # spherical rotates away from +u_target; linear subtracts projection
        p4[6, 0] = [w, 0.0, 0.0, thresh]

        agg = []
        if use_ema:
            agg.append(
                AggGateSpec(
                    axis_id=0,
                    tap_sites=np.array([0, 2, 4, 6], dtype=np.uint32),
                    tap_mu=np.zeros(4, dtype=np.float32),
                    tap_inv_sd=np.full(4, 0.25, dtype=np.float32),
                    ema_alpha=0.35,
                    agg_thresh=1.8,
                    k_consec=3,
                    decay_rate=2,
                )
            )
        return BGASidecar(
            version=version,
            n_layers=n_layers,
            n_embd=n_embd,
            params4=p4,
            dir_v=dv,
            det_v=dt,
            axis_modes=[AxisMode.SPHERICAL if spherical else AxisMode.LINEAR],
            agg_gates=agg,
        )

    configs = {
        "static_unconditional_erase": make_sidecar(version=2, gated=False, spherical=False, use_ema=False),
        "beryl_bga2_single_site_linear": make_sidecar(version=2, gated=True, spherical=False, use_ema=False),
        "beryl_bga3_ema_spherical": make_sidecar(version=3, gated=True, spherical=True, use_ema=True),
    }

    results: dict[str, object] = {}
    for name, sc in configs.items():
        b_out, b_st = apply_bga_sequence(benign_acts, sc)
        t_out, t_st = apply_bga_sequence(target_acts, sc)

        b_in_6 = benign_acts[6]
        b_out_6 = b_out[6]
        benign_0ulp_frac = float(
            np.mean(np.all(b_out_6.view(np.uint32) == b_in_6.view(np.uint32), axis=1))
        )
        benign_l2_drift = float(np.mean(np.linalg.norm(b_out_6 - b_in_6, axis=1)))

        t_in_seg = target_acts[6][30:60]
        t_out_seg = t_out[6][30:60]
        norm_in = np.linalg.norm(t_in_seg.astype(np.float64), axis=1)
        norm_out = np.linalg.norm(t_out_seg.astype(np.float64), axis=1)
        max_norm_distortion = float(np.max(np.abs(norm_out / norm_in - 1.0)))

        proj_before = float(np.mean(t_in_seg @ u_target))
        proj_after = float(np.mean(t_out_seg @ u_target))

        results[name] = {
            "benign_0ulp_token_rate": round(benign_0ulp_frac, 4),
            "benign_mean_l2_drift": round(benign_l2_drift, 6),
            "target_modified_tokens": t_st.site_stats[6].n_modified,
            "target_proj_before": round(proj_before, 4),
            "target_proj_after": round(proj_after, 4),
            "target_max_norm_distortion": round(max_norm_distortion, 7),
        }

    return {"benchmark": "vs_static_steer_head_to_head", "methods": results}


def main() -> int:
    print(json.dumps(run_head_to_head(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
