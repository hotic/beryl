#!/usr/bin/env python3
"""Neutral end-to-end calibration example: conciseness & overthinking control sidecars.

Demonstrates the complete Beryl calibration pipeline without requiring model weights:
1. Runs grouped 5-fold OOF CT scan across sublayer sites.
2. Fits two orthogonal BGA3 steering axes (conciseness + anti-sycophancy) with
   zero-FPR thresholds and norm-preserving spherical rotation.
3. Fits a read-only overthinking probe (`BOP1` chunk) and embeds both into one `.bga` file.
4. Serializes and verifies the unified `.bga` file via Beryl's wire validator.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile

import numpy as np

_ROOT = Path(__file__).resolve().parents[2]
for _p in (_ROOT / "python", _ROOT / "calibration"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from beryl.bundle import load_bundle, save_bundle  # noqa: E402
from beryl.calibration import calibrate_zero_fpr_threshold, orthogonalize_axes  # noqa: E402
from beryl.format import AxisMode, BGASidecar  # noqa: E402
from beryl.ops import apply_bga_site  # noqa: E402
from calibrate_bop import fit_overthink_probe  # noqa: E402
from ct_scan import run_grouped_ct_scan  # noqa: E402


def run_demo(seed: int = 2026) -> dict[str, object]:
    rng = np.random.default_rng(seed)
    n_layers, n_embd = 4, 64
    n_sites = 2 * n_layers
    n_groups = 20
    toks_per_group = 12
    n_samples = n_groups * toks_per_group

    group_ids = np.repeat(np.arange(n_groups), toks_per_group)
    labels_axis0 = (group_ids >= (n_groups // 2)).astype(np.int8)
    labels_axis1 = ((group_ids % 2) == 1).astype(np.int8)

    u_concise = rng.standard_normal(n_embd).astype(np.float32)
    u_concise /= np.linalg.norm(u_concise)
    u_honest = rng.standard_normal(n_embd).astype(np.float32)
    u_honest /= np.linalg.norm(u_honest)

    acts = {s: rng.standard_normal((n_samples, n_embd)).astype(np.float32) for s in range(n_sites)}
    for s in (2, 4, 6):
        acts[s][labels_axis0 == 1] += 3.2 * u_concise
        acts[s][labels_axis1 == 1] += 2.8 * u_honest

    ct0 = run_grouped_ct_scan(acts, labels_axis0, group_ids)
    ct1 = run_grouped_ct_scan(acts, labels_axis1, group_ids)

    p4 = np.zeros((n_sites, 2, 4), dtype=np.float32)
    dir_v = np.zeros((n_sites, 2, n_embd), dtype=np.float32)
    det_v = np.zeros((n_sites, 2, n_embd), dtype=np.float32)

    ct0_map = {r.site: r for r in ct0}
    ct1_map = {r.site: r for r in ct1}
    top_sites = [r.site for r in ct0[:3]]
    for s in top_sites:
        r0, r1 = ct0_map[s], ct1_map[s]
        dir_v[s, 0] = r0.dir_vec
        dir_v[s, 1] = r1.dir_vec
        det_v[s, 0] = r0.det_vec
        det_v[s, 1] = r1.det_vec
        th0 = calibrate_zero_fpr_threshold(acts[s][labels_axis0 == 0] @ r0.det_vec, hard_clamp_max=True)
        th1 = calibrate_zero_fpr_threshold(acts[s][labels_axis1 == 0] @ r1.det_vec, hard_clamp_max=True)
        p4[s, 0] = [0.25, r0.neg_mean, 0.0, th0]
        p4[s, 1] = [0.25, r1.neg_mean, 0.0, th1]

    # Orthogonalize multi-axis directions per site so axes never interfere.
    dir_v = orthogonalize_axes(dir_v, priority=[0, 1])

    sc = BGASidecar(
        version=3,
        n_layers=n_layers,
        n_embd=n_embd,
        params4=p4,
        dir_v=dir_v,
        det_v=det_v,
        axis_modes=[AxisMode.SPHERICAL, AxisMode.SPHERICAL],
    )
    bop, bop_summary = fit_overthink_probe(
        acts, labels_axis0, group_ids, n_layers=n_layers, n_embd=n_embd, top_k_sites=3
    )

    with tempfile.TemporaryDirectory() as td:
        bga_path = save_bundle(Path(td) / "benign_demo_v3.bga", sidecar=sc, bop=bop)
        probe_only_path = save_bundle(Path(td) / "benign_overthink_only.bga", bop=bop)
        loaded = load_bundle(bga_path, require_stateless=True)
        loaded_probe = load_bundle(probe_only_path)
        assert loaded.sidecar is not None and loaded.bop is not None and loaded_probe.bop is not None

        # Verify 0-ULP on benign negative pool at top site.
        s0 = top_sites[0]
        benign_both = acts[s0][(labels_axis0 == 0) & (labels_axis1 == 0)]
        out_b, st_b = apply_bga_site(benign_both, loaded.sidecar, site=s0)
        exact_0ulp = bool(np.array_equal(out_b.view(np.uint32), benign_both.view(np.uint32)))

        return {
            "top_sites_axis0": [(r.site, round(r.oof_auroc, 4)) for r in ct0[:3]],
            "bga_bytes": bga_path.stat().st_size,
            "probe_only_bga_bytes": probe_only_path.stat().st_size,
            "probe_sites": [(s, round(auc, 4)) for s, auc in bop_summary],
            "probe_loaded_count": len(loaded_probe.bop.specs),
            "benign_0ulp_exact": exact_0ulp,
            "benign_modified_tokens": st_b.n_modified,
        }


if __name__ == "__main__":
    print(json.dumps(run_demo(), indent=2))
