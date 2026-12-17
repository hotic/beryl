"""Calibrate a read-only ATTN-tap overthinking probe (`BOP1` chunk for `.bga`) from grouped reasoning traces."""

from __future__ import annotations

import numpy as np

from beryl.probes import OverthinkConfig, OverthinkProbe, OverthinkProbeSpec
from ct_scan import run_grouped_ct_scan


def fit_overthink_probe(
    attn_site_activations: dict[int, np.ndarray],
    labels: np.ndarray,
    group_ids: np.ndarray,
    *,
    n_layers: int,
    n_embd: int,
    top_k_sites: int = 6,
    shrinkage: float = 0.80,
    cfg: OverthinkConfig | None = None,
) -> tuple[OverthinkProbe, list[tuple[int, float]]]:
    """Select top-K attention-only sites (half=0) by grouped OOF AUROC and build an OverthinkProbe.

    Save the returned probe as a probe-only `.bga` (or combine with directional axes) via `beryl.save_bundle`.
    """
    attn_only = {s: v for s, v in attn_site_activations.items() if (s % 2) == 0}
    if not attn_only:
        raise ValueError("No attention-only (even site index) activations supplied")

    ct_results = run_grouped_ct_scan(attn_only, labels, group_ids, shrinkage=shrinkage)
    chosen = ct_results[: min(top_k_sites, len(ct_results))]
    n_p = len(chosen)

    specs: list[OverthinkProbeSpec] = []
    vecs = np.zeros((n_p, n_embd), dtype=np.float32)
    summary: list[tuple[int, float]] = []

    for i, res in enumerate(chosen):
        inv_sd = 1.0 / (max(res.neg_std, 1e-4) * float(n_p))
        specs.append(
            OverthinkProbeSpec(
                layer=res.site // 2,
                half=res.site % 2,
                mu=res.neg_mean,
                inv_sd=inv_sd,
            )
        )
        vecs[i] = res.det_vec
        summary.append((res.site, res.oof_auroc))

    probe = OverthinkProbe(
        n_layers=n_layers,
        n_embd=n_embd,
        specs=specs,
        vecs=vecs,
        cfg=cfg or OverthinkConfig(),
    )
    return probe, summary
