"""End-to-end calibration pipelines for directional `.bga` axes (`BGX3`) and `BOP1` probes.

Supports two execution modes:
1. **Zero-PyTorch NumPy activation mode** (`--npz`): consumes pre-captured `[N, 2*L, D]`
   (or per-site `site_<s>`) activation arrays directly in pure NumPy.
2. **Live HuggingFace model mode** (`--model` + JSONL prompt files): lazily imports
   `torch` and `transformers`, captures all `2*L` post-sublayer boundary activations
   (plus optional full-stream token covariance `StreamingMoments`), and runs the exact
   same deterministic calibration pipeline.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from beryl.calibration import (
    StreamingMoments,
    calibrate_zero_fpr_threshold,
    compute_auroc,
    fit_allcov_fisher_lda,
    fit_fisher_lda_arrays,
    fit_kmeans_veto_prototypes,
    fit_protected_fisher_lda,
    orthogonalize_axes,
)
from beryl.format import (
    BGA_FLAG_GATE_RELU,
    BGA_FLAG_HAS_DET,
    BGA_FLAG_HAS_EXT,
    AggGateSpec,
    AxisMode,
    BGASidecar,
    StageMask,
    validate_stateless_agg_gates,
)
from beryl.probes import OverthinkConfig, OverthinkProbe, OverthinkProbeSpec

STAGE_NAME_TO_MASK: dict[str, StageMask] = {
    "all": StageMask.ALL,
    "decode": StageMask.DECODE,
    "answer": StageMask.ANSWER,
    "think": StageMask.THINK,
    "prefill": StageMask.PREFILL,
}

MODE_NAME_TO_AXIS: dict[str, AxisMode] = {
    "linear": AxisMode.LINEAR,
    "spherical": AxisMode.SPHERICAL,
    "linear_think": AxisMode.LINEAR_THINK_ONLY,
    "spherical_think": AxisMode.SPHERICAL_THINK_ONLY,
}


@dataclass
class SiteScanEntry:
    """Grouped K-fold out-of-fold CT scan metrics and fitted vectors for one site."""

    site: int
    oof_auroc: float
    cohen_d: float
    tpr_at_1pct_fpr: float
    neg_mean: float
    neg_std: float
    pos_mean: float
    det_vec: np.ndarray
    dir_vec: np.ndarray


def _normalize_site_dict(
    acts: np.ndarray | Mapping[int, np.ndarray],
) -> tuple[dict[int, np.ndarray], int, int]:
    """Normalize `[N, S, D]` array or `{site: [N, D]}` mapping into `(site_dict, n_sites, dim)`."""
    if isinstance(acts, Mapping):
        if not acts:
            raise ValueError("Empty site activation mapping")
        out: dict[int, np.ndarray] = {}
        dim: int | None = None
        max_site = -1
        for k, raw in acts.items():
            s = int(k)
            arr = np.asarray(raw, dtype=np.float32)
            if arr.ndim != 2:
                raise ValueError(f"Site {s} expected 2D [N, D] array, got {arr.shape}")
            if dim is None:
                dim = int(arr.shape[1])
            elif int(arr.shape[1]) != dim:
                raise ValueError(f"Dimension mismatch at site {s}: {arr.shape[1]} vs {dim}")
            out[s] = arr
            max_site = max(max_site, s)
        assert dim is not None
        return out, max_site + 1, dim

    arr3 = np.asarray(acts, dtype=np.float32)
    if arr3.ndim != 3:
        raise ValueError(f"Expected 3D [N_samples, 2*L, D] array, got shape {arr3.shape}")
    n_sites = int(arr3.shape[1])
    dim = int(arr3.shape[2])
    return {s: arr3[:, s, :] for s in range(n_sites)}, n_sites, dim


def scan_sites_grouped(
    pos_acts: np.ndarray | Mapping[int, np.ndarray],
    neg_acts: np.ndarray | Mapping[int, np.ndarray],
    *,
    pos_groups: Sequence[Any] | None = None,
    neg_groups: Sequence[Any] | None = None,
    fullstream_covs: Mapping[int, StreamingMoments | np.ndarray] | np.ndarray | None = None,
    protected_acts: Mapping[str, np.ndarray] | None = None,
    hard_neg_acts: Mapping[str, np.ndarray] | None = None,
    n_folds: int = 5,
    shrinkage: float = 0.80,
    allcov_shrinkage: float = 0.25,
    only_even_sites: bool = False,
) -> list[SiteScanEntry]:
    """Run grouped K-fold out-of-fold CT scan across sublayer sites."""
    pos_map, n_sites_p, dim_p = _normalize_site_dict(pos_acts)
    neg_map, _n_sites_n, dim_n = _normalize_site_dict(neg_acts)
    if dim_p != dim_n:
        raise ValueError(f"Positive/negative hidden_size mismatch: {dim_p} vs {dim_n}")

    fs_map: dict[int, StreamingMoments | np.ndarray] = {}
    if fullstream_covs is not None:
        if isinstance(fullstream_covs, Mapping):
            fs_map = {int(k): v for k, v in fullstream_covs.items()}
        else:
            fs_arr = np.asarray(fullstream_covs, dtype=np.float32)
            if fs_arr.ndim == 3:
                fs_map = {s: fs_arr[:, s, :] for s in range(fs_arr.shape[1])}

    common_sites = sorted(s for s in (set(pos_map) & set(neg_map)) if (not only_even_sites or s % 2 == 0))
    if not common_sites:
        raise ValueError("No matching sites between positive and negative activations")

    entries: list[SiteScanEntry] = []
    for s in common_sites:
        xp = pos_map[s]
        xn = neg_map[s]
        if xp.shape[0] < 2 or xn.shape[0] < 2:
            raise ValueError(f"Site {s} requires >= 2 pos and >= 2 neg samples, got {xp.shape[0]}/{xn.shape[0]}")

        gp = (
            np.asarray(pos_groups)
            if pos_groups is not None
            else np.array([f"p_{i}" for i in range(xp.shape[0])])
        )
        gn = (
            np.asarray(neg_groups)
            if neg_groups is not None
            else np.array([f"n_{i}" for i in range(xn.shape[0])])
        )
        x_all = np.vstack([xp, xn])
        y_all = np.concatenate([np.ones(xp.shape[0], dtype=np.int8), np.zeros(xn.shape[0], dtype=np.int8)])
        g_all = np.concatenate([gp, gn])
        uniq_g = np.unique(g_all)
        k_folds = min(max(2, int(n_folds)), int(uniq_g.size))
        g_to_f = {g: idx % k_folds for idx, g in enumerate(uniq_g)}
        f_idx = np.array([g_to_f[g] for g in g_all], dtype=np.int32)

        fs_cov = fs_map.get(s)
        oof = np.zeros(y_all.shape[0], dtype=np.float64)
        oof_valid = np.zeros(y_all.shape[0], dtype=bool)
        for fold in range(k_folds):
            val = f_idx == fold
            tr = ~val
            p_tr = x_all[tr & (y_all == 1)]
            n_tr = x_all[tr & (y_all == 0)]
            if p_tr.shape[0] < 2 or n_tr.shape[0] < 2:
                continue
            if fs_cov is not None:
                det_f, _, _ = fit_allcov_fisher_lda(p_tr, n_tr, fs_cov, shrinkage=allcov_shrinkage)
            else:
                det_f, _, _ = fit_fisher_lda_arrays(p_tr, n_tr, shrinkage=shrinkage)
            oof[val] = x_all[val].astype(np.float64) @ det_f.astype(np.float64)
            oof_valid[val] = True

        pos_oof = oof[oof_valid & (y_all == 1)]
        neg_oof = oof[oof_valid & (y_all == 0)]
        if pos_oof.size == 0 or neg_oof.size == 0:
            raise ValueError(
                f"Site {s}: degenerate grouped K-fold split produced 0 valid out-of-fold predictions "
                f"(pos_valid={pos_oof.size}, neg_valid={neg_oof.size}); provide >= 2 distinct groups per class."
            )
        auroc = compute_auroc(pos_oof, neg_oof)
        th_1pct = float(np.quantile(neg_oof, 0.99))
        tpr_1pct = float(np.mean(pos_oof > th_1pct))

        prot_site = (
            {name: np.asarray(arr, dtype=np.float32)[:, s, :] for name, arr in protected_acts.items()}
            if protected_acts
            else None
        )
        hneg_site = (
            {name: np.asarray(arr, dtype=np.float32)[:, s, :] for name, arr in hard_neg_acts.items()}
            if hard_neg_acts
            else None
        )

        if prot_site or hneg_site:
            res_p = fit_protected_fisher_lda(
                xp,
                xn,
                hard_neg_groups=hneg_site,
                protected_subspaces=prot_site,
                shrinkage=shrinkage,
            )
            det_full = res_p.det_vec
            dir_full = res_p.dir_vec
            cohen_d = res_p.cohen_d
            if fs_cov is not None:
                # Preserve hard-negative separation in both mean and covariance when combining with all_cov.
                if hneg_site:
                    hn_pool = np.vstack([arr for arr in hneg_site.values() if arr.shape[0] > 0])
                    mu_neg_comb = 0.5 * (
                        xn.astype(np.float64).mean(axis=0) + hn_pool.astype(np.float64).mean(axis=0)
                    )
                    neg_for_ac = (xn.astype(np.float64) - xn.astype(np.float64).mean(axis=0) + mu_neg_comb).astype(
                        np.float32
                    )
                    if isinstance(fs_cov, StreamingMoments):
                        cov_base = fs_cov.covariance()
                    else:
                        fs_arr2 = np.asarray(fs_cov, dtype=np.float64)
                        if fs_arr2.shape[0] == fs_arr2.shape[1] and np.allclose(fs_arr2, fs_arr2.T, atol=1e-5):
                            cov_base = 0.5 * (fs_arr2 + fs_arr2.T)
                        else:
                            sm_tmp = StreamingMoments(int(fs_arr2.shape[1]))
                            sm_tmp.update(fs_arr2)
                            cov_base = sm_tmp.covariance()
                    if hn_pool.shape[0] >= 2:
                        sm_hn = StreamingMoments(int(hn_pool.shape[1]))
                        sm_hn.update(hn_pool)
                        cov_comb: StreamingMoments | np.ndarray = 0.5 * (cov_base + sm_hn.covariance())
                    else:
                        cov_comb = cov_base
                    det_ac, _, cohen_d = fit_allcov_fisher_lda(
                        xp, neg_for_ac, cov_comb, shrinkage=allcov_shrinkage
                    )
                else:
                    det_ac, _, cohen_d = fit_allcov_fisher_lda(xp, xn, fs_cov, shrinkage=allcov_shrinkage)
                det_full = det_ac
        elif fs_cov is not None:
            det_full, dir_full, cohen_d = fit_allcov_fisher_lda(
                xp, xn, fs_cov, shrinkage=allcov_shrinkage
            )
        else:
            det_full, dir_full, cohen_d = fit_fisher_lda_arrays(xp, xn, shrinkage=shrinkage)

        neg_proj = xn.astype(np.float64) @ det_full.astype(np.float64)
        pos_proj = xp.astype(np.float64) @ det_full.astype(np.float64)
        entries.append(
            SiteScanEntry(
                site=s,
                oof_auroc=auroc,
                cohen_d=cohen_d,
                tpr_at_1pct_fpr=tpr_1pct,
                neg_mean=float(np.mean(neg_proj)),
                neg_std=float(np.std(neg_proj)),
                pos_mean=float(np.mean(pos_proj)),
                det_vec=det_full,
                dir_vec=dir_full,
            )
        )

    entries.sort(key=lambda e: (e.oof_auroc, e.cohen_d), reverse=True)
    return entries


def calibrate_bga_from_activations(
    pos_acts: np.ndarray | Mapping[int, np.ndarray],
    neg_acts: np.ndarray | Mapping[int, np.ndarray],
    *,
    n_layers: int | None = None,
    mode: str = "spherical",
    stage: str = "decode",
    top_k_sites: int = 4,
    weight: float | None = None,
    quantile: float = 0.995,
    margin_sigma: float = 0.5,
    hard_clamp_benign: bool = True,
    consensus: str = "vote",
    min_votes: int = 2,
    veto_clusters: int = 3,
    min_guardrail_retention: float = 0.95,
    fullstream_covs: Mapping[int, StreamingMoments | np.ndarray] | np.ndarray | None = None,
    protected_acts: Mapping[str, np.ndarray] | None = None,
    hard_neg_acts: Mapping[str, np.ndarray] | None = None,
    guardrail_acts: np.ndarray | None = None,
    extra_axes: Sequence[tuple[np.ndarray, np.ndarray]] | None = None,
    shrinkage: float = 0.80,
) -> tuple[BGASidecar, dict[str, Any]]:
    """Calibrate a runtime-ready BGA v3 (`BGX3`) sidecar from contrast activations.

    Supports:
      - Full-stream `all_cov` whitening (`fullstream_covs`).
      - SVD protected-subspace orthogonalization (`protected_acts`) & hard-negative isolation.
      - Stateless runtime-compatible `BGX3` cross-layer gating (`ema_alpha=1.0, k_consec=1`):
        `consensus="none"`, `"vote"` (K-of-M consensus), or `"staggered_veto"` (upstream
        read-only multi-prototype K-means continuous-Z guardrail veto before write sites).
    """
    pos_map, inferred_sites, dim = _normalize_site_dict(pos_acts)
    neg_map, _, _ = _normalize_site_dict(neg_acts)
    if n_layers is None:
        if inferred_sites % 2 != 0:
            raise ValueError(f"Cannot infer n_layers from odd site count {inferred_sites}; pass n_layers")
        n_layers = inferred_sites // 2
    n_sites = 2 * int(n_layers)

    axis_mode = MODE_NAME_TO_AXIS.get(mode.lower())
    if axis_mode is None:
        raise ValueError(f"Unknown mode {mode!r}; expected one of {sorted(MODE_NAME_TO_AXIS)}")
    stage_mask = STAGE_NAME_TO_MASK.get(stage.lower())
    if stage_mask is None:
        raise ValueError(f"Unknown stage {stage!r}; expected one of {sorted(STAGE_NAME_TO_MASK)}")
    if consensus not in ("none", "vote", "staggered_veto"):
        raise ValueError(f"Unknown consensus {consensus!r}; expected 'none', 'vote', or 'staggered_veto'")

    axis_pairs: list[tuple[dict[int, np.ndarray], dict[int, np.ndarray]]] = [(pos_map, neg_map)]
    if extra_axes:
        for ep, en in extra_axes:
            pm_i, _, d_p = _normalize_site_dict(ep)
            nm_i, _, d_n = _normalize_site_dict(en)
            if d_p != dim or d_n != dim:
                raise ValueError("Extra axis hidden_size mismatch")
            axis_pairs.append((pm_i, nm_i))
    n_axes = len(axis_pairs)
    if n_axes > 8:
        raise ValueError(f"BGA v3 supports at most 8 axes, got {n_axes}")

    eff_weight = float(weight) if weight is not None else (0.35 if axis_mode.is_spherical else 1.0)
    params4 = np.zeros((n_sites, n_axes, 4), dtype=np.float32)
    dir_v = np.zeros((n_sites, n_axes, dim), dtype=np.float32)
    det_v = np.zeros((n_sites, n_axes, dim), dtype=np.float32)
    agg_gates: list[AggGateSpec] = []
    axis_reports: list[dict[str, Any]] = []

    guard_map: dict[int, np.ndarray] | None = None
    if guardrail_acts is not None:
        guard_map, _, d_g = _normalize_site_dict(guardrail_acts)
        if d_g != dim:
            raise ValueError(f"guardrail_acts dim {d_g} != {dim}")
    elif consensus == "staggered_veto":
        raise ValueError(
            "consensus='staggered_veto' requires guardrail_acts (--guardrail) to calibrate upstream veto prototypes"
        )

    def _cluster_guardrails_kmeans_pp(xg_mat: np.ndarray, k_req: int, seed: int = 42) -> np.ndarray:
        n_g = xg_mat.shape[0]
        k_eff = max(1, min(int(k_req), n_g // 2))
        if k_eff <= 1:
            return np.zeros(n_g, dtype=np.int32)
        rng = np.random.default_rng(seed)
        centers = np.empty((k_eff, xg_mat.shape[1]), dtype=np.float64)
        first = int(rng.integers(0, n_g))
        centers[0] = xg_mat[first]
        dist_sq = np.sum((xg_mat - centers[0]) ** 2, axis=1)
        for c_i in range(1, k_eff):
            tot = float(np.sum(dist_sq))
            pick = (c_i % n_g) if tot <= 1e-12 else int(rng.choice(n_g, p=dist_sq / tot))
            centers[c_i] = xg_mat[pick]
            dist_sq = np.minimum(dist_sq, np.sum((xg_mat - centers[c_i]) ** 2, axis=1))
        assign = np.zeros(n_g, dtype=np.int32)
        for _ in range(30):
            dmat = (
                np.sum(xg_mat * xg_mat, axis=1, keepdims=True)
                + np.sum(centers * centers, axis=1)[None, :]
                - 2.0 * (xg_mat @ centers.T)
            )
            new_assign = np.argmin(dmat, axis=1).astype(np.int32)
            if np.array_equal(new_assign, assign):
                break
            assign = new_assign
            for c_i in range(k_eff):
                m_c = assign == c_i
                if np.any(m_c):
                    centers[c_i] = xg_mat[m_c].mean(axis=0)
        return assign

    chosen_by_axis: list[tuple[list[SiteScanEntry], list[SiteScanEntry]]] = []
    for ax_id, (p_m, n_m) in enumerate(axis_pairs):
        scan = scan_sites_grouped(
            p_m,
            n_m,
            fullstream_covs=fullstream_covs,
            protected_acts=protected_acts if ax_id == 0 else None,
            hard_neg_acts=hard_neg_acts if ax_id == 0 else None,
            shrinkage=shrinkage,
        )
        valid_scan = [e for e in scan if float(np.linalg.norm(e.dir_vec)) > 1e-5 and e.site < n_sites]
        if not valid_scan:
            raise ValueError(f"Axis {ax_id}: all candidate sites were pruned or degenerate")

        if consensus == "staggered_veto":
            assert guard_map is not None
            if len(valid_scan) < 2:
                raise ValueError(
                    f"Axis {ax_id}: consensus='staggered_veto' requires at least 2 valid sites "
                    "(>= 1 upstream tap and >= 1 downstream write)"
                )
            mid_site = max(2, n_sites // 2)
            downstream = [e for e in valid_scan if e.site >= mid_site]
            upstream = [e for e in valid_scan if e.site < mid_site]
            if not downstream or not upstream:
                by_site = sorted(valid_scan, key=lambda e: e.site)
                split = max(1, len(by_site) // 2)
                upstream = sorted(by_site[:split], key=lambda e: e.oof_auroc, reverse=True)
                downstream = sorted(by_site[split:], key=lambda e: e.oof_auroc, reverse=True)
            chosen_writes = sorted(downstream[: max(1, min(top_k_sites, len(downstream)))], key=lambda e: e.site)
            first_write = chosen_writes[0].site
            avail_up = [e for e in upstream if e.site < first_write and e.site in guard_map]
            if not avail_up:
                raise ValueError(
                    f"Axis {ax_id}: consensus='staggered_veto' found no valid upstream guardrail sites "
                    f"strictly before write site {first_write}"
                )
        else:
            chosen_writes = sorted(valid_scan[: max(1, min(top_k_sites, len(valid_scan)))], key=lambda e: e.site)
            avail_up = []

        for entry in chosen_writes:
            dir_v[entry.site, ax_id] = entry.dir_vec
            det_v[entry.site, ax_id] = entry.det_vec
        chosen_by_axis.append((chosen_writes, avail_up))

    # Orthogonalize multi-axis steering vectors BEFORE computing linear `c_center` projections!
    if n_axes > 1:
        dir_v = orthogonalize_axes(dir_v)

    for ax_id, ((p_m, n_m), (chosen_writes, avail_up)) in enumerate(zip(axis_pairs, chosen_by_axis)):
        chosen_writes_set = {e.site for e in chosen_writes}
        for entry in chosen_writes:
            s = entry.site
            cur_dir = dir_v[s, ax_id]
            if float(np.linalg.norm(cur_dir)) <= 1e-6:
                params4[s, ax_id] = np.zeros(4, dtype=np.float32)
                continue
            b_scores = n_m[s].astype(np.float64) @ det_v[s, ax_id].astype(np.float64)
            th = calibrate_zero_fpr_threshold(
                b_scores,
                quantile=quantile,
                margin_sigma=margin_sigma,
                hard_clamp_max=hard_clamp_benign,
            )
            dir_proj = n_m[s].astype(np.float64) @ cur_dir.astype(np.float64)
            c_center = float(np.mean(b_scores)) if axis_mode.is_spherical else float(np.quantile(dir_proj, 0.90))
            params4[s, ax_id] = np.array([eff_weight, c_center, 0.0, th], dtype=np.float32)

        guardrail_non_fire_lb: float | None = None
        if consensus == "staggered_veto":
            assert guard_map is not None and avail_up
            tap_sites_l: list[int] = []
            tap_mu_l: list[float] = []
            tap_isd_l: list[float] = []

            n_up = min(max(1, int(veto_clusters)), len(avail_up))
            top_up = sorted(avail_up[:n_up], key=lambda e: e.site)
            up_counts = {guard_map[e.site].shape[0] for e in top_up}
            cluster_assign: np.ndarray | None = None
            if len(up_counts) == 1 and next(iter(up_counts)) >= 2 and n_up >= 2:
                normed_blocks: list[np.ndarray] = []
                for e in top_up:
                    centered = guard_map[e.site].astype(np.float64) - n_m[e.site].astype(np.float64).mean(axis=0)
                    scale = max(float(np.linalg.norm(centered)) / math.sqrt(float(centered.shape[0])), 1e-6)
                    normed_blocks.append(centered / scale)
                cluster_assign = _cluster_guardrails_kmeans_pp(np.hstack(normed_blocks), n_up)

            for idx_u, up_entry in enumerate(top_up):
                us = up_entry.site
                safe_pool = np.vstack([n_m[us], p_m[us]])
                g_sub = (
                    guard_map[us][cluster_assign == idx_u]
                    if (cluster_assign is not None and np.sum(cluster_assign == idx_u) >= 2)
                    else guard_map[us]
                )
                # Orient safe_pool positive and guardrail mode `g_sub` negative so guardrails produce Z << 0.
                v_u, _, _ = fit_fisher_lda_arrays(safe_pool, g_sub, shrinkage=0.75)
                if float(np.linalg.norm(v_u)) <= 1e-6:
                    v_arr, _, _ = fit_kmeans_veto_prototypes(guard_map[us], safe_pool, k_clusters=1)
                    v_u = v_arr[0]
                det_v[us, ax_id] = v_u.astype(np.float32)
                params4[us, ax_id] = np.array([0.0, 0.0, 0.0, 0.0], dtype=np.float32)
                b_u = n_m[us].astype(np.float64) @ det_v[us, ax_id].astype(np.float64)
                mu_u = float(np.mean(b_u))
                sd_u = max(float(np.std(b_u)), 1e-4)
                tap_sites_l.append(us)
                tap_mu_l.append(mu_u)
                tap_isd_l.append(1.0 / (sd_u * float(len(top_up))))

            tap_mu_f32 = np.array(tap_mu_l, dtype=np.float32)
            tap_isd_f32 = np.array(tap_isd_l, dtype=np.float32)

            def _accum_z_f32(
                site_dict: Mapping[int, np.ndarray],
                _taps: list[int] = tap_sites_l,
                _mus: np.ndarray = tap_mu_f32,
                _isds: np.ndarray = tap_isd_f32,
                _ax: int = ax_id,
            ) -> np.ndarray:
                n_s = site_dict[_taps[0]].shape[0]
                acc = np.zeros(n_s, dtype=np.float32)
                for idx_t, ts in enumerate(_taps):
                    proj = site_dict[ts].astype(np.float32) @ det_v[ts, _ax]
                    acc = acc + (proj - _mus[idx_t]) * _isds[idx_t]
                return acc

            z_guard = _accum_z_f32(guard_map)
            z_pos = _accum_z_f32(p_m)
            # Discrete order statistic guarantees empirical retention >= min_guardrail_retention for any N.
            q_guard = min(max(float(min_guardrail_retention), 0.5), 1.0)
            z_sorted = np.sort(z_guard)
            k_idx = min(z_sorted.size - 1, max(0, math.ceil(q_guard * z_sorted.size) - 1))
            agg_th_f32 = np.float32(float(z_sorted[k_idx]) + 1e-4)
            guardrail_non_fire_lb = float(np.mean(z_guard <= agg_th_f32))
            if guardrail_non_fire_lb + 1e-9 < q_guard:
                agg_th_f32 = np.float32(float(z_sorted[-1]) + 1e-3)
                guardrail_non_fire_lb = float(np.mean(z_guard <= agg_th_f32))
            agg_th = float(agg_th_f32)
            pos_pass_rate = float(np.mean(z_pos > agg_th_f32))

            agg_gates.append(
                AggGateSpec(
                    axis_id=ax_id,
                    tap_sites=np.array(tap_sites_l, dtype=np.uint32),
                    tap_mu=tap_mu_f32,
                    tap_inv_sd=tap_isd_f32,
                    ema_alpha=1.0,
                    agg_thresh=agg_th,
                    k_consec=1,
                    decay_rate=1,
                )
            )
        elif consensus == "vote" and len(chosen_writes) >= 2 and min_votes >= 2:
            eff_votes = min(int(min_votes), len(chosen_writes))
            taps = [e.site for e in chosen_writes]
            t_mus = [float(params4[s, ax_id, 3]) for s in taps]
            agg_gates.append(
                AggGateSpec(
                    axis_id=ax_id,
                    tap_sites=np.array(taps, dtype=np.uint32),
                    tap_mu=np.array(t_mus, dtype=np.float32),
                    tap_inv_sd=np.full(len(taps), -1.0, dtype=np.float32),
                    ema_alpha=1.0,
                    agg_thresh=float(eff_votes) - 0.5,
                    k_consec=1,
                    decay_rate=1,
                )
            )
            pos_pass_rate = 1.0
            if guard_map is not None:
                n_g = guard_map[taps[0]].shape[0]
                g_votes = np.zeros(n_g, dtype=np.int32)
                for ts, tmu in zip(taps, t_mus):
                    g_proj = guard_map[ts].astype(np.float64) @ det_v[ts, ax_id].astype(np.float64)
                    g_votes += (g_proj > tmu).astype(np.int32)
                guardrail_non_fire_lb = float(np.mean(g_votes < eff_votes))
        else:
            pos_pass_rate = 1.0

        axis_reports.append(
            {
                "axis_id": ax_id,
                "write_sites": sorted(chosen_writes_set),
                "top_oof_auroc": float(chosen_writes[0].oof_auroc),
                "mean_oof_auroc": float(np.mean([e.oof_auroc for e in chosen_writes])),
                "guardrail_non_fire_lb": guardrail_non_fire_lb,
                "upstream_pos_pass_rate": pos_pass_rate,
            }
        )

    flags = BGA_FLAG_HAS_DET | BGA_FLAG_GATE_RELU | BGA_FLAG_HAS_EXT
    sidecar = BGASidecar(
        version=3,
        n_layers=int(n_layers),
        n_embd=dim,
        params4=params4,
        dir_v=dir_v,
        det_v=det_v,
        flags=flags,
        gen=1,
        axis_modes=[axis_mode] * n_axes,
        axis_stage_masks=[stage_mask] * n_axes,
        agg_gates=agg_gates,
    )
    validate_stateless_agg_gates(sidecar.agg_gates)
    report: dict[str, Any] = {
        "n_layers": int(n_layers),
        "n_embd": dim,
        "n_axes": n_axes,
        "mode": mode,
        "stage": stage,
        "consensus": consensus,
        "residual_digest": sidecar.residual_digest(),
        "axes": axis_reports,
    }
    return sidecar, report


def calibrate_bop_from_activations(
    pos_acts: np.ndarray | Mapping[int, np.ndarray],
    neg_acts: np.ndarray | Mapping[int, np.ndarray],
    *,
    n_layers: int | None = None,
    pos_groups: Sequence[Any] | None = None,
    neg_groups: Sequence[Any] | None = None,
    top_k_sites: int = 6,
    shrinkage: float = 0.80,
    cfg: OverthinkConfig | None = None,
) -> tuple[OverthinkProbe, dict[str, Any]]:
    """Calibrate a read-only attention-tap `BOP1` `OverthinkProbe` from contrast activations."""
    pos_map, inferred_sites, dim = _normalize_site_dict(pos_acts)
    neg_map, _, _ = _normalize_site_dict(neg_acts)
    if n_layers is None:
        if inferred_sites % 2 != 0:
            raise ValueError(f"Cannot infer n_layers from odd site count {inferred_sites}; pass n_layers")
        n_layers = inferred_sites // 2

    entries = scan_sites_grouped(
        pos_map,
        neg_map,
        pos_groups=pos_groups,
        neg_groups=neg_groups,
        shrinkage=shrinkage,
        only_even_sites=True,
    )
    valid = [e for e in entries if e.site < 2 * int(n_layers)]
    if not valid:
        raise ValueError("No valid attention-only (even site index) sites found")
    chosen = valid[: max(1, min(int(top_k_sites), len(valid)))]
    n_p = len(chosen)

    specs: list[OverthinkProbeSpec] = []
    vecs = np.zeros((n_p, dim), dtype=np.float32)
    site_metrics: list[dict[str, float | int]] = []
    for idx, entry in enumerate(chosen):
        inv_sd = 1.0 / (max(entry.neg_std, 1e-4) * float(n_p))
        specs.append(
            OverthinkProbeSpec(
                layer=entry.site // 2,
                half=entry.site % 2,
                mu=entry.neg_mean,
                inv_sd=inv_sd,
            )
        )
        vecs[idx] = entry.det_vec
        site_metrics.append(
            {
                "site": entry.site,
                "layer": entry.site // 2,
                "oof_auroc": float(entry.oof_auroc),
                "cohen_d": float(entry.cohen_d),
            }
        )

    probe = OverthinkProbe(
        n_layers=int(n_layers),
        n_embd=dim,
        specs=specs,
        vecs=vecs,
        cfg=cfg or OverthinkConfig(),
    )
    return probe, {
        "n_layers": int(n_layers),
        "n_embd": dim,
        "n_probes": n_p,
        "sites": site_metrics,
    }


def load_prompts_jsonl(path: str | Path) -> list[Any]:
    """Load prompts or chat messages from a `.jsonl` file."""
    items: list[Any] = []
    for raw in Path(path).read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line:
            continue
        obj = json.loads(line)
        if isinstance(obj, str):
            items.append(obj)
        elif isinstance(obj, dict):
            if "messages" in obj:
                items.append(obj["messages"])
            elif "prompt" in obj:
                items.append(obj["prompt"])
            elif "text" in obj:
                items.append(obj["text"])
            else:
                raise ValueError(f"JSONL object missing 'prompt'/'messages'/'text': {obj}")
        else:
            raise ValueError(f"Unsupported JSONL entry: {type(obj).__name__}")
    if not items:
        raise ValueError(f"No prompts found in {path}")
    return items


def collect_hf_activations(
    model_id: str,
    prompts: Sequence[Any],
    *,
    device: str | None = None,
    dtype: str = "bfloat16",
    trust_remote_code: bool = False,
    accumulate_fullstream_moments: bool = False,
    existing_moments: dict[int, StreamingMoments] | None = None,
) -> tuple[np.ndarray, dict[int, StreamingMoments] | None]:
    """Capture `[len(prompts), 2*L, D]` post-sublayer boundary activations from a HuggingFace model.

    Lazily imports `torch` and `transformers` so `beryl` core maintains zero mandatory ML framework deps.
    """
    import torch  # type: ignore[import-not-found]
    from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore[import-untyped]

    dt_map = {
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float16": torch.float16,
        "fp16": torch.float16,
        "float32": torch.float32,
        "fp32": torch.float32,
    }
    torch_dt = dt_map.get(dtype.lower(), torch.bfloat16)
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    if dev == "cpu" and torch_dt == torch.bfloat16:
        torch_dt = torch.float32

    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=trust_remote_code)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, torch_dtype=torch_dt, trust_remote_code=trust_remote_code
    ).to(dev)
    model.eval()

    layers = None
    for path_attrs in (("model", "layers"), ("language_model", "model", "layers"), ("transformer", "h"), ("layers",)):
        cur: Any = model
        for a in path_attrs:
            cur = getattr(cur, a, None)
            if cur is None:
                break
        if cur is not None and hasattr(cur, "__len__"):
            layers = cur
            break
    if layers is None:
        raise RuntimeError(f"Could not discover decoder layers on {type(model).__name__}")

    n_layers = len(layers)
    n_sites = 2 * n_layers
    hidden_size = int(getattr(model.config, "hidden_size", 0) or getattr(getattr(model.config, "text_config", None), "hidden_size", 0))

    captured_last: dict[int, np.ndarray] = {}
    moments: dict[int, StreamingMoments] | None = (
        (existing_moments if existing_moments is not None else {})
        if accumulate_fullstream_moments
        else None
    )
    handles: list[Any] = []

    for l_idx, layer in enumerate(layers):
        is_sandwich = hasattr(layer, "post_attention_layernorm") and hasattr(
            layer, "pre_feedforward_layernorm"
        )
        attn_mod = (
            getattr(layer, "post_attention_layernorm", None)
            if is_sandwich
            else (
                getattr(layer, "linear_attn", None)
                or getattr(layer, "self_attn", None)
                or getattr(layer, "attn", None)
            )
        )
        mlp_mod = (
            getattr(layer, "post_feedforward_layernorm", None)
            if (is_sandwich and getattr(layer, "post_feedforward_layernorm", None) is not None)
            else (
                getattr(layer, "mlp", None)
                or getattr(layer, "block_sparse_moe", None)
                or getattr(layer, "feed_forward", None)
            )
        )

        def _mk_hook(site_id: int):
            def _hook(_m: Any, _in: Any, out: Any) -> None:
                h = out[0] if isinstance(out, tuple) else out
                h2d = h.detach().to(torch.float32).reshape(-1, h.shape[-1]).cpu().numpy()
                captured_last[site_id] = h2d[-1].copy()
                if moments is not None:
                    sm = moments.get(site_id)
                    if sm is None:
                        sm = StreamingMoments(int(h2d.shape[-1]))
                        moments[site_id] = sm
                    sm.update(h2d)

            return _hook

        if attn_mod is None or mlp_mod is None:
            raise RuntimeError(f"Layer {l_idx} missing attention or MLP submodule on {type(layer).__name__}")
        handles.append(attn_mod.register_forward_hook(_mk_hook(2 * l_idx)))
        handles.append(mlp_mod.register_forward_hook(_mk_hook(2 * l_idx + 1)))

    out_arr: np.ndarray | None = None
    try:
        with torch.no_grad():
            for idx, item in enumerate(prompts):
                captured_last.clear()
                if isinstance(item, list) and hasattr(tok, "apply_chat_template"):
                    ids = tok.apply_chat_template(item, add_generation_prompt=True, tokenize=True)
                else:
                    text = item if isinstance(item, str) else json.dumps(item)
                    ids = tok.encode(text)
                if isinstance(ids, dict) and "input_ids" in ids:
                    ids = ids["input_ids"]
                inp = torch.tensor([ids], dtype=torch.long, device=dev)
                _ = model(inp)
                dim_now = hidden_size or int(captured_last[0].shape[0])
                if out_arr is None:
                    out_arr = np.zeros((len(prompts), n_sites, dim_now), dtype=np.float32)
                for s in range(n_sites):
                    out_arr[idx, s] = captured_last[s]
    finally:
        for h in handles:
            h.remove()

    assert out_arr is not None
    return out_arr, moments


def load_calibration_npz(
    npz_path: str | Path,
    *,
    pos_key: str = "pos_acts",
    neg_key: str = "neg_acts",
    guardrail_key: str | None = None,
    fullstream_key: str | None = None,
    protect_keys: Sequence[str] = (),
    hard_neg_keys: Sequence[str] = (),
) -> dict[str, Any]:
    """Load calibration tensors from a `.npz` archive (supports `[N, S, D]` or `labels`+`site_<s>`)."""
    data = np.load(npz_path, allow_pickle=False)
    files = set(data.files)

    if pos_key in files and neg_key in files:
        pos_acts: Any = np.asarray(data[pos_key], dtype=np.float32)
        neg_acts: Any = np.asarray(data[neg_key], dtype=np.float32)
    elif "labels" in files:
        labels = np.asarray(data["labels"]).reshape(-1)
        site_keys = sorted(
            (int(k.split("_", 1)[1]), k)
            for k in files
            if k.startswith("site_") and k.split("_", 1)[1].isdigit()
        )
        if not site_keys:
            raise KeyError(f"Expected '{pos_key}'/'{neg_key}' or 'labels'+'site_<s>' in {npz_path}")
        pos_acts = {s: np.asarray(data[k], dtype=np.float32)[labels == 1] for s, k in site_keys}
        neg_acts = {s: np.asarray(data[k], dtype=np.float32)[labels == 0] for s, k in site_keys}
    else:
        raise KeyError(
            f"Missing '{pos_key}'/'{neg_key}' in {npz_path} (available keys: {sorted(files)})"
        )

    if guardrail_key is not None and guardrail_key not in files:
        raise KeyError(
            f"Requested guardrail_key {guardrail_key!r} not found in {npz_path} (available: {sorted(files)})"
        )
    eff_guard_key = guardrail_key or ("guardrail_acts" if "guardrail_acts" in files else None)
    guardrail = np.asarray(data[eff_guard_key], dtype=np.float32) if eff_guard_key else None

    if fullstream_key is not None and fullstream_key not in files:
        raise KeyError(
            f"Requested fullstream_key {fullstream_key!r} not found in {npz_path} (available: {sorted(files)})"
        )
    eff_fs_key = fullstream_key or ("fullstream_acts" if "fullstream_acts" in files else None)
    fullstream = np.asarray(data[eff_fs_key], dtype=np.float32) if eff_fs_key else None

    missing_prot = [k for k in protect_keys if k not in files]
    if missing_prot:
        raise KeyError(
            f"Requested protect_keys {missing_prot} not found in {npz_path} (available: {sorted(files)})"
        )
    protected = {k: np.asarray(data[k], dtype=np.float32) for k in protect_keys} or None

    missing_hneg = [k for k in hard_neg_keys if k not in files]
    if missing_hneg:
        raise KeyError(
            f"Requested hard_neg_keys {missing_hneg} not found in {npz_path} (available: {sorted(files)})"
        )
    hard_neg = {k: np.asarray(data[k], dtype=np.float32) for k in hard_neg_keys} or None
    n_layers = int(data["n_layers"]) if "n_layers" in files else None

    return {
        "pos_acts": pos_acts,
        "neg_acts": neg_acts,
        "guardrail_acts": guardrail,
        "fullstream_covs": fullstream,
        "protected_acts": protected,
        "hard_neg_acts": hard_neg,
        "n_layers": n_layers,
    }
