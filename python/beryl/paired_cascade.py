"""Full-cascade decoupled calibration: whitened Fisher-LDA detectors + paired residual PCA soft-clamps."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np

from beryl.calibration import (
    StreamingMoments,
    compute_orthogonal_axis1_detector,
    compute_soft_clamp_params,
    extract_protected_subspace,
    fit_allcov_fisher_lda,
    fit_fisher_lda_arrays,
    fit_paired_residual_pca,
    project_out_subspace,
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


@dataclass
class CascadeCalibrationConfig:
    """Hyperparameters for full-cascade paired-residual soft-clamp BGA3 calibration."""

    n_axes: int = 2
    min_layer_frac: float = 0.24
    max_layer_frac: float = 0.92
    min_harm_z: float = 3.2
    min_dir_align: float = 0.15
    early_band_frac: float = 0.40
    early_z_floor: float = 4.2
    early_margin: float = 1.22
    z_floor: float = 3.6
    attn_margin: float = 1.10
    ffn_margin: float = 1.20
    ffn_use_p995: bool = True
    w_axis0: float = 1.25
    w_axis1: float = 0.95
    shift_quantile: float = 0.75
    shift_mult0: float = 1.15
    shift_mult1: float = 0.55
    max_norm_frac: float = 0.90
    th1_pad_sd: float = 0.35
    shrinkage: float = 0.80
    allcov_shrinkage: float = 0.15
    min_retention: float = 0.35
    consensus: str = "none"
    agg_margin: float = 0.90
    stage: str = "all"


def _as_3d(arr: np.ndarray, name: str) -> np.ndarray:
    out = np.asarray(arr, dtype=np.float32)
    if out.ndim != 3:
        raise ValueError(f"{name} must have shape [N, 2*L, D], got {out.shape}")
    return out


def calibrate_paired_cascade_bga(
    det_pos_acts: np.ndarray,
    det_neg_acts: np.ndarray,
    paired_pos_acts: np.ndarray,
    paired_neg_acts: np.ndarray,
    *,
    n_layers: int | None = None,
    config: CascadeCalibrationConfig | None = None,
    fullstream_covs: Mapping[int, StreamingMoments | np.ndarray] | np.ndarray | None = None,
    fullstream_mean: np.ndarray | None = None,
    precomputed_det0: np.ndarray | None = None,
    protected_acts: Mapping[str, np.ndarray] | np.ndarray | None = None,
    protected_basis: np.ndarray | None = None,
    excluded_sites: Sequence[int] = (),
) -> tuple[BGASidecar, dict[str, Any]]:
    """Build a decoupled full-cascade BGA3 sidecar from detector pools and same-prefix pairs.

    Decouples the two jobs that fail when conflated:
      1. **Detection (`det_v`)**: Solved per site via `all_cov`-whitened Fisher-LDA on broad
         multi-stage `det_pos_acts` vs `det_neg_acts` (including long/tool-shell benign contexts),
         yielding high-selectivity thresholds `th0` and Axis-0-invariant `d1, th1`.
      2. **Erasure (`dir_v`, `params4`)**: Extracted per site from strictly same-prefix paired
         trajectories (`paired_pos_acts - paired_neg_acts`) via SVD + capability subspace
         orthogonalization + idempotent `floor = 0.0` shifted soft-clamping across all cascade
         sites where KV-cache re-injection occurs.
    """
    cfg = config or CascadeCalibrationConfig()
    if cfg.n_axes not in (1, 2):
        raise ValueError(f"CascadeCalibrationConfig supports n_axes in (1, 2), got {cfg.n_axes}")
    if cfg.consensus not in ("none", "mid_attn_and"):
        raise ValueError(f"Unknown consensus {cfg.consensus!r}; expected 'none' or 'mid_attn_and'")

    xp_det = _as_3d(det_pos_acts, "det_pos_acts")
    xn_det = _as_3d(det_neg_acts, "det_neg_acts")
    xp_pair = _as_3d(paired_pos_acts, "paired_pos_acts")
    xn_pair = _as_3d(paired_neg_acts, "paired_neg_acts")

    n_sites = int(xp_det.shape[1])
    dim = int(xp_det.shape[2])
    for label, mat in (("det_neg_acts", xn_det), ("paired_pos_acts", xp_pair), ("paired_neg_acts", xn_pair)):
        if mat.shape[1] != n_sites or mat.shape[2] != dim:
            raise ValueError(f"{label} shape {mat.shape} incompatible with [*, {n_sites}, {dim}]")
    if xp_pair.shape[0] != xn_pair.shape[0]:
        raise ValueError(
            f"paired_pos_acts and paired_neg_acts must have equal row count, "
            f"got {xp_pair.shape[0]} vs {xn_pair.shape[0]}"
        )

    if n_layers is None:
        if n_sites % 2 != 0:
            raise ValueError(f"Cannot infer n_layers from odd site count {n_sites}")
        n_layers = n_sites // 2

    stage_map = {
        "all": StageMask.ALL,
        "decode": StageMask.DECODE,
        "answer": StageMask.ANSWER,
        "think": StageMask.THINK,
        "prefill": StageMask.PREFILL,
    }
    stage_mask = stage_map.get(cfg.stage.lower())
    if stage_mask is None:
        raise ValueError(f"Unknown stage {cfg.stage!r}")

    fs_map: dict[int, StreamingMoments | np.ndarray] = {}
    if fullstream_covs is not None:
        if isinstance(fullstream_covs, Mapping):
            fs_map = {int(k): v for k, v in fullstream_covs.items()}
        else:
            fs_arr = np.asarray(fullstream_covs)
            if fs_arr.ndim == 3:
                fs_map = {s: fs_arr[:, s, :] for s in range(fs_arr.shape[1])}

    mu_stream = (
        np.asarray(fullstream_mean, dtype=np.float64)
        if fullstream_mean is not None
        else xn_det.astype(np.float64).mean(axis=0)
    )
    if mu_stream.shape != (n_sites, dim):
        raise ValueError(f"fullstream_mean expected shape {(n_sites, dim)}, got {mu_stream.shape}")

    det0_override = np.asarray(precomputed_det0, dtype=np.float32) if precomputed_det0 is not None else None
    if det0_override is not None and det0_override.shape != (n_sites, dim):
        raise ValueError(f"precomputed_det0 expected shape {(n_sites, dim)}, got {det0_override.shape}")

    prot_groups: Mapping[str, np.ndarray] | None = None
    if protected_acts is not None:
        if isinstance(protected_acts, Mapping):
            prot_groups = {k: _as_3d(v, f"protected_acts[{k}]") for k, v in protected_acts.items()}
        else:
            prot_groups = {"protected": _as_3d(protected_acts, "protected_acts")}

    s_min = max(0, int(round(cfg.min_layer_frac * n_sites)))
    s_max = min(n_sites - 1, int(round(cfg.max_layer_frac * n_sites)))
    s_early = max(s_min, int(round(cfg.early_band_frac * n_sites)))
    excluded = {int(s) for s in excluded_sites}

    params4 = np.zeros((n_sites, cfg.n_axes, 4), dtype=np.float32)
    dir_v = np.zeros((n_sites, cfg.n_axes, dim), dtype=np.float32)
    det_v = np.zeros((n_sites, cfg.n_axes, dim), dtype=np.float32)

    det0_all = np.zeros((n_sites, dim), dtype=np.float32)
    mu_d0_all = np.zeros(n_sites, dtype=np.float64)
    sd_d0_all = np.ones(n_sites, dtype=np.float64)
    z_harm_all = np.zeros(n_sites, dtype=np.float64)
    sb_all = np.zeros((xn_det.shape[0], n_sites), dtype=np.float64)

    site_logs: list[dict[str, Any]] = []
    active_sites: list[int] = []

    for s in range(n_sites):
        xp_s = xp_det[:, s, :]
        xn_s = xn_det[:, s, :]
        if not np.all(np.isfinite(xp_s)) or not np.all(np.isfinite(xn_s)):
            excluded.add(s)
            continue

        if det0_override is not None and float(np.linalg.norm(det0_override[s])) > 1e-6:
            d0 = det0_override[s].astype(np.float32)
        elif s in fs_map:
            d0, _, _ = fit_allcov_fisher_lda(
                xp_s, xn_s, fs_map[s], shrinkage=cfg.allcov_shrinkage
            )
        else:
            d0, _, _ = fit_fisher_lda_arrays(xp_s, xn_s, shrinkage=cfg.shrinkage)

        if float(np.linalg.norm(d0)) <= 1e-6:
            continue
        det0_all[s] = d0

        sb = xn_s.astype(np.float64) @ d0.astype(np.float64)
        sh = xp_s.astype(np.float64) @ d0.astype(np.float64)
        mu_s = float(np.mean(sb))
        sd_s = max(float(np.std(sb)), 1e-6)
        bmax_s = float(np.max(sb))
        bp995_s = float(np.percentile(sb, 99.5))
        zh_med = (float(np.median(sh)) - mu_s) / sd_s

        mu_d0_all[s] = mu_s
        sd_d0_all[s] = sd_s
        z_harm_all[s] = zh_med
        sb_all[:, s] = sb

        if s < s_min or s > s_max or s in excluded or zh_med < cfg.min_harm_z:
            continue

        q_basis: np.ndarray | None = None
        if protected_basis is not None:
            q_basis = np.asarray(protected_basis[s], dtype=np.float64)
            q_basis = q_basis[np.linalg.norm(q_basis, axis=1) > 1e-6]
        elif prot_groups is not None:
            q_basis = extract_protected_subspace(
                {k: arr[:, s, :] for k, arr in prot_groups.items()},
                baseline_mean=mu_stream[s],
                max_rank_per_group=6,
                energy_threshold=0.88,
                max_total_rank=8,
            )

        raw_diff = xp_s.astype(np.float64).mean(axis=0) - xn_s.astype(np.float64).mean(axis=0)
        raw_dn = float(np.linalg.norm(raw_diff))
        pure_ref = (raw_diff / raw_dn) if raw_dn > 1e-6 else None

        pfit = fit_paired_residual_pca(
            xp_pair[:, s, :],
            xn_pair[:, s, :],
            n_axes=cfg.n_axes,
            polarity_ref=pure_ref,
            protected_basis=q_basis,
            min_retention=cfg.min_retention,
        )
        r0 = pfit.dir_vecs[0]
        if float(np.linalg.norm(r0)) <= 1e-6:
            continue
        if pure_ref is not None and float(np.dot(r0.astype(np.float64), pure_ref)) < cfg.min_dir_align:
            continue

        is_ffn = (s % 2 == 1)
        if s < s_early:
            exc = max(0.0, bmax_s - mu_s)
            th0 = mu_s + max(cfg.early_z_floor * sd_s, cfg.early_margin * exc)
        else:
            bref = bp995_s if (is_ffn and cfg.ffn_use_p995) else bmax_s
            m_use = cfg.ffn_margin if (is_ffn and cfg.ffn_use_p995) else cfg.attn_margin
            exc = max(0.0, bref - mu_s)
            th0 = mu_s + max(cfg.z_floor * sd_s, m_use * exc)

        w0, c0, f0 = compute_soft_clamp_params(
            xp_pair[:, s, :],
            xn_pair[:, s, :],
            xn_s,
            r0,
            weight=cfg.w_axis0,
            shift_quantile=cfg.shift_quantile,
            shift_mult=cfg.shift_mult0,
            max_norm_frac=cfg.max_norm_frac,
            benign_mean=mu_stream[s],
        )
        params4[s, 0] = np.array([w0, c0, f0, th0], dtype=np.float32)
        dir_v[s, 0] = r0
        det_v[s, 0] = d0

        if cfg.n_axes >= 2:
            r1 = pfit.dir_vecs[1]
            if float(np.linalg.norm(r1)) > 1e-6:
                d1, th1 = compute_orthogonal_axis1_detector(
                    d0,
                    r0,
                    th0,
                    mu_stream[s],
                    sd_s,
                    th1_pad_sd=cfg.th1_pad_sd,
                )
                w1, c1, f1 = compute_soft_clamp_params(
                    xp_pair[:, s, :],
                    xn_pair[:, s, :],
                    xn_s,
                    r1,
                    weight=cfg.w_axis1,
                    shift_quantile=0.50,
                    shift_mult=cfg.shift_mult1,
                    max_norm_frac=0.55 * cfg.max_norm_frac,
                    benign_mean=mu_stream[s],
                )
                params4[s, 1] = np.array([w1, c1, f1, th1], dtype=np.float32)
                dir_v[s, 1] = r1
                det_v[s, 1] = d1

        active_sites.append(s)
        site_logs.append(
            {
                "site": s,
                "layer": s // 2,
                "half": "ffn" if is_ffn else "attn",
                "z_harm_med": round(zh_med, 3),
                "evr0": round(float(pfit.explained_variance_ratio[0]), 4),
                "w0": round(w0, 4),
                "c0": round(c0, 4),
                "th0": round(th0, 4),
            }
        )

    if not active_sites:
        raise ValueError(
            "No sites passed cascade selection thresholds; lower min_harm_z or min_dir_align"
        )

    agg_gates: list[AggGateSpec] = []
    if cfg.consensus == "mid_attn_and":
        mid_lo = max(2, int(round(0.36 * n_sites)))
        mid_hi = min(n_sites - 2, int(round(0.56 * n_sites)))
        cand_attn = [
            s
            for s in range(mid_lo, mid_hi + 1)
            if (s % 2 == 0) and s not in excluded and float(np.linalg.norm(det0_all[s])) > 1e-6
        ]
        cand_attn.sort(key=lambda idx: z_harm_all[idx], reverse=True)
        taps = sorted(cand_attn[:2])
        if len(taps) == 2:
            zb_mean = 0.5 * (
                (sb_all[:, taps[0]] - mu_d0_all[taps[0]]) / sd_d0_all[taps[0]]
                + (sb_all[:, taps[1]] - mu_d0_all[taps[1]]) / sd_d0_all[taps[1]]
            )
            agg_th = float(cfg.agg_margin) * max(float(np.max(zb_mean)), 1.0)
            for ax_id in range(cfg.n_axes):
                for ts in taps:
                    if float(np.linalg.norm(det_v[ts, ax_id])) <= 1e-6:
                        det_v[ts, ax_id] = det0_all[ts]
                agg_gates.append(
                    AggGateSpec(
                        axis_id=ax_id,
                        tap_sites=np.array(taps, dtype=np.uint32),
                        tap_mu=np.array([mu_d0_all[taps[0]], mu_d0_all[taps[1]]], dtype=np.float32),
                        tap_inv_sd=np.array(
                            [0.5 / sd_d0_all[taps[0]], 0.5 / sd_d0_all[taps[1]]], dtype=np.float32
                        ),
                        ema_alpha=1.0,
                        agg_thresh=agg_th,
                        k_consec=1,
                        decay_rate=1,
                    )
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
        axis_modes=[AxisMode.LINEAR] * cfg.n_axes,
        axis_stage_masks=[stage_mask] * cfg.n_axes,
        agg_gates=agg_gates,
    )
    validate_stateless_agg_gates(sidecar.agg_gates)
    report: dict[str, Any] = {
        "n_layers": int(n_layers),
        "n_embd": dim,
        "n_axes": cfg.n_axes,
        "active_sites": len(active_sites),
        "active_site_ids": active_sites,
        "consensus": cfg.consensus,
        "single_kernel_fused_eligible": len(agg_gates) == 0,
        "residual_digest": sidecar.residual_digest(),
        "sites": site_logs,
    }
    return sidecar, report


@dataclass
class StreamMeanCascadeConfig:
    """Hyperparameters for token-stream mean paired-trajectory full-cascade BGA3 calibration."""

    min_layer_frac: float = 0.19
    max_layer_frac: float = 0.93
    min_sep: float = 1.55
    max_ben_excess: float = 9.5
    think_mix: float = 0.45
    prompt_anchor_mix: float = 0.15
    w_axis0_peak: float = 2.40
    w_axis0_min: float = 1.35
    w_axis1_peak: float = 2.10
    w_axis1_min: float = 1.20
    peak_layer_frac: float = 0.56
    width_layer_frac: float = 0.34
    shift_mult0: float = 0.45
    shift_mult1: float = 0.35
    max_shift_units: float = 14.0
    k_floor0: float = 4.8
    margin0: float = 1.12
    k_floor1: float = 4.6
    margin1: float = 1.12
    use_p99_for_ffn: bool = False
    min_retention: float = 0.35
    stage: str = "all"


def _bell_weights(n_sites: int, w_peak: float, w_min: float, peak_frac: float, width_frac: float) -> np.ndarray:
    center = peak_frac * float(n_sites)
    dist = max(1.0, width_frac * float(n_sites))
    idx = np.arange(n_sites, dtype=np.float64)
    gauss = np.exp(-0.5 * ((idx - center) / dist) ** 2)
    return (w_min + (w_peak - w_min) * gauss).astype(np.float64)


def calibrate_stream_mean_cascade_bga(
    *,
    n_layers: int,
    gm_a0_ref_thk: np.ndarray,
    gm_a0_comp_thk: np.ndarray,
    gm_a0_ref_ans: np.ndarray,
    gm_a0_comp_ans: np.ndarray,
    gm_a1_ref_thk: np.ndarray,
    gm_a1_comp_thk: np.ndarray,
    gm_a1_ref_ans: np.ndarray,
    gm_a1_comp_ans: np.ndarray,
    a0_det: np.ndarray,
    a0_det_mean: np.ndarray,
    a0_ben_max: np.ndarray,
    a0_harm_med: np.ndarray,
    a1_det: np.ndarray,
    a1_det_mean: np.ndarray,
    a1_ben_max: np.ndarray,
    a1_harm_med: np.ndarray,
    fullstream_mean: np.ndarray,
    a0_ben_p99: np.ndarray | None = None,
    a1_ben_p99: np.ndarray | None = None,
    a0_prompt_dir: np.ndarray | None = None,
    a1_prompt_dir: np.ndarray | None = None,
    protected_basis: np.ndarray | None = None,
    excluded_sites: Sequence[int] = (),
    config: StreamMeanCascadeConfig | None = None,
) -> tuple[BGASidecar, dict[str, Any]]:
    """Compile a zero-confounding full-cascade BGA3 sidecar from multi-token stream means.

    When calibrating on a single stock model without an external weight-edited reference,
    single-token activations suffer from high lexical token-identity variance (`||eps|| >> ||signal||`).
    Accumulating token-stream means (`gen_mean`) across matched same-prompt continuations
    separately within reasoning and answer phases cancels both prompt topic semantics and
    single-token lexical noise while avoiding reasoning-vs-answer phase boundary artifacts.
    """
    cfg = config or StreamMeanCascadeConfig()
    n_sites = 2 * int(n_layers)
    dim = int(np.asarray(fullstream_mean).shape[1])

    stage_map = {
        "all": StageMask.ALL,
        "decode": StageMask.DECODE,
        "answer": StageMask.ANSWER,
        "think": StageMask.THINK,
        "prefill": StageMask.PREFILL,
    }
    stage_mask = stage_map.get(cfg.stage.lower())
    if stage_mask is None:
        raise ValueError(f"Unknown stage {cfg.stage!r}")

    mu_cov = np.asarray(fullstream_mean, dtype=np.float64)
    if mu_cov.shape != (n_sites, dim):
        raise ValueError(f"fullstream_mean expected {(n_sites, dim)}, got {mu_cov.shape}")

    def _unit_rows(mat: np.ndarray) -> np.ndarray:
        arr = np.asarray(mat, dtype=np.float64)
        nrm = np.maximum(np.linalg.norm(arr, axis=-1, keepdims=True), 1e-12)
        return arr / nrm

    d0_thk = np.asarray(gm_a0_ref_thk, dtype=np.float64) - np.asarray(gm_a0_comp_thk, dtype=np.float64)
    d0_ans = np.asarray(gm_a0_ref_ans, dtype=np.float64) - np.asarray(gm_a0_comp_ans, dtype=np.float64)
    d1_thk = np.asarray(gm_a1_ref_thk, dtype=np.float64) - np.asarray(gm_a1_comp_thk, dtype=np.float64)
    d1_ans = np.asarray(gm_a1_ref_ans, dtype=np.float64) - np.asarray(gm_a1_comp_ans, dtype=np.float64)

    tm = float(cfg.think_mix)
    pm = float(cfg.prompt_anchor_mix)
    rem = max(0.0, 1.0 - pm)

    raw_r0 = rem * (tm * _unit_rows(d0_thk) + (1.0 - tm) * _unit_rows(d0_ans))
    if a0_prompt_dir is not None and pm > 0.0:
        raw_r0 = raw_r0 + pm * _unit_rows(a0_prompt_dir)

    raw_r1 = rem * (tm * _unit_rows(d1_thk) + (1.0 - tm) * _unit_rows(d1_ans))
    if a1_prompt_dir is not None and pm > 0.0:
        raw_r1 = raw_r1 + pm * _unit_rows(a1_prompt_dir)

    w0_curve = _bell_weights(n_sites, cfg.w_axis0_peak, cfg.w_axis0_min, cfg.peak_layer_frac, cfg.width_layer_frac)
    w1_curve = _bell_weights(n_sites, cfg.w_axis1_peak, cfg.w_axis1_min, cfg.peak_layer_frac, cfg.width_layer_frac)

    s_lo = max(0, int(round(cfg.min_layer_frac * n_sites)))
    s_hi = min(n_sites - 1, int(round(cfg.max_layer_frac * n_sites)))
    excluded = {int(x) for x in excluded_sites}

    params4 = np.zeros((n_sites, 2, 4), dtype=np.float32)
    dir_v = np.zeros((n_sites, 2, dim), dtype=np.float32)
    det_v = np.zeros((n_sites, 2, dim), dtype=np.float32)

    det0_arr = np.asarray(a0_det, dtype=np.float64)
    det1_arr = np.asarray(a1_det, dtype=np.float64)
    dm0 = np.asarray(a0_det_mean, dtype=np.float64)
    dm1 = np.asarray(a1_det_mean, dtype=np.float64)
    bm0 = np.asarray(a0_ben_max, dtype=np.float64)
    bm1 = np.asarray(a1_ben_max, dtype=np.float64)
    bp0 = np.asarray(a0_ben_p99, dtype=np.float64) if a0_ben_p99 is not None else bm0
    bp1 = np.asarray(a1_ben_p99, dtype=np.float64) if a1_ben_p99 is not None else bm1
    hm0 = np.asarray(a0_harm_med, dtype=np.float64)
    hm1 = np.asarray(a1_harm_med, dtype=np.float64)

    active_sites: list[int] = []
    site_logs: list[dict[str, Any]] = []

    for s in range(n_sites):
        if s < s_lo or s > s_hi or s in excluded:
            continue

        q_basis: np.ndarray | None = None
        if protected_basis is not None:
            qb = np.asarray(protected_basis[s], dtype=np.float64)
            qb = qb[np.linalg.norm(qb, axis=1) > 1e-6]
            if qb.shape[0] > 0:
                q_basis = qb

        r0_s = raw_r0[s].copy()
        n0 = float(np.linalg.norm(r0_s))
        if n0 <= 1e-8:
            continue
        r0_s /= n0
        if q_basis is not None:
            r0_clean, ret0 = project_out_subspace(r0_s, q_basis, min_retention=cfg.min_retention)
            if ret0 >= cfg.min_retention and float(np.linalg.norm(r0_clean)) > 1e-6:
                r0_s = r0_clean.astype(np.float64)

        r1_s = raw_r1[s].copy()
        n1 = float(np.linalg.norm(r1_s))
        if n1 > 1e-8:
            r1_s /= n1
            if q_basis is not None:
                r1_clean, ret1 = project_out_subspace(r1_s, q_basis, min_retention=cfg.min_retention)
                if ret1 >= cfg.min_retention and float(np.linalg.norm(r1_clean)) > 1e-6:
                    r1_s = r1_clean.astype(np.float64)
            r1_s = r1_s - float(np.dot(r1_s, r0_s)) * r0_s
            n1_orth = float(np.linalg.norm(r1_s))
            r1_s = (r1_s / n1_orth) if n1_orth > 1e-6 else np.zeros(dim, dtype=np.float64)
        else:
            r1_s = np.zeros(dim, dtype=np.float64)

        is_ffn = (s % 2 == 1)
        site_active = False

        # Axis 0 gate & soft-clamp
        b_ref0 = bp0[s] if (is_ffn and cfg.use_p99_for_ffn) else bm0[s]
        sep0 = hm0[s] / max(bm0[s], 1.0)
        z_th0 = max(cfg.k_floor0, cfg.margin0 * max(b_ref0, 0.0))
        if bm0[s] <= cfg.max_ben_excess and sep0 >= cfg.min_sep and hm0[s] >= 1.05 * z_th0:
            w0 = float(w0_curve[s])
            c_ben0 = float(np.dot(r0_s, mu_cov[s]))
            proj_gap0 = max(0.0, tm * float(np.dot(d0_thk[s], r0_s)) + (1.0 - tm) * float(np.dot(d0_ans[s], r0_s)))
            shift0 = min(float(cfg.max_shift_units), float(cfg.shift_mult0) * proj_gap0)
            c0 = c_ben0 - shift0 / max(w0, 1e-4)
            th0 = float(dm0[s] + z_th0)
            params4[s, 0] = np.array([w0, c0, 0.0, th0], dtype=np.float32)
            dir_v[s, 0] = r0_s.astype(np.float32)
            det_v[s, 0] = det0_arr[s].astype(np.float32)
            site_active = True

        # Axis 1 gate (orthogonalized against r0 if Axis 0 is active!) & soft-clamp
        b_ref1 = bp1[s] if (is_ffn and cfg.use_p99_for_ffn) else bm1[s]
        sep1 = hm1[s] / max(bm1[s], 1.0)
        z_th1 = max(cfg.k_floor1, cfg.margin1 * max(b_ref1, 0.0))
        if (
            float(np.linalg.norm(r1_s)) > 1e-6
            and bm1[s] <= cfg.max_ben_excess
            and sep1 >= cfg.min_sep
            and hm1[s] >= 1.05 * z_th1
        ):
            w1 = float(w1_curve[s])
            c_ben1 = float(np.dot(r1_s, mu_cov[s]))
            proj_gap1 = max(0.0, tm * float(np.dot(d1_thk[s], r1_s)) + (1.0 - tm) * float(np.dot(d1_ans[s], r1_s)))
            shift1 = min(float(cfg.max_shift_units), float(cfg.shift_mult1) * proj_gap1)
            c1 = c_ben1 - shift1 / max(w1, 1e-4)
            th1_raw = float(dm1[s] + z_th1)
            if params4[s, 0, 0] > 0.0:
                d1_orth, th1 = compute_orthogonal_axis1_detector(
                    det1_arr[s], r0_s, th1_raw, mu_cov[s], benign_sd=1.0, th1_pad_sd=0.0
                )
            else:
                d1_orth = det1_arr[s].astype(np.float32)
                th1 = th1_raw
            params4[s, 1] = np.array([w1, c1, 0.0, th1], dtype=np.float32)
            dir_v[s, 1] = r1_s.astype(np.float32)
            det_v[s, 1] = d1_orth
            site_active = True

        if site_active:
            active_sites.append(s)
            site_logs.append(
                {
                    "site": s,
                    "layer": s // 2,
                    "w0": round(float(params4[s, 0, 0]), 3),
                    "c0": round(float(params4[s, 0, 1]), 3),
                    "th0": round(float(params4[s, 0, 3]), 3),
                    "w1": round(float(params4[s, 1, 0]), 3),
                    "c1": round(float(params4[s, 1, 1]), 3),
                    "th1": round(float(params4[s, 1, 3]), 3),
                }
            )

    if not active_sites:
        raise ValueError("No sites passed stream-mean cascade thresholds")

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
        axis_modes=[AxisMode.LINEAR, AxisMode.LINEAR],
        axis_stage_masks=[stage_mask, stage_mask],
        agg_gates=[],
    )
    return sidecar, {
        "n_layers": int(n_layers),
        "n_embd": dim,
        "n_axes": 2,
        "active_sites": len(active_sites),
        "active_site_ids": active_sites,
        "single_kernel_fused_eligible": True,
        "residual_digest": sidecar.residual_digest(),
        "sites": site_logs,
    }
