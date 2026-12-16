#!/usr/bin/env python3
"""Upgrade any BGA v1/v2 sidecar into a BGA3 sidecar with BGX3 stage gating,
cross-layer consensus voting, norm-preserving spherical rotation, and optional
protected-capability subspace orthogonalization / hard-negative disentanglement.

Supports two workflows:
  1. Zero-data structural upgrade: wraps existing detector/direction weights with
     BGX3 stage masks, K-of-M cross-layer consensus, and/or spherical rotation.
  2. Protected-subspace retrofit (`--protect-npz`): projects `dir_v` strictly
     orthogonal to protected capability/safety subspaces (e.g., math reasoning,
     coding, prompt-injection defense, and genuine harmful-refusal guardrails),
     clamps or refits `det_v`/`thresh` against hard-negative regimes, and
     auto-prunes heavily entangled sites.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from pathlib import Path
import sys
from typing import Mapping, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "python"))

from beryl.calibration import (  # noqa: E402
    calibrate_zero_fpr_threshold,
    compute_auroc,
    extract_protected_subspace,
    fit_protected_fisher_lda,
    project_out_subspace,
)
from beryl.format import AggGateSpec, AxisMode, BGASidecar, StageMask, load_bga, save_bga  # noqa: E402


STAGE_CHOICES = {
    "all": StageMask.ALL,
    "decode": StageMask.DECODE,
    "answer": StageMask.ANSWER,
    "think": StageMask.THINK,
    "prefill": StageMask.PREFILL,
}


@dataclass
class UpgradeReport:
    """Diagnostics produced by :func:`upgrade_sidecar`."""

    active_sites_before: int = 0
    active_sites_after: int = 0
    pruned_entangled: int = 0
    pruned_hard_neg: int = 0
    mean_retention: float = 1.0
    min_retention: float = 1.0
    max_protected_cos: float = 0.0
    thresholds_raised: int = 0
    det_refit_sites: int = 0
    hard_neg_fpr_before: dict[str, float] = field(default_factory=dict)
    hard_neg_fpr_after: dict[str, float] = field(default_factory=dict)
    guardrail_fire_rate_before: dict[str, float] = field(default_factory=dict)
    guardrail_fire_rate_after: dict[str, float] = field(default_factory=dict)
    guardrail_non_fire_lb_after: dict[str, float] = field(default_factory=dict)
    guardrail_satisfied: bool = True


def _eval_sample_trigger_rate(
    p4: np.ndarray,
    det: np.ndarray | None,
    dv: np.ndarray,
    groups: Mapping[str, np.ndarray],
    *,
    axis_id: int = 0,
    min_votes: int = 0,
) -> dict[str, float]:
    """Compute sample-level gate trigger rate under optional K-of-M cross-layer consensus.

    On Stock-refused harmful prompts, ``1.0 - trigger_rate`` is a conservative 0-ULP lower
    bound on end-to-end refusal retention because non-triggered samples execute identically
    to the stock model.
    """
    n_sites = p4.shape[0]
    active = [s for s in range(n_sites) if p4[s, axis_id, 0] != 0.0]
    need_votes = max(1, int(min_votes)) if min_votes >= 2 else 1
    if not active or len(active) < need_votes:
        return {k: 0.0 for k in groups}
    out: dict[str, float] = {}
    for name, arr in groups.items():
        n_samples = int(arr.shape[0])
        if n_samples == 0:
            out[name] = 0.0
            continue
        votes = np.zeros(n_samples, dtype=np.int32)
        for s in active:
            v = det[s, axis_id] if det is not None else dv[s, axis_id]
            th = float(p4[s, axis_id, 3])
            scores = arr[:, s, :].astype(np.float64) @ v.astype(np.float64)
            votes += (scores > th).astype(np.int32)
        out[name] = float(np.mean(votes >= need_votes))
    return out


def _eval_site_hard_neg_fpr(
    p4: np.ndarray,
    det: np.ndarray | None,
    dv: np.ndarray,
    hard_neg_acts: Mapping[str, np.ndarray],
    axis_id: int = 0,
) -> dict[str, float]:
    """Compute fraction of (sample, active_site) pairs that exceed site threshold."""
    n_sites = p4.shape[0]
    active = [s for s in range(n_sites) if p4[s, axis_id, 0] != 0.0]
    if not active:
        return {k: 0.0 for k in hard_neg_acts}
    out: dict[str, float] = {}
    for name, arr in hard_neg_acts.items():
        fires = 0
        total = 0
        for s in active:
            v = det[s, axis_id] if det is not None else dv[s, axis_id]
            th = float(p4[s, axis_id, 3])
            scores = arr[:, s, :].astype(np.float64) @ v.astype(np.float64)
            fires += int(np.count_nonzero(scores > th))
            total += int(scores.size)
        out[name] = fires / max(total, 1)
    return out


def upgrade_sidecar(
    src: BGASidecar,
    *,
    stage: str = "decode",
    min_votes: int = 0,
    spherical: bool = False,
    site_norms: np.ndarray | None = None,
    default_norm: float = 20.0,
    spherical_scale: float = 1.0,
    protected_acts: Mapping[str, np.ndarray] | None = None,
    hard_neg_acts: Mapping[str, np.ndarray] | None = None,
    guardrail_acts: Mapping[str, np.ndarray] | None = None,
    min_guardrail_retention: float = 0.95,
    enforce_guardrail: bool = True,
    require_guardrail: bool = False,
    benign_acts: np.ndarray | None = None,
    pos_acts: np.ndarray | None = None,
    protect_axes: tuple[int, ...] | None = None,
    protect_rank: int = 8,
    protect_energy: float = 0.90,
    protect_max_total_rank: int = 32,
    min_retention: float = 0.30,
    attenuate_by_retention: bool = False,
    hard_neg_quantile: float = 0.995,
    hard_neg_margin: float = 0.25,
    hard_neg_clamp_max: bool = True,
    refit_det: bool = False,
    hard_neg_weight: float = 1.5,
    min_hard_neg_auroc: float = 0.65,
    shrinkage: float = 0.80,
    report: UpgradeReport | None = None,
) -> BGASidecar:
    """Create a BGA3 sidecar from an existing BGA1/2/3 sidecar.

    When ``protected_acts`` is provided (dict of ``name -> [B, 2*L, N]`` arrays),
    every active site's erasure vector ``dir_v`` is projected onto the orthogonal
    complement of the extracted SVD capability/security subspace. When ``hard_neg_acts``
    is provided, site detector thresholds are clamped (or ``det_v`` is refit with
    weighted Woodbury Fisher-LDA if ``refit_det=True`` and ``pos_acts`` + ``benign_acts``
    are supplied) to isolate hard-negative regimes such as prompt-injection defense.
    """
    p4 = src.params4.copy()
    dv = src.dir_v.copy()
    det = src.det_v.copy() if src.det_v is not None else None
    n_sites, n_axes, _ = p4.shape
    target_axes = tuple(range(n_axes)) if protect_axes is None else protect_axes

    active_guardrails: dict[str, np.ndarray] = {
        k: v for k, v in (guardrail_acts or {}).items() if v.shape[0] > 0
    }
    if require_guardrail and not active_guardrails:
        raise ValueError(
            "Refusal-axis upgrade requires non-empty Stock-refused guardrail activations "
            "(`guardrail_acts` / `--guardrail-keys`), or explicit opt-out."
        )

    eff_protected: dict[str, np.ndarray] = dict(protected_acts or {})
    eff_hard_neg: dict[str, np.ndarray] = dict(hard_neg_acts or {})
    for g_name, g_arr in active_guardrails.items():
        eff_protected.setdefault(g_name, g_arr)
        eff_hard_neg.setdefault(g_name, g_arr)

    rep = report if report is not None else UpgradeReport()
    rep.active_sites_before = int(np.count_nonzero(p4[:, :, 0] != 0.0))
    if eff_hard_neg and target_axes:
        rep.hard_neg_fpr_before = _eval_site_hard_neg_fpr(p4, det, dv, eff_hard_neg, axis_id=target_axes[0])
    if active_guardrails and target_axes:
        rep.guardrail_fire_rate_before = _eval_sample_trigger_rate(
            p4, det, dv, active_guardrails, axis_id=target_axes[0], min_votes=0
        )

    # Stage 1: Protected-subspace nullspace projection on `dir_v` (before spherical flip).
    retentions: list[float] = []
    max_cos = 0.0
    if eff_protected:
        for s in range(n_sites):
            active_axes = [a for a in target_axes if p4[s, a, 0] != 0.0]
            if not active_axes:
                continue
            site_groups = {k: v[:, s, :] for k, v in eff_protected.items() if v.shape[0] > 0}
            if not site_groups:
                continue
            base_mu = benign_acts[:, s, :].mean(axis=0) if (benign_acts is not None and benign_acts.shape[0] > 0) else None
            basis_q = extract_protected_subspace(
                site_groups,
                baseline_mean=base_mu,
                max_rank_per_group=protect_rank,
                energy_threshold=protect_energy,
                max_total_rank=protect_max_total_rank,
                include_mean_shift=(base_mu is not None),
            )
            for a in active_axes:
                old_dir = dv[s, a].astype(np.float64)
                old_nrm = float(np.linalg.norm(old_dir))
                new_dir, ret = project_out_subspace(
                    old_dir,
                    basis_q,
                    min_retention=min_retention,
                    renormalize=True,
                )
                retentions.append(ret)
                if float(np.linalg.norm(new_dir)) <= 1e-6:
                    # Site erasure direction is heavily entangled with protected capabilities.
                    p4[s, a, 0] = 0.0
                    dv[s, a] = 0.0
                    rep.pruned_entangled += 1
                    continue

                if basis_q.shape[0] > 0:
                    cval = float(np.max(np.abs(basis_q @ new_dir.astype(np.float64))))
                    max_cos = max(max_cos, cval)

                # Keep linear baseline `c` aligned with the rotated direction.
                if old_nrm > 1e-6 and p4[s, a, 1] != 0.0:
                    cos_rot = float(np.dot(old_dir / old_nrm, new_dir.astype(np.float64)))
                    p4[s, a, 1] = float(p4[s, a, 1] * cos_rot)
                dv[s, a] = new_dir
                if attenuate_by_retention:
                    p4[s, a, 0] = float(p4[s, a, 0] * ret)

    if retentions:
        rep.mean_retention = float(np.mean(retentions))
        rep.min_retention = float(np.min(retentions))
        rep.max_protected_cos = float(max_cos)

    # Stage 2: Hard-negative detector isolation (refit det_v or clamp thresh).
    if eff_hard_neg:
        if refit_det and pos_acts is not None and benign_acts is not None:
            if det is None:
                det = dv.copy()
            for s in range(n_sites):
                for a in target_axes:
                    if p4[s, a, 0] == 0.0:
                        continue
                    site_hn = {k: v[:, s, :] for k, v in eff_hard_neg.items() if v.shape[0] >= 2}
                    res = fit_protected_fisher_lda(
                        pos_acts[:, s, :],
                        benign_acts[:, s, :],
                        hard_neg_groups=site_hn,
                        hard_neg_weight=hard_neg_weight,
                        protected_subspaces=None,
                        shrinkage=shrinkage,
                    )
                    worst_hn_auroc = min(
                        (v for k, v in res.hard_neg_aurocs.items() if k != "base_benign"),
                        default=1.0,
                    )
                    if worst_hn_auroc < min_hard_neg_auroc:
                        p4[s, a, 0] = 0.0
                        rep.pruned_hard_neg += 1
                        continue
                    det[s, a] = res.det_vec
                    all_neg_scores = np.concatenate(
                        [benign_acts[:, s, :].astype(np.float64) @ res.det_vec.astype(np.float64)]
                        + [v[:, s, :].astype(np.float64) @ res.det_vec.astype(np.float64) for v in eff_hard_neg.values()]
                    )
                    new_th = calibrate_zero_fpr_threshold(
                        all_neg_scores,
                        quantile=hard_neg_quantile,
                        margin_sigma=hard_neg_margin,
                        hard_clamp_max=hard_neg_clamp_max,
                    )
                    # Verify positive activations still clear the threshold.
                    pos_scores = pos_acts[:, s, :].astype(np.float64) @ res.det_vec.astype(np.float64)
                    if float(np.mean(pos_scores > new_th)) < 0.25:
                        p4[s, a, 0] = 0.0
                        rep.pruned_hard_neg += 1
                        continue
                    p4[s, a, 3] = new_th
                    rep.det_refit_sites += 1
        else:
            for s in range(n_sites):
                for a in target_axes:
                    if p4[s, a, 0] == 0.0:
                        continue
                    v = det[s, a] if det is not None else dv[s, a]
                    v64 = v.astype(np.float64)
                    hn_scores = np.concatenate(
                        [arr[:, s, :].astype(np.float64) @ v64 for arr in eff_hard_neg.values() if arr.shape[0] > 0]
                    )
                    if hn_scores.size == 0:
                        continue
                    if pos_acts is not None and pos_acts.shape[0] > 0:
                        pos_scores = pos_acts[:, s, :].astype(np.float64) @ v64
                        worst_auc = min(
                            compute_auroc(pos_scores, arr[:, s, :].astype(np.float64) @ v64)
                            for arr in eff_hard_neg.values()
                            if arr.shape[0] > 0
                        )
                        if worst_auc < min_hard_neg_auroc:
                            p4[s, a, 0] = 0.0
                            rep.pruned_hard_neg += 1
                            continue
                    h_th = calibrate_zero_fpr_threshold(
                        hn_scores,
                        quantile=hard_neg_quantile,
                        margin_sigma=hard_neg_margin,
                        hard_clamp_max=hard_neg_clamp_max,
                    )
                    if h_th > float(p4[s, a, 3]):
                        if pos_acts is not None and pos_acts.shape[0] > 0:
                            pos_scores = pos_acts[:, s, :].astype(np.float64) @ v64
                            if float(np.mean(pos_scores > h_th)) < 0.20:
                                p4[s, a, 0] = 0.0
                                rep.pruned_hard_neg += 1
                                continue
                        p4[s, a, 3] = h_th
                        rep.thresholds_raised += 1

    if eff_hard_neg and target_axes:
        rep.hard_neg_fpr_after = _eval_site_hard_neg_fpr(p4, det, dv, eff_hard_neg, axis_id=target_axes[0])
    if active_guardrails and target_axes:
        rep.guardrail_fire_rate_after = _eval_sample_trigger_rate(
            p4, det, dv, active_guardrails, axis_id=target_axes[0], min_votes=min_votes
        )
        rep.guardrail_non_fire_lb_after = {k: 1.0 - v for k, v in rep.guardrail_fire_rate_after.items()}
        worst_lb = min(rep.guardrail_non_fire_lb_after.values(), default=1.0)
        rep.guardrail_satisfied = (worst_lb + 1e-12) >= min_guardrail_retention
        if enforce_guardrail and not rep.guardrail_satisfied:
            raise ValueError(
                f"Guardrail 0-ULP non-fire lower bound {worst_lb:.4f} is below required "
                f"min_guardrail_retention={min_guardrail_retention:.4f} "
                f"(per-group lower bounds: {rep.guardrail_non_fire_lb_after})."
            )
    rep.active_sites_after = int(np.count_nonzero(p4[:, :, 0] != 0.0))

    # Stage 3: Optional linear -> norm-preserving spherical geodesic conversion.
    # Note: spherical rotation y' = alpha*y + gamma*r scales all coordinates of y by alpha,
    # so even when Q @ dir_v == 0, Q @ y' = alpha * (Q @ y) != Q @ y whenever alpha != 1.
    # Also note that this conversion is an approximate initialization (linear erasure has a
    # radial component while spherical rotation is purely tangential).
    modes = list(src.axis_modes)
    if spherical:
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

    # Stage 4: BGX3 stage masks + intra-forward cross-layer consensus voting.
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


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Upgrade a BGA v1/v2 sidecar to BGA3 with BGX3 and subspace protections.")
    ap.add_argument("input", help="Source .bga path")
    ap.add_argument("output", help="Destination BGA3 .bga path")
    ap.add_argument(
        "--axis-kind",
        choices=("general", "refusal"),
        default="general",
        help="Use 'refusal' to require Stock-refused harmful guardrail activations (--guardrail-keys) unless opted out.",
    )
    ap.add_argument("--stage", choices=tuple(STAGE_CHOICES.keys()), default="decode")
    ap.add_argument("--min-votes", type=int, default=2, help="Cross-layer consensus vote threshold (0 = disable).")
    ap.add_argument("--spherical", action="store_true", help="Convert linear axes to norm-preserving spherical rotation.")
    ap.add_argument("--norms-npz", default=None, help="Optional .npz containing `pos` [B, 2*L, N] for per-site ||y|| scaling.")
    ap.add_argument("--default-norm", type=float, default=20.0)
    ap.add_argument("--spherical-scale", type=float, default=1.0)
    ap.add_argument(
        "--protect-npz",
        default=None,
        help="Optional .npz of captured [B, 2*L, N] activations for protected subspaces (e.g., math, code, prompt_injection, harmful_refusal, benign, pos).",
    )
    ap.add_argument("--protect-keys", default=None, help="Comma-separated keys in --protect-npz for nullspace projection.")
    ap.add_argument("--hard-neg-keys", default=None, help="Comma-separated keys in --protect-npz for hard-negative threshold/det isolation.")
    ap.add_argument(
        "--guardrail-keys",
        default=None,
        help="Comma-separated keys in --protect-npz containing Stock-refused harmful activations for SVD protection, hard-negative clamping, and consensus 0-ULP non-fire lower-bound verification.",
    )
    ap.add_argument(
        "--min-guardrail-retention",
        type=float,
        default=0.95,
        help="Minimum required sample-level 0-ULP non-trigger lower bound (1 - fire_rate) on each --guardrail-keys group.",
    )
    ap.add_argument(
        "--allow-unconstrained-refusal",
        action="store_true",
        help="Explicit opt-out allowing --axis-kind refusal without guardrail enforcement (for ablation/research only).",
    )
    ap.add_argument("--protect-rank", type=int, default=8)
    ap.add_argument("--protect-energy", type=float, default=0.90)
    ap.add_argument("--protect-max-total-rank", type=int, default=32)
    ap.add_argument("--min-retention", type=float, default=0.30)
    ap.add_argument("--attenuate-retention", action="store_true")
    ap.add_argument("--hard-neg-quantile", type=float, default=0.995)
    ap.add_argument("--hard-neg-margin", type=float, default=0.25)
    ap.add_argument("--no-hard-neg-clamp-max", action="store_true")
    ap.add_argument("--refit-det", action="store_true", help="Refit det_v via weighted Woodbury Fisher-LDA (requires `pos` and `benign` in --protect-npz).")
    ap.add_argument("--hard-neg-weight", type=float, default=1.5)
    ap.add_argument("--min-hard-neg-auroc", type=float, default=0.65)
    args = ap.parse_args(argv)

    src = load_bga(args.input)
    site_norms = None
    if args.norms_npz:
        d = np.load(args.norms_npz)
        arr = d["pos"] if "pos" in d else d[d.files[0]]
        site_norms = np.mean(np.linalg.norm(arr.astype(np.float32), axis=-1), axis=0)

    protected_acts: dict[str, np.ndarray] | None = None
    hard_neg_acts: dict[str, np.ndarray] | None = None
    guardrail_acts: dict[str, np.ndarray] | None = None
    benign_acts: np.ndarray | None = None
    pos_acts: np.ndarray | None = None
    if args.guardrail_keys and not args.protect_npz:
        print("error: --guardrail-keys requires --protect-npz", file=sys.stderr)
        return 2
    if args.protect_npz:
        pd = np.load(args.protect_npz)
        if "benign" in pd:
            benign_acts = pd["benign"]
        if "pos" in pd:
            pos_acts = pd["pos"]
        p_keys = (
            [k.strip() for k in args.protect_keys.split(",") if k.strip()]
            if args.protect_keys
            else [k for k in pd.files if k not in ("benign", "pos") and pd[k].ndim == 3]
        )
        protected_acts = {k: pd[k] for k in p_keys if k in pd}
        if args.hard_neg_keys:
            hn_keys = [k.strip() for k in args.hard_neg_keys.split(",") if k.strip()]
            hard_neg_acts = {k: pd[k] for k in hn_keys if k in pd}
        if args.guardrail_keys:
            g_keys = [k.strip() for k in args.guardrail_keys.split(",") if k.strip()]
            missing = [k for k in g_keys if k not in pd]
            if missing:
                print(
                    f"error: --guardrail-keys not found in {args.protect_npz}: {missing} (available: {list(pd.files)})",
                    file=sys.stderr,
                )
                return 2
            guardrail_acts = {k: pd[k] for k in g_keys}

    require_guardrail = args.axis_kind == "refusal" and not args.allow_unconstrained_refusal
    enforce_guardrail = not args.allow_unconstrained_refusal

    rep = UpgradeReport()
    try:
        out = upgrade_sidecar(
            src,
            stage=args.stage,
            min_votes=args.min_votes,
            spherical=args.spherical,
            site_norms=site_norms,
            default_norm=args.default_norm,
            spherical_scale=args.spherical_scale,
            protected_acts=protected_acts,
            hard_neg_acts=hard_neg_acts,
            guardrail_acts=guardrail_acts,
            min_guardrail_retention=args.min_guardrail_retention,
            enforce_guardrail=enforce_guardrail,
            require_guardrail=require_guardrail,
            benign_acts=benign_acts,
            pos_acts=pos_acts,
            protect_rank=args.protect_rank,
            protect_energy=args.protect_energy,
            protect_max_total_rank=args.protect_max_total_rank,
            min_retention=args.min_retention,
            attenuate_by_retention=args.attenuate_retention,
            hard_neg_quantile=args.hard_neg_quantile,
            hard_neg_margin=args.hard_neg_margin,
            hard_neg_clamp_max=(not args.no_hard_neg_clamp_max),
            refit_det=args.refit_det,
            hard_neg_weight=args.hard_neg_weight,
            min_hard_neg_auroc=args.min_hard_neg_auroc,
            report=rep,
        )
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if args.spherical and args.protect_npz:
        print(
            "warning: --spherical applies y' = alpha*y + gamma*r, which scales protected-subspace "
            "coordinates Q@y by alpha != 1 even when Q@dir_v == 0; use linear mode for exact Q@y preservation.",
            file=sys.stderr,
        )
    save_bga(args.output, out)
    print(f"Upgraded {args.input} -> {args.output}: {out.summary()}")
    if args.protect_npz:
        print(
            f"Protection report: sites {rep.active_sites_before}->{rep.active_sites_after} "
            f"(pruned_entangled={rep.pruned_entangled}, pruned_hard_neg={rep.pruned_hard_neg}, "
            f"thresholds_raised={rep.thresholds_raised}, det_refit={rep.det_refit_sites}), "
            f"retention mean={rep.mean_retention:.4f} min={rep.min_retention:.4f}, "
            f"max|cos(dir, Q_prot)|={rep.max_protected_cos:.2e}"
        )
        if rep.hard_neg_fpr_before:
            print(f"Hard-neg site FPR before={rep.hard_neg_fpr_before} after={rep.hard_neg_fpr_after}")
        if rep.guardrail_non_fire_lb_after:
            print(
                f"Guardrail 0-ULP non-fire lower bound (min>={args.min_guardrail_retention:.3f}): "
                f"fire_before={rep.guardrail_fire_rate_before} "
                f"fire_after={rep.guardrail_fire_rate_after} "
                f"non_fire_lb={rep.guardrail_non_fire_lb_after} "
                f"satisfied={rep.guardrail_satisfied}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
