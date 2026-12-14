"""Grouped K-fold out-of-fold CT scan across all 2*L residual-stream sublayer sites."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from beryl.calibration import StreamingMoments, fit_fisher_lda


def compute_auroc(pos_scores: np.ndarray, neg_scores: np.ndarray) -> float:
    """Exact rank-based AUROC handling ties cleanly without external dependencies."""
    pos = np.asarray(pos_scores, dtype=np.float64).reshape(-1)
    neg = np.asarray(neg_scores, dtype=np.float64).reshape(-1)
    if pos.size == 0 or neg.size == 0:
        return 0.5
    scores = np.concatenate([pos, neg])
    labels = np.concatenate([np.ones(pos.size, dtype=np.int8), np.zeros(neg.size, dtype=np.int8)])
    order = np.argsort(scores, kind="mergesort")
    sorted_s = scores[order]
    sorted_l = labels[order]

    # Assign average ranks for tied scores.
    n = scores.size
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_s[j] == sorted_s[i]:
            j += 1
        avg_rank = 0.5 * (i + j - 1) + 1.0
        ranks[i:j] = avg_rank
        i = j

    pos_rank_sum = float(np.sum(ranks[sorted_l == 1]))
    u = pos_rank_sum - 0.5 * pos.size * (pos.size + 1)
    return float(u / (pos.size * neg.size))


@dataclass
class SiteCTResult:
    site: int
    oof_auroc: float
    cohen_d: float
    tpr_at_1pct_fpr: float
    neg_mean: float
    neg_std: float
    det_vec: np.ndarray  # [N] float32
    dir_vec: np.ndarray  # [N] float32


def run_grouped_ct_scan(
    site_activations: dict[int, np.ndarray],
    labels: np.ndarray,
    group_ids: np.ndarray,
    *,
    n_folds: int = 5,
    shrinkage: float = 0.80,
) -> list[SiteCTResult]:
    """Evaluate linear separability per site with strict group-level K-fold CV.

    Grouping by prompt/task ID prevents leakage from correlated tokens within the
    same sequence inflating AUROC estimates.
    """
    y = np.asarray(labels, dtype=np.int8).reshape(-1)
    groups = np.asarray(group_ids).reshape(-1)
    if y.shape[0] != groups.shape[0]:
        raise ValueError("labels and group_ids must have equal length")

    unique_groups = np.unique(groups)
    k_folds = min(max(2, n_folds), unique_groups.size)
    group_to_fold = {g: idx % k_folds for idx, g in enumerate(unique_groups)}
    fold_of_sample = np.array([group_to_fold[g] for g in groups], dtype=np.int32)

    results: list[SiteCTResult] = []
    for site in sorted(site_activations):
        acts = np.asarray(site_activations[site], dtype=np.float32)
        if acts.ndim != 2 or acts.shape[0] != y.shape[0]:
            raise ValueError(f"site {site} activation shape {acts.shape} incompatible with N={y.shape[0]}")
        dim = int(acts.shape[1])

        oof_scores = np.zeros(y.shape[0], dtype=np.float64)
        for fold in range(k_folds):
            val_mask = fold_of_sample == fold
            tr_mask = ~val_mask
            pos_tr = acts[tr_mask & (y == 1)]
            neg_tr = acts[tr_mask & (y == 0)]
            if pos_tr.shape[0] < 2 or neg_tr.shape[0] < 2:
                continue
            pm, nm = StreamingMoments(dim), StreamingMoments(dim)
            pm.update(pos_tr)
            nm.update(neg_tr)
            det_f, _, _ = fit_fisher_lda(pm, nm, shrinkage=shrinkage)
            oof_scores[val_mask] = acts[val_mask].astype(np.float64) @ det_f.astype(np.float64)

        pos_oof = oof_scores[y == 1]
        neg_oof = oof_scores[y == 0]
        auroc = compute_auroc(pos_oof, neg_oof)
        th_1pct = float(np.quantile(neg_oof, 0.99)) if neg_oof.size else 0.0
        tpr_1pct = float(np.mean(pos_oof > th_1pct)) if pos_oof.size else 0.0

        # Refit final production direction on all samples.
        pm_all, nm_all = StreamingMoments(dim), StreamingMoments(dim)
        pm_all.update(acts[y == 1])
        nm_all.update(acts[y == 0])
        det_all, dir_all, cohen_d = fit_fisher_lda(pm_all, nm_all, shrinkage=shrinkage)

        neg_proj = acts[y == 0].astype(np.float64) @ det_all.astype(np.float64)
        results.append(
            SiteCTResult(
                site=site,
                oof_auroc=auroc,
                cohen_d=cohen_d,
                tpr_at_1pct_fpr=tpr_1pct,
                neg_mean=float(np.mean(neg_proj)),
                neg_std=float(np.std(neg_proj)),
                det_vec=det_all,
                dir_vec=dir_all,
            )
        )

    results.sort(key=lambda r: (r.oof_auroc, r.cohen_d), reverse=True)
    return results
