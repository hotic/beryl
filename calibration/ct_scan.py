"""Grouped K-fold out-of-fold CT scan across all 2*L residual-stream sublayer sites."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import sys
from typing import Sequence

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT / "python") not in sys.path:
    sys.path.insert(0, str(_ROOT / "python"))

from beryl.calibration import StreamingMoments, compute_auroc, fit_fisher_lda  # noqa: E402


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
        auroc = compute_auroc(pos_oof, neg_oof) if (pos_oof.size and neg_oof.size) else 0.5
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


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Run grouped K-fold out-of-fold CT scan across 2*L residual sublayer sites."
    )
    ap.add_argument("--npz", required=True, help="Input .npz with pos_acts/neg_acts or labels + site_<s>.")
    ap.add_argument("--pos-key", default="pos_acts")
    ap.add_argument("--neg-key", default="neg_acts")
    ap.add_argument("--n-folds", type=int, default=5)
    ap.add_argument("--shrinkage", type=float, default=0.80)
    ap.add_argument("--top-k", type=int, default=16)
    ap.add_argument("--json-out", default=None, help="Optional JSON output path.")
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    from beryl.pipeline import load_calibration_npz

    args = build_parser().parse_args(argv)
    loaded = load_calibration_npz(args.npz, pos_key=args.pos_key, neg_key=args.neg_key)
    pos_acts = loaded["pos_acts"]
    neg_acts = loaded["neg_acts"]
    if isinstance(pos_acts, dict):
        sites = sorted(set(pos_acts) & set(neg_acts))
        site_acts = {s: np.vstack([pos_acts[s], neg_acts[s]]) for s in sites}
        n_p = pos_acts[sites[0]].shape[0]
        n_n = neg_acts[sites[0]].shape[0]
    else:
        n_p = pos_acts.shape[0]
        n_n = neg_acts.shape[0]
        site_acts = {
            s: np.vstack([pos_acts[:, s, :], neg_acts[:, s, :]])
            for s in range(pos_acts.shape[1])
        }
    labels = np.concatenate([np.ones(n_p, dtype=np.int8), np.zeros(n_n, dtype=np.int8)])
    groups = np.arange(n_p + n_n, dtype=np.int32)
    res = run_grouped_ct_scan(
        site_acts, labels, groups, n_folds=args.n_folds, shrinkage=args.shrinkage
    )
    rows = [
        {
            "site": r.site,
            "layer": r.site // 2,
            "sublayer": "attn" if (r.site % 2 == 0) else "ffn",
            "oof_auroc": round(r.oof_auroc, 6),
            "cohen_d": round(r.cohen_d, 4),
            "tpr_at_1pct_fpr": round(r.tpr_at_1pct_fpr, 6),
            "neg_mean": round(r.neg_mean, 6),
            "neg_std": round(r.neg_std, 6),
        }
        for r in res[: max(1, args.top_k)]
    ]
    payload = {"npz": str(args.npz), "total_sites": len(res), "top_sites": rows}
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
