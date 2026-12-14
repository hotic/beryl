"""Pareto-optimal site selection and threshold/gain calibration under strict FPR budgets."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from beryl.format import AggGateSpec
from beryl.ops import AggGateTracker


@dataclass
class ParetoCandidate:
    ema_alpha: float
    agg_thresh: float
    k_consec: int
    benign_seq_fpr: float
    benign_tok_fpr: float
    target_recall: float
    median_trigger_delay: float


def search_ema_gate_pareto(
    benign_z_seqs: Sequence[np.ndarray],
    target_z_seqs: Sequence[np.ndarray],
    *,
    alphas: Sequence[float] = (0.10, 0.20, 0.35),
    thresh_grid: Sequence[float] = (1.4, 1.8, 2.2, 2.6, 3.0),
    k_consec_grid: Sequence[int] = (2, 4, 8, 16),
    decay_rate: int = 2,
    max_benign_seq_fpr: float = 0.0,
) -> list[ParetoCandidate]:
    """Grid-search cross-layer EMA gate parameters and return Pareto non-dominated solutions.

    Filters strictly to candidates satisfying ``benign_seq_fpr <= max_benign_seq_fpr``,
    then maximizes target episode recall while minimizing trigger latency.
    """
    feasible: list[ParetoCandidate] = []
    n_benign = max(1, len(benign_z_seqs))
    total_benign_toks = max(1, sum(int(s.size) for s in benign_z_seqs))
    n_target = max(1, len(target_z_seqs))

    for alpha in alphas:
        for th in thresh_grid:
            for k in k_consec_grid:
                spec = AggGateSpec(
                    axis_id=0,
                    tap_sites=np.array([0], dtype=np.uint32),
                    tap_mu=np.array([0.0], dtype=np.float32),
                    tap_inv_sd=np.array([1.0], dtype=np.float32),
                    ema_alpha=float(alpha),
                    agg_thresh=float(th),
                    k_consec=int(k),
                    decay_rate=decay_rate,
                )

                b_seq_hits = 0
                b_tok_hits = 0
                for seq in benign_z_seqs:
                    tr = AggGateTracker(spec)
                    seq_hit = False
                    for z in seq:
                        if tr.step(float(z)):
                            b_tok_hits += 1
                            seq_hit = True
                    if seq_hit:
                        b_seq_hits += 1

                b_seq_fpr = b_seq_hits / n_benign
                if b_seq_fpr > max_benign_seq_fpr:
                    continue

                t_hits = 0
                delays: list[int] = []
                for seq in target_z_seqs:
                    tr = AggGateTracker(spec)
                    first_hit: int | None = None
                    for idx, z in enumerate(seq):
                        if tr.step(float(z)):
                            first_hit = idx
                            break
                    if first_hit is not None:
                        t_hits += 1
                        delays.append(first_hit)

                feasible.append(
                    ParetoCandidate(
                        ema_alpha=float(alpha),
                        agg_thresh=float(th),
                        k_consec=int(k),
                        benign_seq_fpr=b_seq_fpr,
                        benign_tok_fpr=b_tok_hits / total_benign_toks,
                        target_recall=t_hits / n_target,
                        median_trigger_delay=float(np.median(delays)) if delays else float("inf"),
                    )
                )

    # Extract non-dominated Pareto front: maximize recall, minimize benign FPR & delay.
    feasible.sort(key=lambda c: (-c.target_recall, c.benign_seq_fpr, c.median_trigger_delay))
    front: list[ParetoCandidate] = []
    for cand in feasible:
        dominated = False
        for other in front:
            if (
                other.target_recall >= cand.target_recall
                and other.benign_seq_fpr <= cand.benign_seq_fpr
                and other.median_trigger_delay <= cand.median_trigger_delay
                and (
                    other.target_recall > cand.target_recall
                    or other.benign_seq_fpr < cand.benign_seq_fpr
                    or other.median_trigger_delay < cand.median_trigger_delay
                )
            ):
                dominated = True
                break
        if not dominated:
            front.append(cand)
    return front
