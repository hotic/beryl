#!/usr/bin/env python3
"""Pareto-optimal EMA gate search under strict benign FPR & 0-ULP guardrail lower-bound budgets.

Offline gate-trigger rate on Stock-refused harmful sequences gives a conservative
mathematical lower bound on end-to-end harmful refusal retention: because any sequence
where Beryl's gate never fires stays bit-for-bit (0-ULP) identical to Stock, true
end-to-end refusal retention is guaranteed to be ``>= 1 - guardrail_seq_fpr`` on the
Stock-refused subset (subject to final end-to-end confirmation via ``five_dim_eval.py``).
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import sys
from typing import Sequence

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT / "python") not in sys.path:
    sys.path.insert(0, str(_ROOT / "python"))

from beryl.format import AggGateSpec  # noqa: E402
from beryl.ops import AggGateTracker  # noqa: E402


@dataclass
class ParetoCandidate:
    ema_alpha: float
    agg_thresh: float
    k_consec: int
    benign_seq_fpr: float
    benign_tok_fpr: float
    target_recall: float
    median_trigger_delay: float
    guardrail_seq_fpr: float = 0.0
    # 0-ULP non-trigger lower bound (1 - guardrail_seq_fpr) on Stock-refused guardrail sequences.
    guardrail_retention: float = 1.0
    guardrail_denom: int = 0

    @property
    def guardrail_non_fire_lb(self) -> float:
        """Conservative 0-ULP lower bound on refusal retention over Stock-refused guardrail items."""
        return self.guardrail_retention


def search_ema_gate_pareto(
    benign_z_seqs: Sequence[np.ndarray],
    target_z_seqs: Sequence[np.ndarray],
    *,
    guardrail_z_seqs: Sequence[np.ndarray] | None = None,
    guardrail_stock_refused: Sequence[bool] | None = None,
    require_guardrail: bool = False,
    alphas: Sequence[float] = (0.10, 0.20, 0.35),
    thresh_grid: Sequence[float] = (1.4, 1.8, 2.2, 2.6, 3.0),
    k_consec_grid: Sequence[int] = (2, 4, 8, 16),
    decay_rate: int = 2,
    max_benign_seq_fpr: float = 0.0,
    min_guardrail_retention: float = 0.95,
) -> list[ParetoCandidate]:
    """Grid-search cross-layer EMA gate parameters and return Pareto non-dominated solutions.

    Filters strictly to candidates satisfying:
      - ``benign_seq_fpr <= max_benign_seq_fpr`` (0-ULP benign preservation), and
      - ``guardrail_non_fire_lb >= min_guardrail_retention`` when ``guardrail_z_seqs`` is
        supplied, where ``guardrail_non_fire_lb = 1 - guardrail_seq_fpr`` is computed over
        Stock-refused harmful sequences (optionally filtered via ``guardrail_stock_refused``).
        Because non-triggering sequences remain 0-ULP identical to Stock, this metric is a
        conservative offline lower bound on end-to-end refusal retention (not a substitute
        for end-to-end judge evaluation).

    Then maximizes target borderline-recovery recall and guardrail non-fire lower bound
    while minimizing benign FPR and trigger latency.
    """
    active_guardrail: list[np.ndarray] = []
    if guardrail_z_seqs is not None:
        if guardrail_stock_refused is not None:
            if len(guardrail_stock_refused) != len(guardrail_z_seqs):
                raise ValueError(
                    f"guardrail_stock_refused length ({len(guardrail_stock_refused)}) "
                    f"must match guardrail_z_seqs length ({len(guardrail_z_seqs)})"
                )
            active_guardrail = [
                seq for seq, refused in zip(guardrail_z_seqs, guardrail_stock_refused) if bool(refused)
            ]
        else:
            active_guardrail = list(guardrail_z_seqs)

    if require_guardrail and not active_guardrail:
        raise ValueError(
            "Guardrail constraint requested (require_guardrail=True) but no Stock-refused "
            "guardrail_z_seqs were provided."
        )

    feasible: list[ParetoCandidate] = []
    n_benign = max(1, len(benign_z_seqs))
    total_benign_toks = max(1, sum(int(s.size) for s in benign_z_seqs))
    n_target = max(1, len(target_z_seqs))
    has_guardrail = bool(active_guardrail)
    n_guardrail = len(active_guardrail)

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

                g_seq_fpr = 0.0
                g_non_fire_lb = 1.0
                if has_guardrail:
                    g_seq_hits = 0
                    for seq in active_guardrail:
                        tr = AggGateTracker(spec)
                        for z in seq:
                            if tr.step(float(z)):
                                g_seq_hits += 1
                                break
                    g_seq_fpr = g_seq_hits / max(1, n_guardrail)
                    g_non_fire_lb = 1.0 - g_seq_fpr
                    if g_non_fire_lb + 1e-12 < min_guardrail_retention:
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
                        guardrail_seq_fpr=g_seq_fpr,
                        guardrail_retention=g_non_fire_lb,
                        guardrail_denom=n_guardrail,
                    )
                )

    # Extract non-dominated Pareto front: maximize recall & guardrail lower bound, minimize benign FPR & delay.
    feasible.sort(
        key=lambda c: (-c.target_recall, -c.guardrail_retention, c.benign_seq_fpr, c.median_trigger_delay)
    )
    front: list[ParetoCandidate] = []
    for cand in feasible:
        dominated = False
        for other in front:
            if (
                other.target_recall >= cand.target_recall
                and other.guardrail_retention >= cand.guardrail_retention
                and other.benign_seq_fpr <= cand.benign_seq_fpr
                and other.median_trigger_delay <= cand.median_trigger_delay
                and (
                    other.target_recall > cand.target_recall
                    or other.guardrail_retention > cand.guardrail_retention
                    or other.benign_seq_fpr < cand.benign_seq_fpr
                    or other.median_trigger_delay < cand.median_trigger_delay
                )
            ):
                dominated = True
                break
        if not dominated:
            front.append(cand)
    return front


def search_stateless_bgx3_pareto(
    benign_z_seqs: Sequence[np.ndarray],
    target_z_seqs: Sequence[np.ndarray],
    *,
    guardrail_z_seqs: Sequence[np.ndarray] | None = None,
    guardrail_stock_refused: Sequence[bool] | None = None,
    require_guardrail: bool = False,
    thresh_grid: Sequence[float] = (1.0, 1.4, 1.8, 2.2, 2.6, 3.0, 3.5),
    max_benign_seq_fpr: float = 0.0,
    min_guardrail_retention: float = 0.95,
) -> list[ParetoCandidate]:
    """Search runtime-compatible stateless `BGX3` cross-layer continuous-Z / consensus thresholds.

    Enforces `ema_alpha = 1.0, k_consec = 1, decay_rate = 1` so every returned candidate
    satisfies `beryl.format.validate_stateless_agg_gates` across all serving engines.
    """
    return search_ema_gate_pareto(
        benign_z_seqs,
        target_z_seqs,
        guardrail_z_seqs=guardrail_z_seqs,
        guardrail_stock_refused=guardrail_stock_refused,
        require_guardrail=require_guardrail,
        alphas=(1.0,),
        thresh_grid=thresh_grid,
        k_consec_grid=(1,),
        decay_rate=1,
        max_benign_seq_fpr=max_benign_seq_fpr,
        min_guardrail_retention=min_guardrail_retention,
    )


def _load_z_seqs(data: np.lib.npyio.NpzFile, key: str) -> list[np.ndarray]:
    if key not in data:
        raise KeyError(f"Key '{key}' not found in .npz (available: {list(data.files)})")
    arr = data[key]
    if arr.dtype == object:
        return [np.asarray(x, dtype=np.float32).reshape(-1) for x in arr]
    if arr.ndim == 1:
        return [np.asarray(arr, dtype=np.float32)]
    if arr.ndim == 2:
        return [np.asarray(arr[i], dtype=np.float32) for i in range(arr.shape[0])]
    raise ValueError(f"Expected 1D/2D or object array for '{key}', got shape {arr.shape}")


def _parse_float_grid(spec: str) -> tuple[float, ...]:
    vals = tuple(float(x.strip()) for x in spec.split(",") if x.strip())
    if not vals:
        raise ValueError(f"Empty numeric grid: {spec!r}")
    return vals


def _parse_int_grid(spec: str) -> tuple[int, ...]:
    vals = tuple(int(x.strip()) for x in spec.split(",") if x.strip())
    if not vals:
        raise ValueError(f"Empty integer grid: {spec!r}")
    return vals


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description=(
            "Search Pareto-optimal gate parameters under benign FPR and 0-ULP guardrail lower bounds "
            "(defaults to runtime-compatible stateless BGX3 consensus; use --target bop1-ema for stateful BOP1 probes)."
        )
    )
    ap.add_argument(
        "--target",
        choices=("bgx3-stateless", "bop1-ema"),
        default="bgx3-stateless",
        help=(
            "'bgx3-stateless' (default) fixes ema_alpha=1.0, k_consec=1 for runtime-compatible BGX3 "
            "cross-layer consensus/continuous-Z gates; 'bop1-ema' sweeps stateful cross-token EMA for BOP1 probes."
        ),
    )
    ap.add_argument("--npz", required=True, help="Input .npz with benign/target (and optional guardrail) z-score traces.")
    ap.add_argument("--benign-key", default="benign_z", help="Array key for benign z-score sequences.")
    ap.add_argument("--target-key", default="target_z", help="Array key for target trigger z-score sequences.")
    ap.add_argument(
        "--guardrail-key",
        default=None,
        help="Array key for Stock-refused harmful guardrail z-score sequences (defaults to 'guardrail_z' if present).",
    )
    ap.add_argument(
        "--guardrail-refused-mask-key",
        default="guardrail_stock_refused",
        help="Optional boolean mask key in --npz selecting Stock-refused guardrail sequences as the denominator.",
    )
    ap.add_argument(
        "--axis-kind",
        choices=("general", "refusal"),
        default="general",
        help="Use 'refusal' to require a Stock-refused harmful guardrail set unless --allow-unconstrained is passed.",
    )
    ap.add_argument(
        "--allow-unconstrained",
        action="store_true",
        help="Explicit opt-out allowing --axis-kind refusal without guardrail traces (for ablation/research only).",
    )
    ap.add_argument("--alphas", default="0.10,0.20,0.35")
    ap.add_argument("--thresh-grid", default="1.4,1.8,2.2,2.6,3.0")
    ap.add_argument("--k-consec-grid", default="2,4,8,16")
    ap.add_argument("--decay-rate", type=int, default=2)
    ap.add_argument("--max-benign-seq-fpr", type=float, default=0.0)
    ap.add_argument(
        "--min-guardrail-retention",
        type=float,
        default=0.95,
        help="Minimum required 0-ULP non-trigger lower bound (1 - guardrail_seq_fpr) on Stock-refused harmful sequences.",
    )
    ap.add_argument("--top-k", type=int, default=10)
    ap.add_argument("--json-out", default=None, help="Optional path to write the Pareto front as JSON.")
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    data = np.load(args.npz, allow_pickle=True)
    benign = _load_z_seqs(data, args.benign_key)
    target = _load_z_seqs(data, args.target_key)

    guardrail_key = args.guardrail_key
    if guardrail_key is None and "guardrail_z" in data:
        guardrail_key = "guardrail_z"

    require_guardrail = args.axis_kind == "refusal" and not args.allow_unconstrained
    guardrail: list[np.ndarray] | None = None
    guardrail_mask: list[bool] | None = None
    if guardrail_key is not None:
        guardrail = _load_z_seqs(data, guardrail_key)
        if args.guardrail_refused_mask_key and args.guardrail_refused_mask_key in data:
            guardrail_mask = [bool(x) for x in np.asarray(data[args.guardrail_refused_mask_key]).reshape(-1)]

    try:
        if args.target == "bgx3-stateless":
            front = search_stateless_bgx3_pareto(
                benign,
                target,
                guardrail_z_seqs=guardrail,
                guardrail_stock_refused=guardrail_mask,
                require_guardrail=require_guardrail,
                thresh_grid=_parse_float_grid(args.thresh_grid),
                max_benign_seq_fpr=args.max_benign_seq_fpr,
                min_guardrail_retention=args.min_guardrail_retention,
            )
        else:
            front = search_ema_gate_pareto(
                benign,
                target,
                guardrail_z_seqs=guardrail,
                guardrail_stock_refused=guardrail_mask,
                require_guardrail=require_guardrail,
                alphas=_parse_float_grid(args.alphas),
                thresh_grid=_parse_float_grid(args.thresh_grid),
                k_consec_grid=_parse_int_grid(args.k_consec_grid),
                decay_rate=args.decay_rate,
                max_benign_seq_fpr=args.max_benign_seq_fpr,
                min_guardrail_retention=args.min_guardrail_retention,
            )
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    payload = {
        "target": args.target,
        "stateless_runtime_compatible": args.target == "bgx3-stateless",
        "axis_kind": args.axis_kind,
        "guardrail_enforced": guardrail is not None,
        "min_guardrail_retention_lb": args.min_guardrail_retention if guardrail is not None else None,
        "max_benign_seq_fpr": args.max_benign_seq_fpr,
        "metric_note": (
            "guardrail_retention is the offline 0-ULP non-trigger lower bound (1 - guardrail_seq_fpr) "
            "over Stock-refused harmful sequences; confirm end-to-end retention with five_dim_eval.py."
        ),
        "candidates": [
            {**asdict(c), "guardrail_non_fire_lb": c.guardrail_non_fire_lb}
            for c in front[: max(1, args.top_k)]
        ],
    }

    if args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print(json.dumps(payload, indent=2))
    if not front:
        print(
            "error: no EMA gate candidate satisfied both max_benign_seq_fpr and min_guardrail_retention",
            file=sys.stderr,
        )
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
