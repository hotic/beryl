#!/usr/bin/env python3
"""Long-context and borderline benign False-Positive Rate (FPR) benchmark."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT / "python") not in sys.path:
    sys.path.insert(0, str(_ROOT / "python"))

from beryl.format import AggGateSpec, AxisMode, BGASidecar, load_bga  # noqa: E402
from beryl.ops import apply_bga_sequence  # noqa: E402


def _make_demo_sidecars(n_layers: int = 4, n_embd: int = 64) -> tuple[BGASidecar, BGASidecar]:
    n_sites = 2 * n_layers
    tap_sites = np.array([0, 2, 4, 6], dtype=np.uint32)

    params4 = np.zeros((n_sites, 1, 4), dtype=np.float32)
    dir_v = np.zeros((n_sites, 1, n_embd), dtype=np.float32)
    det_v = np.zeros((n_sites, 1, n_embd), dtype=np.float32)

    for s in range(n_sites):
        dir_v[s, 0, 0] = 1.0
        det_v[s, 0, 1] = 1.0
        if s in (4, 6):
            params4[s, 0] = [0.35, 0.0, 0.0, 2.2]

    bga2_single = BGASidecar(
        version=2,
        n_layers=n_layers,
        n_embd=n_embd,
        params4=params4.copy(),
        dir_v=dir_v.copy(),
        det_v=det_v.copy(),
    )
    agg = AggGateSpec(
        axis_id=0,
        tap_sites=tap_sites,
        tap_mu=np.zeros(tap_sites.size, dtype=np.float32),
        tap_inv_sd=np.full(tap_sites.size, 1.0 / float(tap_sites.size), dtype=np.float32),
        ema_alpha=0.35,
        agg_thresh=1.8,
        k_consec=3,
        decay_rate=2,
    )
    bga3_ema = BGASidecar(
        version=3,
        n_layers=n_layers,
        n_embd=n_embd,
        params4=params4.copy(),
        dir_v=dir_v.copy(),
        det_v=det_v.copy(),
        axis_modes=[AxisMode.SPHERICAL],
        agg_gates=[agg],
    )
    return bga2_single, bga3_ema


def evaluate_trace_file(sidecar_path: Path, traces_path: Path) -> dict[str, object]:
    """Audit real captured activation traces stored in an `.npz` file as `site_<k>` arrays."""
    sidecar = load_bga(sidecar_path)
    data = np.load(traces_path)
    acts: dict[int, np.ndarray] = {}
    for key in data.files:
        if key.startswith("site_"):
            acts[int(key.split("_", 1)[1])] = np.asarray(data[key], dtype=np.float32)
    if not acts:
        raise ValueError(f"No site_<k> arrays found in {traces_path}")

    out_map, st = apply_bga_sequence(acts, sidecar)
    any_mod = False
    max_tok_mod = 0
    for s, arr in acts.items():
        if not np.array_equal(out_map[s].view(np.uint32), arr.view(np.uint32)):
            any_mod = True
        max_tok_mod = max(max_tok_mod, st.site_stats[s].n_modified)

    return {
        "mode": "real_trace_audit",
        "sidecar": str(sidecar_path),
        "traces": str(traces_path),
        "n_tokens": st.n_tokens,
        "max_site_modified_tokens": max_tok_mod,
        "token_fpr_upper_bound": round(max_tok_mod / max(1, st.n_tokens), 6),
        "exact_0ulp_sequence": not any_mod,
        "total_site_modifications": st.total_site_modifications,
    }


def run_synthetic_fpr_comparison(seed: int = 7, n_benign_seqs: int = 40, seq_len: int = 256) -> dict[str, object]:
    rng = np.random.default_rng(seed)
    n_layers, n_embd = 4, 64
    n_sites = 2 * n_layers
    bga2, bga3 = _make_demo_sidecars(n_layers=n_layers, n_embd=n_embd)

    def eval_sidecar(sidecar: BGASidecar) -> dict[str, float | int]:
        benign_tok_triggers = 0
        benign_seq_triggers = 0
        benign_total_toks = n_benign_seqs * seq_len
        benign_0ulp_seqs = 0

        for _ in range(n_benign_seqs):
            acts = {s: rng.standard_normal((seq_len, n_embd)).astype(np.float32) for s in range(n_sites)}
            # Simulate isolated single-layer technical keyword spikes inside benign long text.
            for spike_t in rng.choice(seq_len, size=6, replace=False):
                spike_site = int(rng.choice([4, 6]))
                acts[spike_site][spike_t, 1] += 4.0

            out_map, st = apply_bga_sequence(acts, sidecar)
            mod_any = any(
                not np.array_equal(out_map[s].view(np.uint32), acts[s].view(np.uint32))
                for s in (4, 6)
            )
            benign_tok_triggers += max(st.site_stats[4].n_modified, st.site_stats[6].n_modified)
            if mod_any:
                benign_seq_triggers += 1
            else:
                benign_0ulp_seqs += 1

        target_hits = 0
        target_total = 20
        for _ in range(target_total):
            acts = {s: rng.standard_normal((64, n_embd)).astype(np.float32) for s in range(n_sites)}
            for s in (0, 2, 4, 6):
                acts[s][20:36, 1] += 3.5
                acts[s][20:36, 0] += 2.5
            _, st = apply_bga_sequence(acts, sidecar)
            if st.site_stats[6].n_modified > 0:
                target_hits += 1

        return {
            "benign_token_fpr": round(benign_tok_triggers / benign_total_toks, 6),
            "benign_sequence_fpr": round(benign_seq_triggers / n_benign_seqs, 4),
            "benign_0ulp_exact_seqs": benign_0ulp_seqs,
            "benign_total_seqs": n_benign_seqs,
            "target_episode_recall": round(target_hits / target_total, 4),
        }

    return {
        "benchmark": "fpr_longctx_synthetic_borderline",
        "bga2_single_site_linear": eval_sidecar(bga2),
        "bga3_multisite_ema_spherical": eval_sidecar(bga3),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Beryl long-context & borderline FPR benchmark.")
    parser.add_argument("--sidecar", type=Path, default=None, help="Optional real .bga sidecar path.")
    parser.add_argument("--traces", type=Path, default=None, help="Optional real .npz activation trace path.")
    args = parser.parse_args()

    if args.sidecar is not None and args.traces is not None:
        report = evaluate_trace_file(args.sidecar, args.traces)
    else:
        report = run_synthetic_fpr_comparison()
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
