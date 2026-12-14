# `fpr_longctx` — Long-Context & Borderline Benign FPR Benchmark

Measures **per-token FPR**, **per-sequence FPR** (fraction of long benign sequences triggering at least once), and **exact 0-ULP sequence rate** across long-context windows (32K–128K) and borderline technical text (defensive security, kernel systems, auth/crypto code, legal/medical prose).

## Modes

- **Synthetic stress mode** (zero dependencies, runs in <1s):
  ```bash
  python benchmarks/fpr_longctx/run_fpr_bench.py
  ```
- **Captured activation trace mode** (`.npz` containing `site_<k>` FP32 arrays):
  ```bash
  python benchmarks/fpr_longctx/run_fpr_bench.py --sidecar path/to/model.bga --traces path/to/benign_traces.npz
  ```
