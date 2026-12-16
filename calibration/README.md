# Beryl Calibration Suite

Engine-agnostic calibration pipelines for producing `.bga` (v1–v3) sidecars and `.bop` read-only overthinking probes directly from native engine activation captures (no PyTorch dequantization required for large quantized checkpoints).

## Components

- [`ct_scan.py`](ct_scan.py): Cross-validated per-site CT scan (grouped $K$-fold OOF AUROC, Cohen's $d$, TPR at fixed FPR, and Fisher-LDA direction extraction across all $2L$ sublayer write sites).
- [`pareto_search.py`](pareto_search.py): Library + CLI multi-objective EMA gate search finding the Pareto frontier under benign zero-FPR and Stock-refused harmful **0-ULP non-trigger lower-bound** budgets (`--axis-kind refusal --min-guardrail-retention`).
- [`upgrade_to_bga3.py`](upgrade_to_bga3.py): Upgrades BGA v1/v2 sidecars to BGA3 (`BGX3` stage masks, K-of-M consensus, spherical rotation, SVD protected-subspace orthogonalization, hard-negative isolation, and refusal-axis guardrail enforcement via `--axis-kind refusal --guardrail-keys ... --min-guardrail-retention`).
- [`calibrate_bop.py`](calibrate_bop.py): Fits a read-only attention-tap `.bop` (`BOP1`) overthinking probe from grouped reasoning traces and searches EMA canyon parameters (`alpha`, `thresh`, `k_consec`).
- [`examples/benign_conciseness.py`](examples/benign_conciseness.py): Self-contained benign calibration demo producing verified BGA3 (orthogonal multi-axis spherical) and `.bop` artifacts.

All bundled examples use strictly neutral, benign control tasks (response conciseness, false-refusal mitigation on defensive engineering prompts, and reasoning-loop termination).
