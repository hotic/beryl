# Beryl Calibration Suite

Engine-agnostic calibration pipelines for producing `.bga` (v1–v3) sidecars and `.bop` read-only overthinking probes directly from native engine activation captures (no PyTorch dequantization required for large quantized checkpoints).

## Components

- [`ct_scan.py`](ct_scan.py): Cross-validated per-site CT scan (grouped $K$-fold OOF AUROC, Cohen's $d$, TPR at fixed FPR, and Fisher-LDA direction extraction across all $2L$ sublayer write sites).
- [`pareto_search.py`](pareto_search.py): Multi-objective threshold & gain search finding the Pareto frontier between **benign/borderline zero-FPR** and **target activation recall**, supporting both BGA2 single-site gates and BGA3 cross-layer EMA gates.
- [`calibrate_bop.py`](calibrate_bop.py): Fits a read-only attention-tap `.bop` (`BOP1`) overthinking probe from grouped reasoning traces and searches EMA canyon parameters (`alpha`, `thresh`, `k_consec`).
- [`examples/benign_conciseness.py`](examples/benign_conciseness.py): Self-contained benign calibration demo producing verified BGA3 (orthogonal multi-axis spherical) and `.bop` artifacts.

All bundled examples use strictly neutral, benign control tasks (response conciseness, false-refusal mitigation on defensive engineering prompts, and reasoning-loop termination).
