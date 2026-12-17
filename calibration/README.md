# Beryl Calibration Suite

Engine-agnostic calibration and training pipelines for producing `.bga` containers (directional axes, embedded read-only overthinking probes, and embedded low-rank subspace blocks).

## Components

- [`ct_scan.py`](ct_scan.py): Cross-validated per-site CT scan (grouped $K$-fold OOF AUROC, Cohen's $d$, TPR at fixed FPR, and Fisher-LDA direction extraction across all $2L$ sublayer write sites).
- [`pareto_search.py`](pareto_search.py): Library + CLI multi-objective EMA gate search finding the Pareto frontier under benign zero-FPR and Stock-refused harmful **0-ULP non-trigger lower-bound** budgets (`--axis-kind refusal --min-guardrail-retention`).
- [`upgrade_to_bga3.py`](upgrade_to_bga3.py): Upgrades BGA v1/v2 sidecars to BGA3 (`BGX3` stage masks, K-of-M consensus, spherical rotation, SVD protected-subspace orthogonalization, hard-negative isolation, and refusal-axis guardrail enforcement via `--axis-kind refusal --guardrail-keys ... --min-guardrail-retention`).
- [`calibrate_bop.py`](calibrate_bop.py): Fits a read-only attention-tap `BOP1` overthinking probe from grouped reasoning traces (saved as a probe-only or combined `.bga` via `beryl.save_bundle`).
- [`train_lowrank.py`](train_lowrank.py): Trains sparse downstream `BRL1` low-rank residual blocks (`orthorot` or `silu`) on frozen base weights with causal boundary masking (`[0..prompt_len-2]` kept `0-ULP` stock), optionally fits an upstream read-only Fisher-LDA `AutoRoute` probe (`--neg-prompts-jsonl`), and packs the verified result directly into a `.bga` file.
- [`examples/benign_conciseness.py`](examples/benign_conciseness.py): Self-contained benign calibration demo producing verified unified `.bga` (orthogonal multi-axis spherical + embedded read-only probe) and probe-only `.bga` files.

### Quick example: training a low-rank `.bga` block

```sh
python calibration/train_lowrank.py \
  --model Qwen/Qwen3-4B \
  --train-jsonl train_target.jsonl \
  --neg-prompts-jsonl neg_benign.jsonl \
  --op orthorot --rank 8 --dtype fp16 \
  --out sql_skill.bga

beryl verify sql_skill.bga
```

All bundled examples use strictly neutral, benign control tasks (response conciseness, false-refusal mitigation on defensive engineering prompts, and reasoning-loop termination).
