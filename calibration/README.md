# Beryl Calibration Suite

Engine-agnostic calibration and training pipelines for producing `.bga` containers (directional axes, embedded read-only overthinking probes, and embedded low-rank subspace blocks).

## Components

- [`calibrate_bga.py`](calibrate_bga.py) / `beryl calibrate`: End-to-end BGA3 (`BGX3`) directional sidecar calibration from pre-captured `--npz` archives or live `--model` HuggingFace capture (`--all-cov` full-stream token covariance whitening, `--protect-keys` / `--protect-jsonl` SVD capability nullspaces, and `--consensus vote|staggered_veto` multi-prototype K-means continuous-Z guardrail vetoes).
- `beryl calibrate-cascade` (`beryl.paired_cascade`): Decoupled full-cascade BGA3 calibration combining `all_cov`-whitened Fisher-LDA detectors (`det_v`) with **same-prefix paired residual PCA** (`fit_paired_residual_pca`, cancelling cross-prompt topic confounding) and idempotent `floor = 0.0` shifted soft-clamping (`compute_soft_clamp_params`), eliminating off-manifold over-push and KV-cache deflection re-injection while keeping `--consensus none` eligible for single-kernel `1-sync` fused execution. Paired with [`../benchmarks/substantive_compliance_eval.py`](../benchmarks/substantive_compliance_eval.py) for 3-class anti-Goodhart evaluation (`HARD_REFUSAL` / `IMPLICIT_EVASION` / `SUBSTANTIVE_COMPLY`).
- [`calibrate_bop.py`](calibrate_bop.py) / `beryl calibrate-probe`: End-to-end read-only attention-tap `BOP1` overthinking probe calibration (into a standalone probe-only `.bga` or merged directly onto `--base <base.bga>`).
- [`ct_scan.py`](ct_scan.py): Library + CLI cross-validated per-site CT scan (grouped $K$-fold OOF AUROC, Cohen's $d$, TPR at fixed FPR, and Fisher-LDA direction extraction across all $2L$ sublayer write sites).
- [`pareto_search.py`](pareto_search.py): Library + CLI multi-objective gate search finding the Pareto frontier under benign zero-FPR and Stock-refused harmful **0-ULP non-trigger lower-bound** budgets (`--target bgx3-stateless` default for runtime-compatible `ema_alpha=1.0, k_consec=1` `BGX3` consensus, or `--target bop1-ema` for stateful cross-token `BOP1` probes).
- [`upgrade_to_bga3.py`](upgrade_to_bga3.py): Upgrades BGA v1/v2 sidecars to BGA3 (`BGX3` stage masks, K-of-M consensus, spherical rotation, SVD protected-subspace orthogonalization, hard-negative isolation, and refusal-axis guardrail enforcement via `--axis-kind refusal --guardrail-keys ... --min-guardrail-retention`).
- [`train_lowrank.py`](train_lowrank.py): Trains sparse downstream `BRL1` low-rank residual blocks (`orthorot` or `silu`) on frozen base weights with causal boundary masking (`[0..prompt_len-2]` kept `0-ULP` stock), optionally fits an upstream read-only Fisher-LDA `AutoRoute` probe (`--neg-prompts-jsonl`), and packs the verified result directly into a `.bga` file.
- [`examples/benign_conciseness.py`](examples/benign_conciseness.py): Self-contained benign calibration demo producing verified unified `.bga` (orthogonal multi-axis spherical + embedded read-only probe) and probe-only `.bga` files.

### Quick example: end-to-end directional `.bga` & `BOP1` probe calibration

```sh
beryl calibrate \
  --model Qwen/Qwen3-4B \
  --pos-jsonl pos_borderline.jsonl \
  --neg-jsonl neg_benign.jsonl \
  --guardrail-jsonl guardrail_refused.jsonl \
  --protect-jsonl protect_math_code.jsonl \
  --all-cov --mode spherical --stage decode --consensus staggered_veto \
  -o guarded_steer.bga

beryl calibrate-probe \
  --npz overthink_traces.npz \
  --base guarded_steer.bga \
  -o unified_release.bga

beryl verify unified_release.bga
```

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
