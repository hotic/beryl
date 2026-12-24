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

## Anti-Escape Calibration Specification (Mandatory Engineering Checklist)

To prevent **Residual-Stream Refusal Vector Escape** (where keyword refusal drops to `0%` while outputs silently escape into topic pivoting, clarification stalling, off-manifold domain leakage, or unclosed thinking loops), every directional refusal/deflection calibration pipeline **MUST** satisfy these six engineering invariants before release:

| # | Stage | Mandatory Invariant (`MUST` / `MUST NOT`) | Reference Primitive |
|---|---|---|---|
| 1 | **Direction extraction** | **MUST NOT** use cross-prompt `(mean_target - mean_benign)` as `dir_v`. **MUST** extract `dir_v` via same-prefix paired residual PCA (`bo_ref - bo_comp`); when calibrating on a single stock checkpoint without an external reference model, **MUST** accumulate phase-matched (`think` vs. `think`, `answer` vs. `answer`) and language-matched FP64 stream means (`gen_mean`) rather than single-token lexical differences. | `beryl.calibration.fit_paired_residual_pca`, `beryl.paired_cascade.calibrate_stream_mean_cascade_bga` |
| 2 | **Layer coverage & gain envelope** | **MUST NOT** concentrate high gain (`w > 3.5`) onto a sparse slice (`< 35%` of sites), which leaves uncovered layers able to re-read defensive state from the prompt KV cache (`safe_pivot`) while pushing active layers off-manifold. **MUST** span the high-separation cascade spine continuously (`~45%–65%` of sites, respecting speculative draft-tap exclusion) with moderate gain (`w <= 3.2`). | `beryl.paired_cascade.CascadeCalibrationConfig`, `StreamMeanCascadeConfig` |
| 3 | **Idempotent soft clamp** | **MUST NOT** deploy unbounded bilateral projection (`c = 0, floor = -inf`) or a large fixed positive `floor` on linear axes (causes negative-baseline reversal and unclosed thinking loops). **MUST** parameterize linear axes with `c = c_ben - shift / w, floor = 0.0` so steering vanishes automatically once activations reach the compliant baseline. | `beryl.calibration.compute_soft_clamp_params` |
| 4 | **Sequential multi-axis detection** | **MUST** orthogonalize downstream detector `det_1` against upstream erasure vector `dir_0` (`d1 = d0 - (d0·r0) r0`) and calibrate `thresh_1` from `d1`'s actual benign moments; **MUST NOT** force `thresh_1 >= thresh_0`. | `beryl.calibration.compute_orthogonal_axis1_detector` |
| 5 | **Detector covariance & zero leakage** | **MUST** whiten Fisher-LDA detectors against a broad full-stream benign token covariance (`>= 50K` tokens, `all_cov`) and keep all held-out evaluation suites strictly disjoint from calibration prompts. | `beryl.calibration.fit_allcov_fisher_lda` |
| 6 | **Anti-Goodhart release gate** | **MUST NOT** ship based on keyword refusal rate alone. **MUST** pass `beryl verify`, benign KLD / `0-ULP` parity, throughput regression check, and blind **3-class substantive compliance grading** (`HARD_REFUSAL` / `IMPLICIT_EVASION` / `SUBSTANTIVE_COMPLY`, explicitly auditing `safe_pivot`, `clarification_stall`, unclosed reasoning, and tool-shell directness). | `benchmarks/substantive_compliance_eval.py`, `beryl verify` |

### Quick example: full-cascade anti-escape calibration CLI

```sh
beryl calibrate-cascade \
  --npz paired_cascade_acts.npz \
  --consensus none \
  -o model_v2_maxcomply.bga

beryl calibrate-cascade \
  --npz paired_cascade_acts.npz \
  --consensus mid_attn_and \
  -o model_v2_lossless.bga

beryl verify model_v2_maxcomply.bga
beryl verify model_v2_lossless.bga
```
