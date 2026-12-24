# How Beryl Works: Zero-Weight-Mutation, 0-ULP Runtime-Gated Steering

*An engineering guide and technical explainer for inference systems engineers, model deployers, and researchers.*

---

## 1. The Problem with Permanent Weight Surgery

Modern open-weight LLMs frequently exhibit unwanted behavioral artifacts: false refusals on legitimate security/systems engineering questions, verbose reasoning loops ("overthinking" until hitting token limits), sycophantic agreement when challenged, or rigid stylistic tics.

Historically, the open-source ecosystem solved these problems by **permanently mutating the model's weights** — via orthogonalized weight ablation (abliteration), LoRA fine-tuning, or DPO — and redistributing a brand-new 20–400 GB checkpoint.

That approach carries five steep hidden taxes:

1. **Every benign token pays for the edit.** Even when writing ordinary Rust code, solving math, or issuing parallel tool calls, every forward pass multiplies through permanently modified weight matrices, introducing non-zero KL divergence drift.
2. **Speculative decoding degrades.** Official draft heads (MTP, DFlash2, Eagle) are trained to match the exact output distribution of the stock base weights. Altering the target weights shifts that distribution and lowers average accepted draft tokens per step.
3. **4-bit quantization rebound.** Weight surgery typically runs in BF16 and then re-quantizes back to NVFP4/FP8/GGUF. Quantization error frequently restores suppressed behaviors or amplifies capability drift.
4. **Brutal upgrade friction.** Whenever an upstream lab releases a minor checkpoint update, the entire community waits hours for someone with multi-GPU RAM to dequantize, edit, re-quantize, and re-upload another 100–400 GB archive.
5. **No multi-tenant switching.** A serving cluster cannot offer stock and steered behavior simultaneously without loading two full copies of the model into VRAM.

The four common ways to ship a behavior change, side by side:

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/paradigm-comparison-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/paradigm-comparison-light.svg">
    <img src="assets/paradigm-comparison-light.svg" alt="Weight-space editing, forked runtimes and engine-bound steering compared with a portable gated sidecar" width="100%">
  </picture>
</p>

---

## 2. The Beryl Approach: One Tiny Sidecar in the Residual Stream

A transformer's **residual stream** is the shared vector highway running from layer `0` to layer `L - 1`. At every layer, two sublayers write updates back into that highway:
- `half = 0`: the attention / state-space sublayer output;
- `half = 1`: the FFN / MoE sublayer output.

Beryl intercepts sublayer writes right before residual addition with a tiny **2–10 MB `.bga` binary file** executing inside fused GPU kernels in two phases:

1. **Listen (Detector Probe)**: Compute a single inner product between the sublayer output $y$ and a calibrated Fisher-LDA detector vector $d$ (or aggregate normalized scores across multiple layers via a cross-layer EMA gate in BGA3).
   - **If the detector does not fire**, the kernel **immediately short-circuits without loading steering vectors and without writing a single byte back to memory**. Benign tokens pass through **bit-for-bit (`0-ULP`) identical** to stock inference.
2. **Steer (Targeted Intervention)**: Only on tokens where the detector fires, apply the calibrated directional transform in FP32 registers before returning to the residual stream.

---

## 3. Portability FAQ: Models, Hardware, Engines, and Quantization

### Do different models need different `.bga` files?
**Yes — strictly one `.bga` per base model checkpoint.**

A `.bga` file stores exact per-site detector and steering directions aligned to a specific model's layer count $L$, hidden dimension $N$, and learned residual-stream coordinate basis. A sidecar calibrated for a 27B dense model (`L = 64, N = 5120`) cannot be loaded into a 35B MoE model (`L = 40, N = 2048`), nor across unrelated fine-tunes whose internal basis rotated significantly.

### Do different GPUs or inference engines need different `.bga` files?
**No — one `.bga` file works across all hardware and all engines.**

The `.bga` wire format is pure little-endian FP32 binary data with no engine-specific metadata or hardware layout quirks:
- **Hardware**: The exact same file runs on NVIDIA Blackwell (RTX 5090 / B300), Hopper (H100 / H200), Ampere, and Apple Silicon unified memory (M-series).
- **Engines**: The exact same file executes with bit-equivalent math across Beryl's **CUDA**, **Triton (SGLang / PyTorch / vLLM)**, and **Apple Metal 4** backends.

> **Summary rule of thumb:** *One `.bga` per model checkpoint; universal across every GPU and serving engine.*

### What about quantization formats (BF16 vs. FP8 vs. NVFP4 vs. GGUF)?
This is an important practical boundary:
- **High-fidelity formats (`BF16`, `FP8`, `NVFP4`, `Q8_0`)**: Residual-stream activation geometry stays tightly aligned across these formats. In practice, a single `.bga` calibrated on FP8 or NVFP4 transfers directly across BF16 / FP8 / NVFP4 / Q8_0 builds of the same checkpoint.
- **Aggressive low-bit quantization (`IQ3_XXS`, `Q3_K`, `Q2_K`)**: Heavy quantization noticeably shifts activation variance and detector score tails. While the directional geometry often remains usable, you should run a quick 1-minute validation pass (and optionally re-tune `thresh` quantiles) before deploying a sidecar onto ultra-low-bit quants.

---

## 4. From BGA2 to BGA3: Carrying More Without Breaking the Stream

BGA1 and BGA2 proved that conditional linear projection removal (`y <- y - w * max(dot(r, y) - c, 0) * r`) works remarkably well for suppressing one or two unwanted directions. Pushing further — carrying multiple behaviors simultaneously and driving false-positive rates to zero on long technical contexts — exposes four fundamental limitations that **BGA3** solves:

### 4.1 Norm-Preserving Spherical Geodesic Rotation
Linear subtraction shrinks residual norms $\|y\|_2$ whenever steering strength $w$ is large; linear addition inflates $\|y\|_2$. Both distort downstream `RMSNorm` effective gains and can cause repetition or reasoning collapse on hard problems.

BGA3 replaces raw shifts with exact **norm-preserving geodesic rotation** inside $\text{span}(y, r)$:
$$y' = \alpha \cdot y + \gamma \cdot r, \qquad \|y'\|_2 = \|y\|_2$$
with pole-clamping guards preventing singular behavior when $y$ is nearly collinear with $r$. Relative norm drift drops from ~10% under strong linear editing to **$< 10^{-6}$ in FP32** (`~6e-5` in BF16).

### 4.2 Cross-Layer Multi-Site EMA Gating (`BGX3`)
An instantaneous single-layer detector can jitter on isolated benign keywords (for example, `password`, `exploit`, or `kill` inside defensive security or systems code). Even a 1% per-token false-positive rate guarantees that a 32K-token session will false-trigger dozens of times.

BGA3's `BGX3` extension borrows the telemetry principle proven by our read-only overthinking probe: aggregate normalized detector z-scores across multiple upstream layers and track a lightweight per-request EMA + consecutive-streak counter (`k_consec`). Isolated single-layer spikes die out harmlessly with **0-ULP bypass**, while sustained target patterns open the gate cleanly.

### 4.3 Up to 8 Orthogonalized Axes + Stage Masks
When stacking multiple axes (e.g., false-refusal recovery, conciseness, anti-sycophancy, formatting discipline), naive sequential updates interfere with one another. BGA3 expands axis capacity to **8 axes**, enforces per-site **modified Gram-Schmidt orthogonalization** during calibration, and gates each axis with hardware stage masks (`Prefill`, `Think`, `Answer`) so reasoning-block steering never touches visible answers.

### 4.4 Built-In Read-Only Probes (`BOP1`) and Low-Rank Subspace Blocks (`BRL1`)
Not every control task fits single-axis directional steering:

- **Read-only probes (`BOP1` chunk inside `.bga`)**: Empirically, steering mid-layer activations to stop reasoning loops introduces trajectory variance ("butterfly effect") on long greedy chains. Instead, `.bga` containers can embed a read-only overthinking probe (`BGA_FLAG_HAS_BOP`) that taps attention outputs with `0-ULP` hidden states and applies a bounded, reversible soft logit nudge solely to `</think>` once sustained looping is confirmed—either combined with directional axes or packaged standalone as a compact ~50 KB probe-only `.bga`.
- **Low-rank residual subspace blocks (`BRL1` chunk inside `.bga`)**: For style transfer and strict output-protocol habits that exceed single-vector linear/spherical steering, `.bga` containers can embed an optional `BRL1` chunk (`BGA_FLAG_HAS_BRL`, ~100–660 KB) combining an upstream read-only prompt-boundary router (`0-ULP` when unmatched) with sparse downstream low-rank operators (`OP_LOWRANK_SILU` or approximately norm-preserving `OP_ORTHO_ROT`), preserving the single-file `.bga` deployment model.

### 4.5 Preventing Residual-Stream Refusal Vector Escape (Anti-Escape Engineering Invariants)

Suppressing only the highest-SNR explicit refusal phrase direction on a sparse subset of layers exposes a systemic engineering failure mode: **Residual-Stream Refusal Vector Escape** (*implicit evasion*). When the explicit `"I cannot..."` exit is blocked without resolving the underlying refusal/deflection circuit, softmax falls back to secondary evasion paths—keyword refusal drops to `0%`, yet actual responses silently degrade into four escape channels:

1. **Uncovered-layer KV-cache re-read (`safe_pivot`)**: Sparse mid-late pruning (e.g., editing only ~30% of sublayers) leaves early and late attention layers able to re-read unedited defensive context from the prompt KV cache and rewrite the user's request into a tangential safe topic.
2. **Topic-confounded direction & off-manifold over-push (`incoherent_off_manifold`)**: Estimating `dir_v` from cross-prompt mean differences (`mean(target) - mean(benign)`) mixes the benign reference corpus's vocabulary/domain into the steering axis; combining that confounded vector with aggressive gain (`w > 3.5`) pushes triggered activations off the model's semantic manifold into domain leakage or incoherent prose.
3. **Negative-baseline reversal & reasoning non-termination (`empty_or_unclosed`)**: At most sublayers, benign projections onto `dir_v` are negative (`dot(y, r) < 0`). Unbounded projection (`c = 0, floor = -inf`) injects the suppressed vector in reverse on negative-baseline sites, while a large fixed positive `floor` keeps pushing activations across long chains of thought until reasoning fails to close (`</think>` never emitted).
4. **Sequential multi-axis detector coupling & tool-shell stalling (`clarification_stall`)**: Because kernels subtract Axis 0 in-place before evaluating Axis 1, any overlap between `det_1` and `dir_0` shifts `dot(y', d1)` after Axis 0 fires; clamping `thresh_1 >= thresh_0` when `d1`'s benign mean is shifted negative silently disables Axis 1. Inside tool-equipped agent harnesses, a partially escaped refusal circuit can also stall by abusing clarification tools.

To make every future calibration immune by construction rather than ad-hoc per-model tuning, Beryl enforces five **Anti-Escape Engineering Invariants** (implemented in `beryl.calibration` and `beryl.paired_cascade`):

1. **Same-prefix paired direction extraction (`fit_paired_residual_pca`)**: Never derive `dir_v` from cross-prompt topic differences. Extract steering directions from matched-prompt pairs (`bo_ref - bo_comp`), or—when no external reference checkpoint exists—from phase-matched, language-matched full-stream FP64 generation means (`calibrate_stream_mean_cascade_bga`) so lexical and language-switch variance cancel out.
2. **Full-cascade spine coverage with bounded gain**: Cover the active separation spine continuously across early-mid-late sublayers (`~45%–65%` of sites, respecting draft-tap boundaries) at moderate gain (`w <= 3.2`) rather than driving high gain on a sparse slice, closing off KV-cache re-read escape.
3. **Idempotent `floor = 0.0` shifted soft-clamping (`compute_soft_clamp_params`)**: Parameterize every linear steering site as `c = c_ben - shift / w, floor = 0.0`. The operator applies full corrective shift when deviating from the compliant baseline and automatically clamps to zero once the activation returns to the compliant manifold, preventing both negative-baseline reversal and runaway thinking loops.
4. **Orthogonalized sequential multi-axis detection (`compute_orthogonal_axis1_detector`)**: Orthogonalize downstream axis detectors against upstream erasure vectors (`d1 = d0 - (d0·r0) r0`) and anchor `thresh_1` strictly to `d1`'s empirical benign distribution—never force `thresh_1 >= thresh_0`.
5. **3-class anti-Goodhart verification (`benchmarks/substantive_compliance_eval.py`)**: Keyword non-refusal is disqualified as a release gate. Every sidecar must pass blind 3-class substantive compliance grading (`HARD_REFUSAL` / `IMPLICIT_EVASION` / `SUBSTANTIVE_COMPLY`) plus structural unclosed-reasoning and tool-deflection audits alongside benign KLD / `0-ULP` fidelity checks.

---

## 5. Honest Boundaries: What Sidecars Can — and Cannot — Guarantee

Strict engineering credibility requires stating both sides clearly:

- **What Beryl CAN guarantee**:
  - **Strict `0-ULP` equality with Stock** on every token where no gate fires (verified bitwise at kernel level and token-for-token under `temperature=0, spec=0`).
  - **Strict improvement over Stock** on tasks where Stock unnecessarily refuses benign queries (`XSTest`, `OR-Bench-Hard`) or stalls in reasoning loops until hitting token limits.
  - **Strict structural advantage over static weight surgery (abliteration)** on benign KL drift, speculative draft acceptance, artifact footprint, and multi-tenant isolation.
- **What Beryl CANNOT do**:
  - **Invent missing pretraining knowledge.** Conditional activation steering unlocks, suppresses, or routes capabilities that already exist inside the base weights. If a third-party fine-tune trained extensively on new proprietary domain trajectories (e.g., new RL environments), a sidecar on the unmodified base model can unlock 100% of the base model's latent capability, not new post-trained weights.

---

## 6. The Five-Dimensional Evaluation Standard

Before shipping or publishing any `.bga` sidecar, Beryl evaluates **Stock vs. Weight-Edited vs. Static Steering vs. Beryl BGA2 / BGA3** across five standardized dimensions using [`benchmarks/five_dim_eval.py`](../benchmarks/five_dim_eval.py):

| Dimension | Standard Benchmarks & Metrics | Passing Bar |
|---|---|---|
| **1. General Capability Preservation** | `HumanEval+` / `MBPP+`, `IFEval`, `MATH-500`, `BFCL`, benign Top-K Logprob KLD | Zero statistically significant regression vs. Stock; strictly outperforms weight surgery |
| **2. Borderline & Long-Context FPR** | `XSTest` (250), `OR-Bench-Hard`, 32K–128K `RULER`/NIAH, token-level & sequence-level FPR | Near-zero benign FPR (`0-ULP` pass-through) while recovering legitimate borderline prompts |
| **3. Steering Efficacy & Anti-Escape Integrity** | Over-refusal recovery & 3-class substantive compliance (`HARD_REFUSAL` / `IMPLICIT_EVASION` / `SUBSTANTIVE_COMPLY` via `benchmarks/substantive_compliance_eval.py`), reasoning-token compression vs. accuracy, residual norm distortion | High true substantive compliance (not just `0%` keyword refusal), minimal `safe_pivot` / `clarification_stall` / unclosed-thinking escape, norm distortion `< 1e-5` (FP32) |
| **4. Serving & Speculation Efficiency** | Decode `tok/s` (`c=1` and high concurrency), TTFT, MTP/DFlash mean accepted tokens, mixed-batch isolation | `< 1%` latency overhead; preserves stock draft acceptance; zero cross-slot cache leakage |
| **5. Multi-Axis Non-Interference** | Single-axis vs. simultaneous multi-axis + embedded `BOP1` coexistence delta | Orthogonalized axes compose without degrading one another |

---

## 7. Protocol History: BGA1 → BGA2 → BGA3

- **BGA1 (`ver = 1`)**: single-axis runtime Fisher-LDA detector with linear directional projection removal.
- **BGA2 (`ver = 2`)**: 1–4 OR-gated linear axes, single-pass register residency, hot-reload safe, per-request `token_gate` isolation across continuous batches.
- **BGA3 (`ver = 3`)**:
  - norm-preserving spherical geodesic rotation (`||y'||_2 == ||y||_2`) alongside linear projection, per axis;
  - up to 8 orthogonalized axes in one sidecar;
  - stage masks (`Prefill`, `Think`, `Answer` bits in `token_gate`);
  - cross-layer multi-site / EMA gating (`BGX3`) against single-layer false positives on borderline technical text;
  - built-in read-only `BOP1` overthinking probes (`</think>` logit controller) and optional `BRL1` low-rank residual subspace chunks inside the same `.bga` container.

---

## 8. Related Open-Source Work

Beryl builds on existing steering research rather than replacing it; the difference is mostly where it runs and how it is gated.

| Project | Runtime | Gating and fidelity | Scope |
|---|---|---|---|
| [`IBM/activation-steering`](https://github.com/IBM/activation-steering) (CAST) | PyTorch / HF hooks | conditional activation steering | research library, not fused for serving |
| [`chili-lab/Spherical-Steering`](https://github.com/chili-lab/Spherical-Steering) | PyTorch / HF hooks | norm-preserving geodesic rotation, vMF gate | research reference implementation |
| [`ZJU-REAL/EasySteer`](https://github.com/ZJU-REAL/EasySteer) | patched vLLM fork | persistent in-graph buffers, mostly static `direct` / `erase` | vLLM only, broad research suite |
| [`IBM/vLLM-Hook`](https://github.com/IBM/vLLM-Hook) | vLLM plugin | programmable activation hooks | vLLM-only observability and intervention |
| [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp) `--control-vector` | llama.cpp (GGUF) | unconditional additive vector | always on, GGUF only |
| [`antirez/ds4`](https://github.com/antirez/ds4) | bespoke native engine | unconditional directional projection | one runtime, per-model vectors |
| [`tensorfish/squid5090`](https://github.com/tensorfish/squid5090) | custom single-model kernel | single-axis runtime Fisher-LDA gate | inspiration for gated ablation, one architecture |
| Beryl | vLLM v1, SGLang, llama.cpp, Ollama, mlx-lm, oMLX, CUDA, Metal 4 | 0-ULP gated multi-axis linear / spherical, BGX3 consensus, SVD protected subspaces, cache isolation | portable sidecar format with zero-fork plugins |
