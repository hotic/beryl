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

### 4.4 The Read-Only Probe Bus (`.bop` / `.bep`)
Not every control task should mutate hidden states. Empirically, steering mid-layer activations to stop reasoning loops introduces trajectory variance ("butterfly effect") on long greedy chains.

Instead, Beryl pairs `.bga` with a **read-only probe bus** sharing the exact same site indexing:
- **`.bop` (`BOP1`)**: Taps attention outputs read-only (`0-ULP` hidden states) and applies a bounded, reversible soft logit nudge solely to `</think>` once sustained looping is confirmed.
- **`.bep` (`BEP1`)**: Taps shallow sublayers read-only to predict low-entropy ("easy") tokens and advise MoE routers to shrink Top-K dynamically while leaving high-entropy tokens 100% untouched.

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
| **3. Steering Efficacy & Stability** | Over-refusal recovery rate, reasoning-token compression vs. accuracy, residual norm distortion | High target efficacy with norm distortion `< 1e-5` (FP32) and zero format/repetition collapse |
| **4. Serving & Speculation Efficiency** | Decode `tok/s` (`c=1` and high concurrency), TTFT, MTP/DFlash mean accepted tokens, mixed-batch isolation | `< 1%` latency overhead; preserves stock draft acceptance; zero cross-slot cache leakage |
| **5. Multi-Axis Non-Interference** | Single-axis vs. simultaneous multi-axis + `.bop` coexistence delta | Orthogonalized axes compose without degrading one another |
