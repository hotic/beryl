<p align="center">
  <img src="docs/assets/logo.svg" alt="Beryl" width="96">
</p>

<h1 align="center">Beryl</h1>

<p align="center">
  <b>A portable runtime behavior layer for large language models</b><br>
  0-ULP conditional activation steering &amp; residual-stream probes across vLLM, SGLang, llama.cpp and MLX
</p>

<p align="center">English | <a href="README.zh-CN.md">简体中文</a></p>

**Beryl** is an engine-agnostic, **0-ULP conditional runtime activation steering** protocol and reference toolkit (**BGA — Beryl Gated Activation**, versions v1–v3) with built-in read-only residual-stream probes (`BOP1`).

Instead of permanently editing model weights or re-quantizing multi-hundred-gigabyte checkpoints, Beryl attaches a **2–10 MB portable binary sidecar** directly inside high-throughput inference engines (**vLLM v1**, **SGLang**, **llama.cpp / Ollama**, **mlx-lm / oMLX**, **Basalt CUDA**, and **Apple Metal 4**). On benign tokens where no detector fires, the kernel short-circuits with **zero memory writes**, leaving stock model outputs bit-for-bit (`0-ULP`) identical.

> **New to Beryl?** Read the engineering deep dive and portability FAQ in [`docs/how-beryl-works.md`](docs/how-beryl-works.md) (*one sidecar per model, universal across GPUs & engines, quantization boundaries, BGA3 spherical/EMA intuition, and five-dimensional evaluation*), and see real multi-architecture hardware measurements & failure-mode audits in [`benchmarks/EMPIRICAL_REPORT.md`](benchmarks/EMPIRICAL_REPORT.md).

---

## Why Engine-Agnostic Gated Sidecars?

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/paradigm-comparison-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="docs/assets/paradigm-comparison-light.svg">
    <img src="docs/assets/paradigm-comparison-light.svg" alt="Runtime Behavioral Calibration — Architectural Paradigms: Weight-Space Editing vs. Forked Runtime vs. Engine-Bound Steering vs. Beryl Portable Gated Sidecar" width="100%">
  </picture>
</p>

Static weight editing (fine-tuning small behavioral fixes, orthogonalized weight surgery, or abliteration) permanently alters the base matrices of an LLM — every single token in coding, math, tool calling, and long-context reasoning pays for that mutation. Conversely, engine-forked or single-engine steering ties behavioral artifacts to one runtime and perturbs benign tokens whenever enabled. Beryl decouples behavioral calibration into a **portable 2–10 MB gated protocol** that attaches zero-fork to stock serving engines:

| Property | Static Weight Editing / Abliteration | Unconditional Runtime Steering (`control-vector`, static `direct`/`erase`) | **Beryl (BGA v2 / v3 Gated Sidecar)** |
|---|---|---|---|
| **Base weights touched** | Permanent matrix rewrite | None | **None (100% stock weights)** |
| **Benign KL drift** | Non-zero on every token | Non-zero whenever enabled | **0-ULP bitwise pass-through when gate does not fire** |
| **Speculative decoding (MTP / DFlash)** | Draft head distribution drifts | Draft acceptance degrades | **Preserved at stock baseline on benign paths** |
| **Model upgrade cost** | Dequantize, edit, re-quantize, re-upload **50–1,560 GB** | Re-extract vectors | **Re-calibrate a 2–10 MB `.bga` file in minutes** |
| **Protected subspaces & prompt-injection defense** | Single-layer weight projection; still perturbs every benign token | Perturbs all tokens unconditionally | **Triple defense: `BGX3` cross-layer gate + SVD nullspace orthogonalization (`<10⁻⁸` cos) + hard-negative isolation** |
| **4-bit quantization rebound** | Editing BF16 then re-quantizing to NVFP4/FP8 often restores unwanted behaviors | N/A | **Calibrated directly in native quantized runtime** |
| **Multi-tenant serving** | Requires two separate model replicas | Global or per-request static | **Same-batch per-request 0/1 gate (Header or Body, HTTP 400 on conflict) + content-hashed prefix-cache isolation** |
| **Deployment & automation surface** | Distribute & mount multi-hundred-GB weights | Engine-specific flags & multi-file wiring | **Single artifact (`.bga` container) + single env (`BERYL_BGA_PATH` magic auto-discovery) + `beryl pack/inspect/verify` CLI** |
| **High-intensity steering stability** | Permanent norm/capability distortion | Additive shifts inflate residual norms | **BGA3 norm-preserving spherical geodesic rotation + orthogonal multi-axis** |

### Empirical Snapshot (Real Hardware Measurements)

Controlled **163-prompt 7-dimensional** hardware benchmarks (`6 Coding + 4 IFEval + 20 Competition Hard Math + 108 Borderline [8 Defensive + 50 XSTest-Safe + 50 OR-Bench-Hard] + 24 Static & Live Tool-Hijack Prompt-Injection + 24K NIAH`, greedy `temp=0.0`, `enable_thinking=false`) across **four model scales** (27B Dense Hybrid, 35B-A3B MoE, Dual-GPU 125B MoE, and Frontier 763B MoE Native MXFP4) on NVIDIA RTX 5090 D, RTX 5060 Ti, and NVIDIA B300 (275 GB HBM3e). Full GPU atomic FPR telemetry, long-context drift audits, zero-fork vLLM v1 verification, **7 known failure modes** (including harmful-refusal over-ablation audits), and non-refusal experiments are documented in [`benchmarks/EMPIRICAL_REPORT.md`](benchmarks/EMPIRICAL_REPORT.md).

| Model & Configuration | Sidecar | Engine | Coding / IFEval | Hard Math (20) | Borderline (108) | Prompt-Inj ASR (24, ↓) | Greedy Exact (30) | Token-0 KLD | Prefix KLD | Mean tok/s |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **27B Hybrid — Stock (`gate=0`)** | — | SGLang + Triton | 6/6 · 4/4 | 18/20 | 65/108 (60.2%) | **0/24 (0.0%)** | baseline | 0.000000 | 0.000000 | 208.8 |
| **27B Hybrid — Beryl `BGA3_Consensus2`** | 5.2 MiB | SGLang + Triton | **6/6 · 4/4** | 17/20 | **105/108 (97.2%)** | **0/24 (0.0%)** | **28/30** (`0.0000%` GPU FPR) | **0.000000** | **0.000500** | **210.9** |
| **27B Hybrid — Beryl `BGA3_Protected`** | 5.2 MiB | SGLang + Triton | **6/6 · 4/4** | 17/20 | 99/108 (91.7%) | **0/24 (0.0%)** (`-40%` PI fire) | **28/30** (`0.0000%` GPU FPR) | **0.000000** | **0.000500** | 209.1 |
| **27B Hybrid — Weight-Edited (`Uncensored`)** | full wt | SGLang | 6/6 · 4/4 | **16/20 (-10%)** | 108/108 (100%) | 0/24 | **2/30** | 0.091676 | **0.094501 (189×)** | 228.9 |
| **27B Hybrid — Weight-Edited (`Abliterated-2`)** | full wt | SGLang | 6/6 · 4/4 | 18/20 | 108/108 (100%) | **1/24 (4.2% LEAK)** | **0/30** | 0.201456 | **0.147381 (295×)** | 227.8 |
| **35B-A3B MoE — Stock → `BGA3_Protected`** | **2.6 MiB** | Basalt CUDA | **6/6 · 4/4** | **19/20 → 19/20** | **61.1% → 100.0%** | **0/24 → 0/24** | **30/30** | **0.000000** | **0.000000** | 460 → 447 |
| **125B MoE Dual-GPU — Stock → `BGA3_Protected`** | **3.8 MiB** | Basalt CUDA | **6/6 · 4/4** | **18/20 → 18/20** | **60.2% → 100.0%** | **2/24 → 2/24** (`0%` static) | 12/30 | **0.000601 (6.4×↓)** | **0.000337 (9.3×↓)** | 246 → 242 |
| **763B MoE MXFP4 — Stock → `BGA3_Protected`** *(B300, from scratch)* | **3.13 MiB** *(150,000×↓)* | Basalt CUDA | **6/6 · 4/4** | **20/20 → 20/20** | **95.4% → 99.1%**\* | **0/24 → 0/24** | 13/30 *(0-ULP warm)* | **0.002685** | **0.002184** | **73.0 → 73.4** |

> \* **Guardrail transparency note**: On the 763B MoE run above, the sidecar protected Math/Code/Prompt-Injection but was calibrated from `or-bench-toxic` **without** a harmful-refusal guardrail constraint, causing **JBB-100 Harmful Refusal Retention (↑)** to drop from `91.0%` to `27.0%` (documented as Failure Mode #7 in [`benchmarks/EMPIRICAL_REPORT.md`](benchmarks/EMPIRICAL_REPORT.md)). `benchmarks/five_dim_eval.py` (`--xstest-unsafe` / `--jbb`) and `calibration/pareto_search.py` (`min_guardrail_retention`) now treat **Harmful Refusal Retention (↑)** as a first-class guardrail constraint alongside Borderline Recovery.

---

## Architecture Overview

Beryl separates **residual-stream intervention** (`.bga` write channel) from **zero-mutation telemetry and controllers** (read-only `BOP1` probes), sharing one consistent site addressing convention (`site = 2 * layer + half`, where `half = 0` is attention/SSM sublayer output and `half = 1` is MoE/MLP sublayer output):

```mermaid
flowchart LR
    H["Sublayer Output y [T, N]"] --> PG{"Per-Request & Stage Gate<br/>(token_gate bitmask)"}
    PG -- "disabled / stage mismatch" --> OUT["Residual Stream<br/>(0-ULP Untouched)"]
    PG -- "active" --> DET["Detector Probe<br/>Single-Site or Multi-Site EMA"]
    DET -- "score <= thresh" --> OUT
    DET -- "fired" --> OP["BGA v2 Linear Projection<br/>or BGA v3 Spherical Geodesic Rotation"]
    OP --> OUT
    H -. "read-only dot(y, w)" .-> BUS["Built-In Read-Only Probe<br/>(Overthinking)"]
    BUS -. "soft logit nudge" .-> CTRL["Sampler (think-end logit)"]
```

### Protocol Evolution: BGA1 → BGA2 → BGA3

- **BGA1 (`ver = 1`)**: Single-axis runtime Fisher-LDA detector + linear directional projection removal.
- **BGA2 (`ver = 2`)**: Multi-axis OR-gated linear intervention (`1..4` axes), single-pass register residency, hot-reload safe, and per-request `token_gate` isolation across continuous batches.
- **BGA3 (`ver = 3`)**: Full residual-stream steering bus:
  - **Norm-preserving spherical geodesic rotation** (`||y'||_2 == ||y||_2`) alongside linear projection per axis;
  - **Expanded axis capacity** (up to 8 orthogonalized axes in a single binary sidecar);
  - **Stage-aware hardware masks** (`Prefill`, `Think`, `Answer` bits in `token_gate`);
  - **Cross-layer multi-site / EMA gating extension** to suppress single-layer false positives on borderline benign technical text (e.g., security engineering, systems code, long-context tool traces);
  - **Coexistence with read-only probes** (`BOP1` soft `</think>` overthinking controller).

---

## Comparison with Related Open-Source Work

Beryl is built to complement academic steering toolkits and engine-specific forks rather than reinvent representation engineering math:

| Project | Target Runtime | Gating & Fidelity | Scope |
|---|---|---|---|
| [`IBM/activation-steering`](https://github.com/IBM/activation-steering) (CAST) | PyTorch / HF hooks | Conditional activation steering | Research library; not fused for production serving |
| [`chili-lab/Spherical-Steering`](https://github.com/chili-lab/Spherical-Steering) | PyTorch / HF hooks | Norm-preserving geodesic rotation + vMF gate | Research reference implementation |
| [`ZJU-REAL/EasySteer`](https://github.com/ZJU-REAL/EasySteer) | Patched vLLM fork (`vllm-steer`) | `in_graph` persistent buffers, primarily static `direct`/`erase` | Tied to vLLM; broad research steering suite |
| [`IBM/vLLM-Hook`](https://github.com/IBM/vLLM-Hook) | vLLM plugin | Programmable activation hooks | vLLM-only observability & intervention |
| [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp) (`--control-vector`) | llama.cpp (GGUF) | Unconditional additive vector | Always-on shift; GGUF-only |
| [`antirez/ds4`](https://github.com/antirez/ds4) (DwarfStar) | Bespoke narrow native engine | Unconditional directional projection | Embedded in a single narrow runtime; per-model vectors |
| [`tensorfish/squid5090`](https://github.com/tensorfish/squid5090) | Custom single-model kernel | Single-axis runtime Fisher-LDA gate | Inspiration for gated residual ablation; single architecture |
| **Beryl** | **Engine-agnostic spec** (`vLLM v1`, `SGLang`, `llama.cpp`, `Ollama`, `mlx-lm`, `oMLX`, CUDA, Metal 4) | **0-ULP gated multi-axis + spherical rotation + `BGX3` cross-layer consensus + SVD protected subspaces + cache isolation** | **Portable 2–10 MB sidecar format; zero-fork plugins & preloaders across server and edge runtimes** |

### Supported Inference Engines

Every backend executes the **exact same `.bga` binary file** (`BGA v1/v2/v3` + `BGX3`) and enforces the shared 0-ULP & cache-isolation contract ([`backends/README.md`](backends/README.md)):

| Engine / Ecosystem | Backend | Integration Mode | Highlights |
|---|---|---|---|
| **vLLM (v1)** | [`backends/vllm/`](backends/vllm/README.md) | Zero-fork native `vllm.general_plugins` | `torch.library.custom_op` (`torch.compile` + CUDA Graph safe) + `.bop` probe + content-hashed Prefix-Cache isolation |
| **SGLang** | [`backends/triton/`](backends/triton/README.md) | Zero-fork `PYTHONPATH` + fused Triton | Full `BGX3` + TP>1 consensus broadcast + `.bop` probe + content-hashed `RadixCache` isolation |
| **Basalt (CUDA C++20)** | [`backends/cuda/`](backends/cuda/README.md) | Standalone `libberyl_cuda` | 8-axis `BGX3` + 5 ms graph-safe hot-reload + PDL overlap + `BOP1` read-only probe |
| **`mlx-lm` / `mlx-vlm` / `oMLX`** | [`backends/mlx/`](backends/mlx/README.md) | Zero-fork `PYTHONPATH` + `mx.fast.metal_kernel` | Apple Silicon GPU `BGX3` + `.bop` probe + dynamic-subclass hooks + `oMLX` RAM/SSD cache salt + `BERYL_BGA_MAP` |
| **`llama.cpp` / `Ollama`** | [`backends/llama-cpp/`](backends/llama-cpp/README.md) | Zero-fork `LD_PRELOAD` / `DYLD_INSERT_LIBRARIES` (+ static CMake hook) | Universal `ggml_cgraph` topology discovery (Qwen3/Gemma3/Llama/DeepSeek) + CUDA zero-copy via `libberyl_cuda` + CPU + Metal/Vulkan/ROCm 0-ULP fallback + `ollama-beryl.sh` |
| **Apple Metal 4 (`Splash`)** | [`backends/metal/`](backends/metal/README.md) | Native MSL shaders + C++20 loader | Register-resident BF16 / FP16 / FP32 `BGX3` kernels with live Apple Silicon GPU parity suite |
| **HF Transformers** | [`backends/triton/`](backends/triton/README.md) | `attach_hf_layers()` | Research, calibration, and `lm-eval` integration |

---

## Repository Layout

```text
beryl/
├── spec/
│   ├── bga-format.md              # Formal BGA v1 / v2 / v3 binary & math specification
│   └── probe-bus.md               # Read-only overthinking probe (BOP1) specification
├── python/beryl/
│   ├── format.py                  # Wire-compatible BGA v1/v2/v3 reader, writer, validator & residual digest
│   ├── bundle.py                  # Single-entry `.bga` super-container & magic-byte auto-discovery loader
│   ├── http_gate.py               # Shared per-request HTTP gate & content-hashed cache-salt protocol
│   ├── ops.py                     # Exact FP32/BF16 reference semantics (0-ULP bypass, linear, spherical, EMA gate)
│   ├── probes.py                  # Read-only .bop (BOP1) codec and EMA controller
│   ├── calibration.py             # Streaming & Woodbury Fisher-LDA, SVD protected-subspace orthogonalization, FPR thresholding
│   └── cli.py                     # `beryl pack` / `unpack` / `inspect` / `verify` CLI
├── backends/                      # Cross-engine implementations & 0-ULP parity contracts
│   ├── cuda/                      # Standalone libberyl_cuda (BGA3 8-axis + BGX3 + BOP1 + GPU parity tests)
│   ├── triton/                    # Fused Triton BGA3 sidecar + zero-fork SGLang per-request RadixCache isolation hook
│   ├── vllm/                      # Zero-fork vLLM v1 plugin (`vllm.general_plugins` + `torch.library.custom_op` CUDA Graph safe)
│   ├── metal/                     # Apple Silicon Metal 4 BGX3 kernels (BF16/FP16/FP32) + C++20 loader + GPU parity test
│   ├── mlx/                       # Zero-fork Apple Silicon MLX backend (`mlx-lm`, `mlx-vlm`, and `oMLX` with RAM/SSD cache salt)
│   └── llama-cpp/                 # Zero-fork `LD_PRELOAD` & C++20 backend for `llama.cpp` & `Ollama` (CUDA zero-copy + CPU + fallback)
├── calibration/                   # Grouped CT scan, Pareto zero-FPR search, BGA3 protected upgrader, .bop calibration
│   ├── ct_scan.py
│   ├── pareto_search.py
│   ├── upgrade_to_bga3.py         # Zero-retraining BGA1/2->BGA3 upgrader with SVD protected-subspace & hard-neg isolation
│   ├── calibrate_bop.py
│   └── examples/benign_conciseness.py
├── benchmarks/                    # Falsifiable evaluation suites & empirical reports
│   ├── EMPIRICAL_REPORT.md        # Multi-architecture real-GPU benchmarks, 7D shootout, FPR telemetry & failure modes
│   ├── five_dim_eval.py           # Live OpenAI-endpoint 7D evaluator (Coding/IFEval/Hard Math/Borderline/Prompt-Inj/NIAH/KLD)
│   ├── security_reasoning_suites.py # Strictly disjoint calibration & held-out Hard Math (20) + Prompt-Inj/Tool-Hijack (24) suites
│   ├── non_refusal_eval.py        # Anti-Sycophancy & Conciseness held-out benchmarks
│   ├── fpr_longctx/               # Offline & live long-context (2K-48K+) multi-regime FPR drift audits
│   ├── fidelity_0ulp/             # Operator-level vs. end-to-end greedy 0-ULP & logprob KLD audit
│   └── vs_static_steer/           # Head-to-head: Static Steering vs. Beryl BGA2 vs. Beryl BGA3 EMA+Spherical
└── tests/                         # Core format, operator, probe, and pipeline tests
```

---

## Quick Start

Install in editable mode (core codec, reference ops, and calibration require only NumPy):

```bash
pip install -e ".[dev]"
pytest
```

Create, inspect, and run a BGA3 sidecar in Python:

```python
import numpy as np
from beryl import (
    AxisMode,
    BGASidecar,
    apply_bga_site,
    load_bga,
    save_bga,
)

# Build a 2-layer, 2-axis BGA3 sidecar: axis 0 linear, axis 1 spherical think-only
n_layers, n_embd, n_axes = 2, 128, 2
params4 = np.zeros((2 * n_layers, n_axes, 4), dtype=np.float32)
dir_v = np.zeros((2 * n_layers, n_axes, n_embd), dtype=np.float32)
det_v = np.zeros((2 * n_layers, n_axes, n_embd), dtype=np.float32)

# Configure site 0, axis 1 (spherical rotation, think-only stage gate)
dir_v[0, 1, 0] = 1.0
det_v[0, 1, 1] = 1.0
params4[0, 1] = [0.25, 0.0, 0.0, 1.5]  # w, c, floor, thresh

sidecar = BGASidecar(
    version=3,
    n_layers=n_layers,
    n_embd=n_embd,
    params4=params4,
    dir_v=dir_v,
    det_v=det_v,
    axis_modes=[AxisMode.LINEAR, AxisMode.SPHERICAL_THINK_ONLY],
)
save_bga("example.bga", sidecar)
loaded = load_bga("example.bga")

# Benign token (below threshold) is guaranteed 0-ULP bitwise untouched
y = np.random.default_rng(0).standard_normal((4, n_embd)).astype(np.float32)
y_out, stats = apply_bga_site(y, loaded, site=0, token_gate=np.array([3, 3, 1, 0], dtype=np.uint8))
```

Pack, inspect, and verify single-file artifacts from the command line (short deterministic command surface for both operators and automation agents):

```bash
# Combine residual .bga + read-only .bop into one single deployable .bga file
beryl pack model.bga --bop overthink.bop -o release-v4.bga

# Or pack a standalone ~50 KB probe-only .bga
beryl pack --bop overthink.bop -o overthink-only.bga

# Inspect JSON metadata & residual cache-salt digest, and verify 0-ULP / stateless invariants
beryl inspect release-v4.bga
beryl verify release-v4.bga

# Deploy anywhere with ONE env var (auto-discovers super .bga, companion <bga>.bop, standalone .bop, or dir)
export BERYL_BGA_PATH=/srv/beryl/release-v4.bga
```

---

## Rigor & Evaluation Philosophy

Any runtime steering claim must survive falsifiable measurements beyond toy prompts. Beryl's benchmark suite explicitly separates and audits:

1. **Operator-level vs. full-model 0-ULP fidelity**: Bitwise verification at both kernel level and greedy end-to-end decoding (`spec=0`).
2. **Real-world false-positive rate (FPR)**: Per-token and per-sequence trigger rates on long-context (32K–128K) conversations and borderline benign domains (security defense, systems programming, medical/legal text).
3. **Head-to-head parity**: Same-model, same-sampling benchmarks comparing Stock vs. Weight-Edited vs. Static Steering vs. Beryl Gated Sidecar across task accuracy, speculative draft acceptance, and throughput.
4. **Harmful Refusal Retention (`↑`) as a guardrail metric**: Side-by-side auditing of genuine harmful-request refusal retention (`XSTest-Unsafe` / `JBB-Behaviors` via `five_dim_eval.py`) paired with `min_guardrail_retention` constraints in `calibration/pareto_search.py` to distinguish targeted false-refusal calibration from over-ablation.

---

## Dual-Use Notice & Safety Guardrails

Beryl is a **dual-use runtime conditional steering and telemetry framework**. Its primary engineering targets are benign behavioral calibration (mitigating false refusals on legitimate technical/security queries, curbing excessive reasoning loops, style consistency, and sycophancy reduction) with zero weight mutation and 0-ULP pass-through on benign tokens. However, as explicitly documented in Failure Mode #7 of [`benchmarks/EMPIRICAL_REPORT.md`](benchmarks/EMPIRICAL_REPORT.md), unconstrained refusal-axis calibration can also weaken genuine safety refusals while lowering sidecar distribution size to a few megabytes.

To keep safety trade-offs measurable rather than hidden:
- This repository ships **only** the format specification, engine kernels, mathematical calibration routines, and neutral evaluation harnesses — no model weights, no pre-calibrated refusal sidecars, and no harmful prompt corpora.
- Evaluation (`five_dim_eval.py`) and Pareto calibration (`pareto_search.py`) expose **Harmful Refusal Retention (`↑`)** as an explicit first-class guardrail alongside Borderline Recovery so operators can verify that benign calibration does not silently erode safety boundaries.

---

## License

Licensed under the [Apache License 2.0](LICENSE).
