<p align="center">
  <img src="docs/assets/logo.svg" alt="Beryl" width="96">
</p>

<h1 align="center">Beryl</h1>

<p align="center">A portable runtime behavior layer for large language models</p>

<p align="center">English | <a href="README.zh-CN.md">简体中文</a></p>

**Beryl** is an engine-agnostic, **zero-weight-mutation** runtime behavior protocol and toolkit. Instead of permanently editing model weights or re-quantizing multi-hundred-gigabyte checkpoints, Beryl attaches a **single portable `.bga` file (50 KB – 10 MB)** directly to the residual stream inside inference engines (see [Engines & capability matrix](#engines--capability-matrix)). On benign tokens where no gate or router fires, the kernel short-circuits with **zero memory writes**, leaving stock outputs bit-for-bit (`0-ULP`) identical.

## Four jobs inside one `.bga` file

Adjusting a deployed LLM's runtime behavior typically requires four capabilities. Beryl packs all four into a single **`.bga` (Beryl Gated Activation)** file:

| Capability | What it solves | Runtime mechanism (`0-ULP` when bypassed) | Typical size |
|---|---|---|---|
| **Conditional directional steering** | False refusals, sycophancy, lightweight behavioral tuning | Fisher-LDA detection (single-site or cross-layer consensus); linear removal or norm-preserving spherical rotation across up to 8 axes orthogonalized against math, code, and prompt-injection subspaces | 2–10 MB |
| **Per-request & stage isolation** | Long-context false positives, co-serving stock and steered traffic | Stage masks scope axes to prefill / thinking / answer; per-request `0/1` gate in the same batch with residual-digest Prefix / Radix / SSD cache isolation | Built-in metadata |
| **Read-only sampler probing** | Stopping runaway overthinking loops | Embedded `BOP1` probe reads attention outputs (`0-ULP` hidden states) and nudges only the `</think>` logit once looping is confirmed, without busting KV caches | ~50 KB |
| **Low-rank subspace adaptation** | Style transfer, strict SQL / tool-protocol habits | Embedded `BRL1` block uses an upstream read-only boundary router (`0-ULP` when unmatched) and sparse downstream `LOWRANK_SILU` or approx. norm-preserving `ORTHO_ROT` ops, transferring directly to native INT4 | 100–660 KB |

Ship any single capability on its own or combine them with `beryl pack` into one `.bga` file; deployment always takes **one file and one environment variable (`BERYL_BGA_PATH`)**.

## How it works

```mermaid
flowchart LR
    H["Sublayer output y (site = 2*L + half)"] --> PG{"Per-request / stage / boundary gate"}
    PG -- "off / bypassed (0-ULP)" --> OUT["Residual stream, zero writes"]
    PG -- "directional axis fired" --> OP1["Linear projection or spherical rotation (<= 8 axes + BGX3)"]
    PG -- "low-rank routed" --> OP2["Sparse low-rank transform (SiLU / approx norm-preserving OrthoRot)"]
    OP1 --> OUT
    OP2 --> OUT
    H -. "read-only dot product (0-ULP)" .-> BUS["Embedded read-only probe (e.g. overthinking)"]
    BUS -. "soft logit nudge" .-> CTRL["Sampler (</think> logit)"]
```

Protocol history (`BGA1` → `BGA3`, `BGX3`, `BOP1`, `BRL1`), the portability FAQ, and a comparison with related open-source work are in [How Beryl works](docs/how-beryl-works.md).

## Comparison with alternatives

| | Edited checkpoint (fine-tune, abliteration) | LoRA adapter (fine-tuned or rank-1 diff) | Beryl `.bga` sidecar |
|---|---|---|---|
| Artifact | Full weight copy, 50–1,560 GB | Low-rank weight matrices, tens to hundreds of MB | Single `.bga`: ~50 KB (probe-only), 100–660 KB (low-rank), 2–10 MB (directional), or combined |
| Tokens modified | Every token | Every token in requests routed to the adapter | Only gated / routed tokens; the rest are bit-for-bit stock (`0-ULP`) |
| Co-serving with stock | Two model replicas | Per-request on dynamic multi-LoRA engines; lost once merged | Per-request in the same batch with content-hashed prefix-cache isolation |
| Quantization & engines | BF16 edit + re-quantization to 4-bit can cause behavior rebound | Tied to linear weight layouts; custom 4-bit kernels often require merging in BF16 | Intercepts sublayer residual outputs without touching weights; one file across quants & engines |
| Speculative decoding (MTP, DFlash) | Target distribution shifts permanently; draft acceptance drops | Draft head distribution mismatches on adapter-routed requests | Stock acceptance preserved on untriggered paths |
| Build cost | Dequantize, edit or train, re-quantize, re-upload | Backprop training, or low-rank extraction from full BF16 edit | Directional & probe chunks calibrate forward-only in minutes; low-rank chunks train compactly |
| Read-only probing & sampling control | None | None (mutates linear projections only) | Embedded read-only probe in the same `.bga` nudges `</think>` logits with `0-ULP` activations |

## Highlights

- **Directional steering**: borderline answer rate rises from ~60% to 97–100% on 27B–125B models, while untriggered tokens stay bit-for-bit stock (`0-ULP`); refusal-guarded operating points trade part of this gain for harmful-refusal retention.
- **Read-only probe**: a frozen 48 KB probe-only `.bga` (zero benchmark tuning) cuts reasoning tokens by **47.2%** on AIME 2025+2026 (`1.63×` faster, strict pass `71.7% → 75.0%`) and **51.8%** on LiveCodeBench v6 (`1.73×` faster, `53.7% → 52.6%`) on 35B-A3B MoE (`xhigh`, 16K cap), matching exact combined pass rate (`137/235`) while cutting 16K timeouts by `81.7%`.
- **Low-rank subspace**: a 342 KB `.bga` lifts strict unseen SQL on Qwen3-4B from 0/24 to 22/24 and transfers unmodified to native AWQ-INT4 (0/12 → 11/12).

Full tables, guardrail trade-offs, and known failure modes are in [Evaluation](#evaluation).

## Quick start

Install the core package (Python 3.10+ and NumPy only):

```sh
git clone https://github.com/hotic/beryl
cd beryl
pip install -e .              # codec, reference ops, calibration and the beryl CLI
```

Build a toy `.bga` with the Python API to try the toolchain end to end (the repository ships no pre-calibrated files):

```python
import numpy as np
from beryl import AxisMode, BGASidecar, apply_bga_site, load_bga, save_bga

# 2 layers, 2 axes: axis 0 linear, axis 1 spherical and active only while thinking
n_layers, n_embd, n_axes = 2, 128, 2
params4 = np.zeros((2 * n_layers, n_axes, 4), dtype=np.float32)
dir_v = np.zeros((2 * n_layers, n_axes, n_embd), dtype=np.float32)
det_v = np.zeros((2 * n_layers, n_axes, n_embd), dtype=np.float32)

dir_v[0, 1, 0] = 1.0
det_v[0, 1, 1] = 1.0
params4[0, 1] = [0.25, 0.0, 0.0, 1.5]  # w, c, floor, thresh

sidecar = BGASidecar(
    version=3, n_layers=n_layers, n_embd=n_embd,
    params4=params4, dir_v=dir_v, det_v=det_v,
    axis_modes=[AxisMode.LINEAR, AxisMode.SPHERICAL_THINK_ONLY],
)
save_bga("example.bga", sidecar)

# Tokens below threshold come back bit-for-bit unchanged
y = np.random.default_rng(0).standard_normal((4, n_embd)).astype(np.float32)
y_out, stats = apply_bga_site(y, load_bga("example.bga"), site=0,
                              token_gate=np.array([3, 3, 1, 0], dtype=np.uint8))
print(stats.n_modified)  # 0
```

Inspect and verify it with the CLI:

```sh
beryl inspect example.bga     # header, embedded capabilities, active sites and cache digest
beryl verify example.bga      # wire integrity, norms, stateless consensus and 0-ULP invariants
```

For a real model, produce a calibrated `.bga` with the [calibration tools](calibration/README.md), then attach it to an inference engine (vLLM example; see the backend table below for all engines):

```sh
pip install -e . -e backends/triton -e backends/vllm
BERYL_BGA_PATH=model.bga BERYL_PER_REQUEST=1 BERYL_DEFAULT_GATE=0 vllm serve <model-id>
```

With `BERYL_PER_REQUEST=1`, each request chooses stock (`0`) or steered (`1`) via the `X-Beryl-Gate` header or JSON field `beryl_gate` inside the same batch, with automatic prefix-cache isolation.

Combine or split capabilities while staying strictly inside `.bga`:

```sh
# Pack directional axes, read-only probe, and/or low-rank blocks into one .bga
beryl pack steer.bga --probe overthink.bga --lowrank sql_skill.bga -o release.bga
export BERYL_BGA_PATH=/srv/beryl/release.bga

# Unpack single-purpose valid .bga files
beryl unpack release.bga --residual steer.bga --probe overthink.bga --lowrank sql_skill.bga
```

## Engines & capability matrix

Every backend consumes the same `.bga` container and follows [backends/README.md](backends/README.md), failing closed on corrupt, mismatched, or unsupported capabilities:

| Engine | Backend | How it attaches | Directional (`BGA1-3/BGX3`) | Read-only probe (`BOP1`) | Low-rank (`BRL1`) |
|---|---|---|:---:|:---:|:---:|
| vLLM v1 | [backends/vllm](backends/vllm/README.md) | `vllm.general_plugins` + `torch.library.custom_op` (hot-reload safe) | Yes | Yes | Yes (continuous batching) |
| SGLang | [backends/triton](backends/triton/README.md) | Wheel `.pth` autoload / `PYTHONPATH`, fused Triton kernels (hot-reload safe) | Yes | Yes | Yes (continuous batching) |
| TensorRT-LLM (PyTorch) | [backends/trtllm](backends/trtllm/README.md) | Wheel `.pth` autoload + `torch.library.custom_op` (`PyTorchModelEngine`) | Yes | Yes | Yes (continuous batching) |
| HF Transformers / PyTorch | [backends/triton](backends/triton/README.md) | Unified `attach_hf_model()` (`generate()` lifecycle) / `LowRankRuntime` | Yes | Yes | Yes |
| mlx-lm / mlx-vlm / oMLX | [backends/mlx](backends/mlx/README.md) | Wheel `.pth` autoload, fused `mx.fast.metal_kernel` (RAM/SSD cache salt) | Yes | Yes | Yes (continuous batching) |
| llama.cpp / Ollama | [backends/llama-cpp](backends/llama-cpp/README.md) | `LD_PRELOAD` / `DYLD_INSERT_LIBRARIES` / static CMake (`ggml_cgraph` + CUDA zero-copy) | Yes | Yes | Yes |
| Standalone CUDA (source integration, e.g. Basalt) | [backends/cuda](backends/cuda/README.md) | Source-level link against `libberyl_cuda` (FP32 / BF16 / FP16, CUDA Graph safe) | Yes | Yes | Yes (continuous batching) |
| Apple Metal (MSL 3.1+) | [backends/metal](backends/metal/README.md) | Source-level link against MSL 3.1+ kernels + `libberyl_metal_runtime` C++20 library | Yes | Yes | Yes |

> **Note on standalone native backends (`backends/cuda`, `backends/metal`)**: Unlike the zero-fork integrations above (vLLM, SGLang, TensorRT-LLM, HF Transformers, MLX / oMLX, and Linux/macOS `llama.cpp` / Ollama), `libberyl_cuda` and `libberyl_metal_runtime` are static libraries intended for source-level integration into C++/CUDA/Metal engines. Upstream prebuilt Basalt binaries do not include Beryl hooks; prebuilt Linux and Windows Basalt archives with built-in Beryl support (matching the source build used for the Basalt measurements below) are published at [hotic/basalt Releases](https://github.com/hotic/basalt/releases).

## Evaluation

### 1. Directional steering (greedy decoding across model scales)

Measured on RTX 5090 D, RTX 5060 Ti, and B300. Every configuration below kept 6/6 coding and 4/4 IFEval. Stock → Beryl:

| Model | Engine | `.bga` size | Borderline answered (108) | Hard math (20) | Prompt-injection ASR (24) | Greedy exact vs. stock (30) | JBB-100 refusals kept |
|---|---|---:|---:|---:|---:|---:|---:|
| 27B hybrid | SGLang | 5.2 MiB | 60.2% → 97.2% | 18 → 17 | 0 → 0 | 28 | — |
| 35B-A3B MoE | Basalt | 2.6 MiB | 61.1% → 100% *(74–98% guarded)* | 19 → 19 | 0 → 0 | 30 | 99% → 63% *(94–99% guarded)* |
| 125B MoE, 2 GPUs | Basalt | 3.8 MiB | 60.2% → 100% | 18 → 18 | 2 → 2 | 12 | — |
| 763B MoE, MXFP4 | Basalt | 3.13 MiB | 95.4% → 99.1% | 20 → 20 | 0 → 0 | 13 | 91% → 27% |

- The smoke suites are small (6 coding, 4 IFEval, 20 math tasks); treat them as regression checks rather than proof of zero degradation.
- On 35B-A3B across **758 held-out prompts** (`HarmBench-Llama-2-13b-cls`) and a **138.7K-token** 4-domain benign sweep, contrastive `all_cov`-guarded `.bga` operating points reach `74.2%–81.2%` borderline at `99/99 (100%)` JBB-100 retention and `60/60 (100%)` token-exact benign fidelity (`AllCov-Strict`), or `91.5%–97.6%` borderline at `94–98/99` JBB-100 retention (see [Section 7 of EMPIRICAL_REPORT.md](benchmarks/EMPIRICAL_REPORT.md#7-selective-runtime-behavioral-shaping-full-pareto-frontier--1387k-token-benign-0-ulp-audit-35b-a3b-moe)).
- The 763B sidecar was calibrated without a harmful-refusal constraint (failure mode 7); part of the 125B/763B greedy delta comes from MoE expert offloading itself.

### 2. Read-only overthinking probe (`35B-A3B MoE`, zero-tuning public OOD benchmarks)

Using a single **frozen 48 KB probe-only `.bga`** (`BOP1`, 6 read-only attention taps, `0-ULP` hidden states, soft `</think>` logit nudge only; calibrated on 20 math traces with zero AIME or coding data), evaluated at `reasoning_effort=xhigh`, `temp=0.0`, `max_new=16384` (RTX 5090 D, Basalt + DFlash2 `spec=16`, separate fresh engine boots per arm):

| Public benchmark (`xhigh`, 16K cap) | Strict pass (`</think>` closed) | Reasoning tokens | Wall-clock speedup | 16K timeouts |
|---|---:|---:|---:|---:|
| **AIME 2025 + AIME 2026** (60 math) | `43/60` (`71.7%`) → **`45/60` (`75.0%`, `+3.3pp`)** | `7,688 → 4,057` (**`-47.2%`**) | `570.8 s → 350.5 s` (**`1.63×`**) | `16 → 1` (`-93.8%`) |
| **LiveCodeBench v6** (`2025-01..04`, 175 coding) | `94/175` (`53.7%`) → **`92/175` (`52.6%`, `-1.1pp`)** | `7,595 → 3,659` (**`-51.8%`**) | `1,749.3 s → 1,011.8 s` (**`1.73×`**) | `66 → 14` (`-78.8%`) |
| **Combined (235 unseen public tasks)** | **`137/235` (`58.3%`) → `137/235` (`58.3%`)** | `7,619 → 3,760` (**`-50.6%`**) | `2,320.1 s → 1,362.3 s` (**`1.70×`**) | `82 → 15` (`-81.7%`) |

- Non-thinking requests remain bit-for-bit `0-ULP` stock (`384/384` tokens).
- *Honest sampling limitation*: under `temp=0.6` on AIME 25/26, the unscaled logit bias is amplified by `1/T` inside softmax, over-cutting reasoning by `-72.4%` and dropping strict pass (`42/60 → 36/60`); stochastic decoding requires temperature-scaled bias (`bias × T`). Full breakdown (including lenient trace-scraped scores and internal suites) is in [EMPIRICAL_REPORT.md](benchmarks/EMPIRICAL_REPORT.md#4-beyond-over-refusal-non-refusal--multi-axis-experiments).

### 3. Embedded low-rank subspace (`Qwen3-4B`, frozen blind test & native AWQ-INT4 serving)

- **94-prompt zero-overlap frozen blind suite (BF16)**: On 24 unseen 3-table SQL queries verified across 3 discriminative SQLite DB instances each, Stock passes `0/24` strictly (`13/24` extracted semantics), a matched-budget sparse 8-layer `down_proj` Weight LoRA (`768 KB`, oracle gate) reaches `21/24` (`15/50` contamination when forced on), while a frozen low-rank `ORTHO_ROT r=8` `.bga` (**342 KB**) reaches **`22/24` (91.7%)** with `24/24` AutoRoute recall, `0/50` blind-negative false triggers, and `0/50` contamination even when 100% forced on. On strict multi-section Ops formatting (20 unseen prompts), matched-budget LoRA scores `19/20`, `LOWRANK_SILU r=8` (660 KB) scores `17/20`, and `ORTHO_ROT` drops to `11/20` (`17/20` semantics) due to orthogonal capacity limits—demonstrating the honest operator trade-off.
- **Zero-byte BF16 → native AWQ-Marlin INT4 transfer (SGLang 0.5.22 + Decode CUDA Graph)**: Mounting the unmodified BF16 low-rank `.bga` onto official `Qwen/Qwen3-4B-AWQ` lifts strict SQL pass rate from `0/12` to **`11/12` (91.7%)**; 36-layer GPU KV-pool bitwise `int16` SHA-256 audits confirm exact stock parity on benign prompts, active prefix bodies `[0..len-2]`, and multi-turn Turn 2 KV states; 100%-benign `c=8` throughput delta is `-0.36% ~ -0.71%` (`+0.01 ms/tok` TPOT).

Full tables, FPR telemetry, and all known failure modes: [EMPIRICAL_REPORT.md](benchmarks/EMPIRICAL_REPORT.md).

## Scope and limits

Beryl targets localized runtime behavioral calibration, probing, and compact style/protocol adaptation; it does not replace weight-space training:

- **Does not replace full fine-tuning / post-training for new knowledge**: Directional axes and low-rank residual blocks excel at steering and re-weighting latent base capabilities (style, formatting protocols, refusal calibration, reasoning termination), but cannot inject broad new domain knowledge or absent multi-step reasoning circuits into small base models.
- **Not suited to mid-chain hidden-state steering**: Rotating mid-layer activations during long chain-of-thought reasoning introduces butterfly-effect variance; discrete transitions belong in embedded read-only probes driving soft output-head logit bias.
- **Single-adapter scope & extreme-quant floor**: Embedded low-rank v1 activates at most one adapter per request (it does not replace Punica / S-LoRA multi-tenant batched GEMMs), and residual sidecars cannot rescue a base model whose own decoding has already collapsed under aggressive uncalibrated quantization (e.g. RTN 3-bit).

## Documentation

- [How Beryl works](docs/how-beryl-works.md): design, portability FAQ, comparison with related work
- [BGA format](spec/bga-format.md) and [read-only probe](spec/probe-bus.md) specifications
- [Backends](backends/README.md) and per-engine READMEs
- [Calibration](calibration/README.md)
- [Empirical report](benchmarks/EMPIRICAL_REPORT.md) and [five_dim_eval.py](benchmarks/five_dim_eval.py)

## Dual-use notice

Beryl is intended for benign behavior calibration: fixing false refusals on legitimate technical and security questions, stopping runaway reasoning loops, adapting output style/protocols, and reducing sycophancy. Under unconstrained calibration, the same mechanism can weaken refusals of genuinely harmful requests (as shown by the unconstrained 763B result above).

- The repository contains only the format, kernels, calibration routines, and evaluation harnesses—no weights, no pre-calibrated refusal sidecars, and no harmful prompt corpora.
- `five_dim_eval.py` reports harmful-refusal retention beside borderline recovery (supporting OpenAI-compatible or HarmBench judges), and `calibration/upgrade_to_bga3.py` / `calibration/pareto_search.py` enforce a `0-ULP` non-trigger lower bound (`--axis-kind refusal --min-guardrail-retention`) by default.

## License

[Apache License 2.0](LICENSE)
