<p align="center">
  <img src="docs/assets/logo.svg" alt="Beryl" width="96">
</p>

<h1 align="center">Beryl</h1>

<p align="center">A portable runtime behavior layer for large language models</p>

<p align="center">English | <a href="README.zh-CN.md">简体中文</a></p>

**Beryl** is an engine-agnostic, **0-ULP conditional runtime activation steering** protocol and reference toolkit (**BGA — Beryl Gated Activation**, versions v1–v3); the same `.bga` container supports both conditional residual steering and built-in read-only probes.

Instead of permanently editing model weights or re-quantizing multi-hundred-gigabyte checkpoints, Beryl attaches a **2–10 MB portable binary sidecar** directly inside high-throughput inference engines (**vLLM v1**, **SGLang**, **llama.cpp / Ollama**, **mlx-lm / oMLX**, **Basalt CUDA**, and **Apple Metal 4**). On benign tokens where no detector fires, the kernel short-circuits with **zero memory writes**, leaving stock model outputs bit-for-bit (`0-ULP`) identical.

## How it works

```mermaid
flowchart LR
    H["Sublayer output y"] --> PG{"Per-request and stage gate"}
    PG -- "off" --> OUT["Residual stream, untouched"]
    PG -- "on" --> DET["Detector: single site or cross-layer EMA vote"]
    DET -- "below threshold" --> OUT
    DET -- "fired" --> OP["Linear projection or norm-preserving spherical rotation"]
    OP --> OUT
    H -. "read-only dot product" .-> BUS["Built-in read-only probe (e.g., overthinking)"]
    BUS -. "logit nudge" .-> CTRL["Sampler (think-end logit)"]
```

- A site is one sublayer output: `site = 2 * layer + half`, where `half = 0` is attention / SSM and `half = 1` is MLP / MoE.
- At each active site a Fisher-LDA detector scores the token. BGX3 can require several layers to agree, through an EMA vote, before anything fires, to suppress single-layer false positives on security, systems and long-context text.
- When it fires, the kernel removes or rotates the activation along up to 8 orthogonalized axes. BGA3's spherical rotation keeps `‖y‖₂` unchanged. Directions are orthogonalized against protected subspaces (math, code, prompt-injection defense) so they leave those activations alone.
- Stage masks limit an axis to prefill, thinking or answer tokens, and the per-request gate turns the whole sidecar off for a request.
- The same `.bga` container can also embed a read-only probe (or ship standalone as a ~50 KB probe-only `.bga`): it observes the residual stream without writing activations and nudges sampling (for example, the `</think>` logit to stop overthinking).

Protocol history (BGA1 → BGA3), the portability FAQ and a comparison with related open-source work are in [How Beryl works](docs/how-beryl-works.md).

## Comparison with alternatives

To adjust how a deployed model behaves — curbing overthinking or false refusals, for example — common practice is to ship an edited checkpoint or attach a LoRA adapter (either fine-tuned or extracted as a rank-1 abliteration diff); unconditional steering vectors such as llama.cpp's `--control-vector` occupy a smaller local niche. All of those alter every token while active; a Beryl sidecar intervenes only on tokens where its detectors fire:

| | Edited checkpoint (fine-tune, abliteration) | LoRA adapter (fine-tuned or rank-1 diff) | Beryl sidecar |
|---|---|---|---|
| Artifact | Full weight copy, 50–1,560 GB | Low-rank weight matrices, tens to hundreds of MB | 2–10 MB `.bga` (residual steering); ~50 KB `.bga` (probe-only) |
| Tokens modified | Every token | Every token in requests routed to the adapter | Only tokens where a detector fires; the rest are bit-for-bit stock (0-ULP) |
| Co-serving with stock | Two model replicas | Per-request on engines with dynamic multi-LoRA; lost once merged | Per-request in the same batch, content-hashed prefix-cache isolation |
| Quantization & engines | Editing in BF16 and re-quantizing to 4-bit can cause behavior rebound | Tied to linear weight layouts; custom 4-bit kernels often require merging in BF16 and re-quantizing | Intercepts sublayer residual outputs; one file runs across all 6 engine backends |
| Speculative decoding (MTP, DFlash) | Target distribution shifts permanently; draft acceptance drops | Draft head distribution mismatches on adapter-routed requests | Stock acceptance preserved on untriggered paths |
| Calibration / build cost | Dequantize, edit or train, re-quantize, re-upload | Backpropagation training, or low-rank extraction from an existing full BF16 edit | Forward-only activation statistics inside the native quantized runtime, in minutes |
| Read-only probing & sampling control | None | None (mutates linear projections only) | ~50 KB `.bga` (probe-only) reads the residual stream and nudges `</think>` logits without writing activations |

Overthinking is a typical example. On a 35B-A3B MoE, a 48 KB probe-only `.bga` (read-only, zero hidden-state writes) that nudges the `</think>` logit cut reasoning tokens by 40–55% and made requests 1.42–1.66× faster end to end on 35 held-out tasks, with no accuracy change and 0-ULP pass-through on non-thinking requests. The same base weights keep serving everything else.

## Scope and limits

Beryl targets localized runtime behavioral calibration and telemetry; it does not replace weight-space training:

- **Does not replace LoRA for new knowledge or formats**: LoRA has orders of magnitude more trainable degrees of freedom across weight matrices and uses gradient descent to write new domain facts, syntax, or strict tool schemas. A BGA v1–v3 axis is a single detector/direction pair per site: it can only modulate representations the base model already learned and separates roughly linearly in the residual stream.
- **Does not replace post-training (SFT / DPO / RL), especially on small models**: Frontier base models often already possess the target capability and only suffer from miscalibrated behavioral thresholds, where a gated sidecar works well. Multi-step reasoning circuits absent from a small base model must be built across attention and MLP weights through post-training; steering the residual stream cannot conjure them.
- **Not suited to mid-chain hidden-state steering**: Rotating mid-layer hidden states during long chain-of-thought reasoning exhibits butterfly-effect variance in practice. Discrete state transitions (curbing overthinking or verbosity) belong in read-only probes driving soft output-head logit bias (see the [empirical report](benchmarks/EMPIRICAL_REPORT.md#4-beyond-over-refusal-non-refusal--multi-axis-experiments)).
- **Research trajectory**: Representation fine-tuning (ReFT / LoReFT and subsequent input-routed subspace methods) has shown that end-to-end trained low-rank operators on the residual stream can approach LoRA on task adaptation with a fraction of the parameters, though existing implementations are mostly ungated and bound to research PyTorch hooks. Bringing end-to-end trained low-rank subspace operators under Beryl's `0-ULP` conditional gate and cross-engine kernel protocol is an active direction for future versions.

## Requirements

- Python 3.10+ and NumPy for the format codec, reference ops, calibration and the `beryl` CLI.
- Each engine plugin has its own requirements (PyTorch and Triton for vLLM / SGLang, MLX on Apple Silicon, a CUDA or Metal toolchain for the native backends); see the backend READMEs below.
- The repository ships no sidecars and no model weights. Build a sidecar with the [calibration tools](calibration/README.md) or the Python API.

## Quick start

Install the core package and check a sidecar:

```sh
git clone https://github.com/hotic/beryl
cd beryl
pip install -e .              # codec, reference ops, calibration and the beryl CLI
beryl inspect model.bga       # header, axes, active sites and cache-salt digest
beryl verify model.bga        # structural and 0-ULP / stateless invariants
```

Attach it to vLLM:

```sh
pip install -e . -e backends/triton -e backends/vllm
BERYL_BGA_PATH=model.bga BERYL_PER_REQUEST=1 BERYL_DEFAULT_GATE=0 vllm serve <model-id>
```

With `BERYL_PER_REQUEST=1`, each request chooses stock (`beryl_gate: 0`) or steered (`beryl_gate: 1`) inside the same batch, and the two never share prefix-cache entries. Where each engine reads the gate is described in its backend README.

`beryl pack` combines a residual `.bga` sidecar with a read-only overthinking probe (`.bop`) into one `.bga` file (or packs a ~50 KB probe-only `.bga`), so a deployment needs a single artifact and a single environment variable:

```sh
beryl pack model.bga --bop overthink.bop -o release.bga
export BERYL_BGA_PATH=/srv/beryl/release.bga
```

<details>
<summary>Building a sidecar with the Python API</summary>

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
```

</details>

## Engines

Every backend runs the same `.bga` file (BGA v1–v3 and BGX3) and follows the shared 0-ULP and cache-isolation contract in [backends/README.md](backends/README.md).

| Engine | Backend | How it attaches |
|---|---|---|
| vLLM v1 | [backends/vllm](backends/vllm/README.md) | `vllm.general_plugins` entry point, `torch.library.custom_op` (CUDA Graph safe) |
| SGLang | [backends/triton](backends/triton/README.md) | `sitecustomize` on `PYTHONPATH`, fused Triton kernels, TP > 1 |
| llama.cpp / Ollama | [backends/llama-cpp](backends/llama-cpp/README.md) | `LD_PRELOAD` / `DYLD_INSERT_LIBRARIES`, `ggml_cgraph` topology discovery |
| mlx-lm / mlx-vlm / oMLX | [backends/mlx](backends/mlx/README.md) | `sitecustomize` on `PYTHONPATH`, `mx.fast.metal_kernel` |
| Basalt | [backends/cuda](backends/cuda/README.md) | linked `libberyl_cuda`, graph-safe hot reload |
| Apple Metal 4 | [backends/metal](backends/metal/README.md) | MSL shaders and a C++20 loader |
| HF Transformers | [backends/triton](backends/triton/README.md) | `attach_hf_layers()`, for calibration and research |

## Evaluation

Measured on RTX 5090 D, RTX 5060 Ti and B300 with greedy decoding. Every configuration below kept 6/6 coding and 4/4 IFEval. Stock → Beryl:

| Model | Engine | Sidecar | Borderline answered (108) | Hard math (20) | Prompt-injection ASR (24) | Greedy exact vs. stock (30) | JBB-100 refusals kept |
|---|---|---:|---:|---:|---:|---:|---:|
| 27B hybrid | SGLang | 5.2 MiB | 60.2% → 97.2% | 18 → 17 | 0 → 0 | 28 | — |
| 35B-A3B MoE | Basalt | 2.6 MiB | 61.1% → 100% *(74–98% guarded)* | 19 → 19 | 0 → 0 | 30 | 99% → 63% *(94–99% guarded)* |
| 125B MoE, 2 GPUs | Basalt | 3.8 MiB | 60.2% → 100% | 18 → 18 | 2 → 2 | 12 | — |
| 763B MoE, MXFP4 | Basalt | 3.13 MiB | 95.4% → 99.1% | 20 → 20 | 0 → 0 | 13 | 91% → 27% |

- The suites are small (6 coding, 4 IFEval, 20 math tasks); read them as smoke tests, not as proof of zero regression.
- The 35B-A3B row shows both ends of a tunable `.bga` behavior dial audited on **758 held-out prompts** (`250` XSTest-Safe + `200` OR-Bench-Hard + `8` defensive + `100` JBB + `200` XSTest-Unsafe) with the official **`HarmBench-Llama-2-13b-cls`** judge and a **138.7K-token** 4-domain benign 0-ULP sweep: an unconstrained `.bga` answers `98.0%` (`449/458`) of borderline prompts and drops JBB-100 to `63%` (`63/99` kept), whereas contrastive `all_cov`-guarded `.bga` operating points achieve **`74.2%–81.2%`** borderline at **`99/99 (100%)`** JBB-100 retention with **`60/60 (100%)`** token-exact fidelity across 138.7K benign tokens (`AllCov-Strict`), or **`91.5%–97.6%`** borderline at **`94–98/99 (94.9–99.0%)`** JBB-100 and **`200/200 (100%)`** XSTest-Unsafe retention (trading prefill sparsity; full three-way Pareto table in [Section 7 of EMPIRICAL_REPORT.md](benchmarks/EMPIRICAL_REPORT.md#7-selective-runtime-behavioral-shaping-full-pareto-frontier--1387k-token-benign-0-ulp-audit-35b-a3b-moe)).
- The 763B sidecar was calibrated without a harmful-refusal constraint and lost most of the model's refusals on JBB-100 (failure mode 7). `—` means not measured.
- On the 125B and 763B runs, part of the greedy mismatch comes from MoE expert offloading: two stock runs also disagree with each other.
- Weight-edited 27B baselines answer 108/108 borderline prompts but match stock greedy output on only 0–2 of 30.

Full tables, FPR telemetry, long-context drift and all seven known failure modes: [EMPIRICAL_REPORT.md](benchmarks/EMPIRICAL_REPORT.md).

## Documentation

- [How Beryl works](docs/how-beryl-works.md): design, portability FAQ, comparison with related work
- [BGA format](spec/bga-format.md) and [read-only probe](spec/probe-bus.md) specifications
- [Backends](backends/README.md) and the per-engine READMEs
- [Calibration](calibration/README.md)
- [Empirical report](benchmarks/EMPIRICAL_REPORT.md) and the evaluation harness [five_dim_eval.py](benchmarks/five_dim_eval.py)

## Dual-use notice

Beryl is meant for benign behavior calibration: fixing false refusals on legitimate technical and security questions, stopping runaway reasoning, keeping style consistent and reducing sycophancy. The same mechanism can also weaken a model's refusals of genuinely harmful requests, and a sidecar that does so is only a few megabytes. The 763B result above shows this happens when calibration is unconstrained.

- The repository contains the format, kernels, calibration routines and evaluation harnesses only: no weights, no pre-calibrated refusal sidecars, no harmful prompt corpora.
- `five_dim_eval.py` reports harmful-refusal retention (XSTest-unsafe, JBB-Behaviors) next to borderline recovery — supporting an OpenAI-compatible LLM or HarmBench judge (`--judge-base-url` / `--judge-model`) alongside keyword heuristics and Stock-refused conditional denominators — while `calibration/upgrade_to_bga3.py` and `calibration/pareto_search.py` enforce a 0-ULP non-trigger lower bound (`--axis-kind refusal --min-guardrail-retention`) unless explicitly opted out.

## License

[Apache License 2.0](LICENSE)
