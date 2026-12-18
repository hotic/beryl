# Apple Silicon MLX Backend (`mlx-lm`, `mlx-vlm`, and `oMLX`)

Zero-fork Apple Silicon MLX backend executing Beryl **BGA v1 / v2 / v3 (`BGX3`)**, embedded read-only **`BOP1`**, and embedded low-rank **`BRL1`** sidecars natively on Apple Silicon GPU via fused `mx.fast.metal_kernel` kernels (with pure `mlx.core` fallback for CPU / verification).

Supports **`mlx-lm`** (`mlx_lm.server`, `mlx_lm.generate`), **`mlx-vlm`** (`mlx_vlm.generate`), and **`oMLX`** (`jundot/omlx`) — including wheel `.pth` zero-config autoload, multi-model routing, continuous-batching `BOP1` logit nudging & `BRL1` AutoRoute, and **RAM/SSD Paged Prefix-Cache isolation** (`~/.omlx/cache`).

## Key Properties

1. **Fused Metal `BGX3` Kernel (`mx.fast.metal_kernel`)**:
   - Supports `bfloat16`, `float16`, and `float32`, up to **8 axes**, linear removal, norm-preserving **spherical geodesic rotation**, explicit **`StageMask` (`PREFILL / THINK / ANSWER`)**, and **cross-layer `BGX3` vote / z-score consensus**.
   - **Strict 0-ULP Bitwise Pass-Through**: benign, gated-off, stage-masked, or consensus-vetoed rows copy raw `T` bits without float32 round-trip (preserving `-0.0` / subnormals). When disabled globally or per-request, the hook returns the original `mx.array` untouched with zero kernel dispatch.
2. **Non-Invasive Dynamic Subclass Hooks**:
   - Attaches to attention (`self_attn`, `linear_attn`, `attn`, `ssm`) and FFN/MoE (`mlp`, `block_sparse_moe`, `moe`, `feed_forward`) sublayers via cached dynamic subclasses so `isinstance()` checks and `model.parameters()` tree keys remain 100% unchanged (fully compatible with `oMLX`'s custom GDN/NAX/MoE patches).
3. **First-Class `oMLX` Multi-Model & Paged SSD Cache Isolation**:
   - Hooks `omlx.utils.model_loading.lm_load_compat` alongside `mlx_lm.load` / `mlx_vlm.load`.
   - Routes multiple concurrent models in `oMLX`'s `EnginePool` via `BERYL_BGA_MAP` (JSON file or `pattern=path.bga,...`), while safely skipping non-matching Embedding / Reranker models by checking `(n_layers, n_embd)` geometry.
   - Wraps `omlx.cache.paged_cache.compute_block_hash` (and `prefix_cache` / `paged_ssd_cache` bindings) to salt every block hash with `__beryl_gate:<0|1>[:<sidecar_sha12>]__`, preventing cross-contamination across RAM and `~/.omlx/cache` SSD blocks.
   - Optional fail-closed ASGI middleware (`BERYL_PER_REQUEST=1`) honoring `X-Beryl-Gate` header or JSON body `beryl_gate` (`0` or `1`).

## Quick Start

```bash
pip install -e . -e backends/mlx

# 1. mlx-lm server (zero-fork, auto-activated via installed .pth hook)
BERYL_BGA_PATH=/path/to/model.bga \
mlx_lm.server --model mlx-community/Qwen3-4B-Instruct-2507-4bit

# 2. oMLX single-model server (BGA3 + BOP1 + BRL1, RAM + SSD prefix cache automatically salted)
BERYL_BGA_PATH=/path/to/model.bga \
omlx serve

# 3. oMLX multi-model server with per-request 0/1 gate
BERYL_BGA_MAP='Qwen3-8B=/sidecars/qwen3-8b.bga,Llama-3.3-70B=/sidecars/llama-70b.bga' \
BERYL_PER_REQUEST=1 \
BERYL_DEFAULT_GATE=0 \
omlx serve
```

## Run Tests (macOS Apple Silicon)

```bash
PYTHONPATH=python:backends/mlx python3 -m unittest discover -s backends/mlx/tests -v
```
