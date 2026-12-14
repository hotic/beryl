# Triton Backend (SGLang / PyTorch / vLLM)

Engine-agnostic fused Triton + PyTorch sidecar for BGA v1 / v2 / v3 with zero-fork SGLang integration:

## Contents

- [`beryl_triton/sidecar.py`](beryl_triton/sidecar.py):
  - Fused Triton kernels (`_bga3_fused_inplace_kernel`, `_bga3_probe_coeffs_kernel`, `_bga3_apply_coeffs_inplace_kernel`) and vectorized PyTorch fallback supporting up to **8 axes**, **norm-preserving spherical geodesic rotation**, **`ThinkOnly` stage gating**, and **TP > 1 rank-0 coefficient authority broadcast**.
  - Fixed-address `state_buf` and `token_gate_mask` buffers for CUDA Graph pointer invariance.
  - Generic `attach_hf_layers()` helper for HuggingFace decoder stacks.
- [`beryl_triton/sglang_hook.py`](beryl_triton/sglang_hook.py) & [`sitecustomize.py`](sitecustomize.py):
  - Zero-fork SGLang bootstrap via `PYTHONPATH` (`BERYL_BGA_PATH`, `BERYL_PER_REQUEST=1`).
  - Fail-closed ASGI middleware validating single-value `X-Beryl-Gate` + strict integer `beryl_gate` and stripping control keys before Pydantic.
  - Four-way `RadixCache` / `HybridCache` prefix isolation via `cache_salt = "__beryl_gate:{0|1}__"`.
- [`tests/test_triton_bga3.py`](tests/test_triton_bga3.py):
  - Parity against `beryl.ops`, 0-ULP bitwise bypass, 4-axis and 8-axis spherical/linear verification, TP=2 rank-0 sync, and SGLang ASGI/batch contracts.

## Quick Usage with SGLang

```bash
PYTHONPATH=/path/to/beryl/backends/triton:/path/to/beryl/python \
BERYL_BGA_PATH=/path/to/sidecar.bga \
BERYL_PER_REQUEST=1 \
python -m sglang.launch_server --model-path <model>
```
