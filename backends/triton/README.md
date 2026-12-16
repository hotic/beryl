# Triton Backend (SGLang / PyTorch / vLLM)

Engine-agnostic fused Triton + PyTorch sidecar for BGA v1 / v2 / v3 (`BGX3`) with zero-fork SGLang integration.

## Contents

- [`beryl_triton/kernels.py`](beryl_triton/kernels.py):
  - Fused Triton JIT kernels (`_bga3_fused_inplace_kernel`, `_bga3_probe_coeffs_kernel`, `_bga3_apply_coeffs_inplace_kernel`) and vectorized PyTorch spherical math helpers.
- [`beryl_triton/sidecar.py`](beryl_triton/sidecar.py):
  - `BGATable`, `load_bga_tensor`, and `BGARuntimeSidecar` supporting up to **8 axes**, **norm-preserving spherical geodesic rotation**, **`BGX3` explicit stage gating & cross-layer consensus**, **TP > 1 rank-0 coefficient authority broadcast**, fixed-address CUDA Graph buffers, and generic HuggingFace `attach_hf_layers()`.
- [`beryl_triton/sglang_protocol.py`](beryl_triton/sglang_protocol.py):
  - Pure-Python (zero-PyTorch) startup validation, fail-closed ASGI middleware (`X-Beryl-Gate` + strict integer `beryl_gate`), `RadixCache` salt codec (`__beryl_gate:{0|1}__`), and batch token-gate expansion.
- [`beryl_triton/sglang_telemetry.py`](beryl_triton/sglang_telemetry.py):
  - Optional Unix-socket telemetry listener and prefill last-token activation capture.
- [`beryl_triton/sglang_hook.py`](beryl_triton/sglang_hook.py) & [`sitecustomize.py`](sitecustomize.py):
  - Zero-fork SGLang bootstrap via `PYTHONPATH` (`BERYL_BGA_PATH`, `BERYL_PER_REQUEST=1`) with declarative upstream symbol contracts (`_PATCH_CONTRACTS`) and structured drift diagnostics (`get_sglang_hook_diagnostics()`).
- [`tests/test_triton_bga3.py`](tests/test_triton_bga3.py):
  - Parity against `beryl.ops`, 0-ULP bitwise bypass, 4-axis and 8-axis spherical/linear verification, TP=2 rank-0 sync, SGLang ASGI/batch contracts, and upstream symbol-drift diagnostics.

## Upstream SGLang Compatibility

- **Verified version range**: `sglang >=0.5.0, <0.6.0` (tested end-to-end on SGLang `0.5.22`).
- Zero-fork hooks inspect `sglang.srt.*` internal modules via declarative `PatchContract` checks. If a newer upstream release renames an internal class or method, Beryl logs an explicit `[beryl-sglang][compat-warning]` with the missing symbol and skips that patch cleanly rather than crashing with an opaque `AttributeError`. Call `beryl_triton.sglang_hook.get_sglang_hook_diagnostics()` to audit active patches and drift warnings at runtime.

## Quick Usage with SGLang

```bash
PYTHONPATH=/path/to/beryl/backends/triton:/path/to/beryl/python \
BERYL_BGA_PATH=/path/to/sidecar.bga \
BERYL_PER_REQUEST=1 \
python -m sglang.launch_server --model-path <model>
```
