# Standalone CUDA C++20 Backend (`libberyl_cuda`)

Zero-dependency standalone CUDA library implementing the BGA v1 / v2 / v3 residual-stream kernels and the `.bop` / `.bep` read-only probe bus:

## Contents

- [`include/beryl/gated_activation.hpp`](include/beryl/gated_activation.hpp) & [`src/gated_activation.cu`](src/gated_activation.cu):
  - Vectorized `float4` register-resident kernels (`FP32` and `BF16`, both in-place and fused residual-add epilogues) with Hopper/Blackwell PDL overlap (`griddepcontrol`).
  - Supports **up to 8 axes** (`kBgaMaxAxes = 8`) with per-axis 2-bit BGA3 mode codes (`Linear`, `Spherical`, `LinearThinkOnly`, `SphericalThinkOnly`) packed across bits `16..31` of the device state word.
  - Strict **0-ULP zero-write bypass** on benign or gated-off tokens.
  - Graph-safe transactional hot-reload behind window leases (`BgaWinLease`) with immutable GPU pointers and fail-closed rollback poisoning on partial multi-GPU failures.
- [`include/beryl/overthink_probe.hpp`](include/beryl/overthink_probe.hpp) & [`src/overthink_probe.cu`](src/overthink_probe.cu):
  - Read-only multi-site `.bop` (`BOP1`) attention-tap z-score probes (`0-ULP` hidden states) + deterministic EMA/streak controller + 0-ULP reversible soft `</think>` logit bias.
- [`include/beryl/entropy_probe.hpp`](include/beryl/entropy_probe.hpp) & [`src/entropy_probe.cu`](src/entropy_probe.cu):
  - Read-only `.bep` (`BEP1`) shallow entropy probe for dynamic MoE Top-K pruning on low-entropy tokens.
- [`include/beryl/think_boundary.hpp`](include/beryl/think_boundary.hpp):
  - Exact KMP prefix matcher for single-token and multi-token `</think>` boundary truncation under speculative decoding.
- `tests/`: Standalone GPU parity binaries (`gated_activation_parity`, `overthink_probe_parity`, `entropy_probe_parity`).

## Build & Run GPU Parity Tests

```bash
cmake -S backends/cuda -B build/cuda -DCMAKE_CUDA_ARCHITECTURES=native
cmake --build build/cuda -j
ctest --test-dir build/cuda --output-on-failure
```
