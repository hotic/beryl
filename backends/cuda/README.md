# Standalone CUDA C++20 Backend (`libberyl_cuda`)

Zero-dependency standalone CUDA static library (`libberyl_cuda`) implementing `BGA1-3`/`BGX3` residual-stream steering, `BOP1` read-only overthinking probes, and `BRL1` low-rank adapters for **source-level integration** into C++/CUDA inference engines (also linked by [`backends/llama-cpp`](../llama-cpp/README.md) for its CUDA zero-copy fast path).

> **Integration model**: `libberyl_cuda` is compiled and statically linked into the host engine at build time. It is not a runtime preload plugin for statically linked prebuilt binaries (upstream prebuilt Basalt releases do not include Beryl hooks; prebuilt Linux and Windows Basalt archives with Beryl integration are published at [hotic/basalt Releases](https://github.com/hotic/basalt/releases)).

## Contents

- [`include/beryl/gated_activation.hpp`](include/beryl/gated_activation.hpp) & [`src/gated_activation.cu`](src/gated_activation.cu):
  - Vectorized `float4` register-resident kernels (`FP32`, `BF16`, and `FP16`, both in-place and fused BF16 residual-add epilogues) with Hopper/Blackwell PDL overlap (`griddepcontrol`).
  - Supports **up to 8 axes** (`kBgaMaxAxes = 8`) with per-axis 2-bit BGA3 mode codes (`Linear`, `Spherical`, `LinearThinkOnly`, `SphericalThinkOnly`) packed across bits `16..31` of the device state word.
  - Strict **0-ULP zero-write bypass** on benign or gated-off tokens.
  - Graph-safe transactional hot-reload behind window leases (`BgaWinLease`) with immutable GPU pointers and fail-closed rollback poisoning on partial multi-GPU failures.
- [`include/beryl/lowrank_adapter.hpp`](include/beryl/lowrank_adapter.hpp) & [`src/lowrank_adapter.cu`](src/lowrank_adapter.cu):
  - Embedded `BRL1` low-rank residual subspace operators (`OP_LOWRANK_SILU` and `OP_ORTHO_ROT`) across `FP32`, `BF16`, and `FP16` with device-side `AutoRoute` prompt-boundary latching (`slot_latched`), fixed-address CUDA Graph capture/replay buffers, multi-GPU replication, and strict `0-ULP` bypass/zero-delta preservation.
- [`include/beryl/overthink_probe.hpp`](include/beryl/overthink_probe.hpp) & [`src/overthink_probe.cu`](src/overthink_probe.cu):
  - Read-only multi-site embedded `BOP1` attention-tap z-score probes (`0-ULP` hidden states) + deterministic EMA/streak controller + 0-ULP reversible soft `</think>` logit bias, loaded directly from `.bga` via `BERYL_BGA_PATH`.
- [`include/beryl/think_boundary.hpp`](include/beryl/think_boundary.hpp):
  - Exact KMP prefix matcher for single-token and multi-token `</think>` boundary truncation under speculative decoding.
- `tests/`: Standalone GPU parity binaries (`gated_activation_parity`, `lowrank_adapter_parity`, `overthink_probe_parity`).

## Build & Run GPU Parity Tests

```bash
cmake -S backends/cuda -B build/cuda -DCMAKE_CUDA_ARCHITECTURES=native
cmake --build build/cuda -j
ctest --test-dir build/cuda --output-on-failure
```
