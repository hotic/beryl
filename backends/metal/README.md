# Apple Silicon Metal (MSL 3.1+) Reference Backend

Standalone Metal Shading Language (`MTLLanguageVersion3_1`, macOS 14+ / M3+ native `bfloat`, plus FP16 & FP32 generic kernels) and C++20 host loader for BGA v1 / v2 / v3 (`BGX3`) on Apple Silicon unified memory (for end-to-end Apple Silicon LLM serving, see [`backends/mlx`](../mlx/README.md)):

## Contents

- [`include/beryl_metal/bga_abi.h`](include/beryl_metal/bga_abi.h) — Shared 32-byte C++/Metal parameter ABI supporting up to 8 axes, per-axis 2-bit BGA3 mode codes, `BGX3` explicit `StageMask`, cross-layer consensus flags, and per-token gate bitmasks.
- [`shaders/beryl_bga.metal`](shaders/beryl_bga.metal) — SIMD-group (`simd_sum`) kernels:
  - `beryl_bga_apply_2048`: Register-resident BF16 fast path (256 threads × 2 `float4` = 2048 hidden dims) with strict **0-ULP zero-write bypass** on benign, gated-off, or consensus-vetoed tokens.
  - `beryl_bga_apply_generic`: Arbitrary hidden dimension BF16 path (`2560`, `3072`, `4096`, `5120`, `7168`).
  - `beryl_bga_apply_f16_generic`: Arbitrary hidden dimension FP16 path (MLX / Apple Silicon half activations).
  - `beryl_bga_apply_f32_generic`: Arbitrary hidden dimension FP32 path (`llama.cpp` Metal intermediate activations & FP32 parity).
  - All four kernels support linear projection removal (`BGA1`/`BGA2`), norm-preserving spherical geodesic rotation (`BGA3`), `BGX3` explicit `StageMask`, and `BGX3` cross-layer consensus voting/z-score aggregation.
- [`src/bga_loader.hpp`](src/bga_loader.hpp) / [`src/bga_loader.cpp`](src/bga_loader.cpp) — Engine-agnostic loader producing a single 16-byte-aligned `packed_storage` slab (including `agg_cfg`) for zero-copy `MTLResourceStorageModeShared` buffer upload.
- [`tests/metal_bga3_parity.mm`](tests/metal_bga3_parity.mm) — Native macOS Metal GPU parity & 0-ULP `-0.0` canary verification suite.

## Build & Run GPU Parity Tests (macOS)

```bash
cmake -S backends/metal -B build/metal -DCMAKE_BUILD_TYPE=Release
cmake --build build/metal -j
ctest --test-dir build/metal --output-on-failure
```
