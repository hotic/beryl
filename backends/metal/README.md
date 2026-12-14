# Apple Silicon Metal 4 Backend

Native Metal Shading Language (MSL) kernels and C++20 host loader for BGA v1 / v2 / v3 on Apple Silicon unified memory:

## Contents

- [`include/beryl_metal/bga_abi.h`](include/beryl_metal/bga_abi.h) — Shared 32-byte C++/Metal parameter ABI supporting up to 8 axes, per-axis 2-bit BGA3 mode codes, and per-token gate bitmasks.
- [`shaders/beryl_bga.metal`](shaders/beryl_bga.metal) — SIMD-group (`simd_sum`) kernels:
  - `beryl_bga_apply_2048`: Register-resident fast path (256 threads × 2 `float4` = 2048 hidden dims) with strict **0-ULP zero-write bypass** on benign and gated-off tokens.
  - `beryl_bga_apply_generic`: Arbitrary hidden dimension fallback (`2560`, `3072`, `4096`, `5120`, `7168`).
  - Both support linear projection removal (`BGA1`/`BGA2`), norm-preserving spherical geodesic rotation (`BGA3`), and `ThinkOnly` stage gating.
- [`src/bga_loader.hpp`](src/bga_loader.hpp) / [`src/bga_loader.cpp`](src/bga_loader.cpp) — Engine-agnostic loader producing a single 16-byte-aligned `packed_storage` slab for zero-copy `MTLResourceStorageModeShared` buffer upload.

## Engine Integration Sketch (e.g., Splash / MLX-Metal)

1. Load the `.bga` file once at model initialization via `beryl::metal::load_bga_file(path, n_layers, n_embd)`.
2. Copy `table.packed_storage` into a single `Shared` `MTLBuffer` and bind views at `params4_offset`, `dir_offset`, `det_offset`.
3. Immediately after each attention/SSM sublayer (`site = 2 * layer`) and FFN/MoE sublayer (`site = 2 * layer + 1`), if `table.site_active(site)`, dispatch `beryl_bga_apply_2048` (or `beryl_bga_apply_generic`) with grid `(rows, 1, 1)` and threadgroup `(256, 1, 1)`.
