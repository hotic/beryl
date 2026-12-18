# Apple Silicon Metal (MSL 3.1+) Native Backend

Standalone Metal Shading Language (`MTLLanguageVersion3_1`, macOS 14+ / M3+ native `bfloat`, plus FP16 & FP32 generic kernels), C++20 `.bga` container loader, and reusable ObjC++ host runtime static library (`libberyl_metal_runtime.a`) for full `.bga` containers (`BGA1-3/BGX3` + `BOP1` + `BRL1`) on Apple Silicon unified memory (for Python/MLX serving, see [`backends/mlx`](../mlx/README.md)).

## Contents

- [`include/beryl_metal/bga_abi.h`](include/beryl_metal/bga_abi.h) — Shared 16-byte-aligned C++/Metal parameter ABIs (`BerylBgaParams`, `BerylBopSiteParams`, `BerylBrlRouteParams`, `BerylBrlBlockParams`) for BGA1-3/BGX3, BOP1, and BRL1.
- [`include/beryl_metal/metal_runtime.hpp`](include/beryl_metal/metal_runtime.hpp) / [`src/metal_runtime.mm`](src/metal_runtime.mm) — Pure C++20 interface + ObjC++ static library (`beryl_metal_runtime`) encapsulating `MTLDevice`, `MTLCommandQueue`, embedded MSL 3.1 pipeline compilation, `MTLResourceStorageModeShared` buffer uploads, `apply_bga`, `observe_bop`, `step_bop_logits`, `configure_brl_batch`, `apply_brl`, and unified `apply_site`.
- [`shaders/beryl_bga.metal`](shaders/beryl_bga.metal) — SIMD-group (`simd_sum` / `simd_max`) MSL 3.1+ kernels:
  - `beryl_bga_apply_2048`, `beryl_bga_apply_generic`, `beryl_bga_apply_f16_generic`, `beryl_bga_apply_f32_generic` — Linear projection removal (`BGA1`/`BGA2`), norm-preserving spherical geodesic rotation (`BGA3`), `BGX3` explicit `StageMask`, and cross-layer consensus with strict 0-ULP bypass.
  - `beryl_bop_observe_{f32,f16,bf16}` — Strictly read-only (`const device T*`) multi-site `BOP1` overthinking probes (guaranteed 0-ULP on activations).
  - `beryl_brl_route_{f32,f16,bf16}` — Read-only `BRL1` `AutoRoute` prompt-boundary scoring and per-slot latch update (`slot_latched[slot]`).
  - `beryl_brl_silu_{f32,f16,bf16}` & `beryl_brl_orthorot_{f32,f16,bf16}` — FP32-accumulated low-rank residual writers with strict 0-ULP bypass on `slot < 0`, `slot_latched[slot] == 0`, `max(|z|/|c|) == 0`, and per-coordinate `delta == 0.0f` (`-0.0` preserved bit-for-bit).
- [`src/bga_loader.hpp`](src/bga_loader.hpp) / [`src/bga_loader.cpp`](src/bga_loader.cpp) — Full `.bga` container loader supporting directional-only, probe-only (`BOP1`), low-rank-only (`BRL1`), and 3-in-1 `.bga` containers with union `active_sites`.
- [`tests/metal_bga3_parity.mm`](tests/metal_bga3_parity.mm) & [`tests/metal_bop_brl_parity.mm`](tests/metal_bop_brl_parity.mm) — Real Apple Silicon Metal GPU parity & `-0.0` 0-ULP canary test suites registered with `ctest`.

## Build & Run GPU Parity Tests (macOS)

```bash
cmake -S backends/metal -B build/metal -DCMAKE_BUILD_TYPE=Release
cmake --build build/metal -j
ctest --test-dir build/metal --output-on-failure
```
