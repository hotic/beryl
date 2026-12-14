# Metal Backend (Apple Silicon)

Target layout for the Apple Silicon Metal 4 native backend:

- `shaders/beryl_bga.metal` — SIMD-group reduction kernels (`simd_sum`) keeping sublayer outputs in threadgroup/register memory with 0-ULP write avoidance on benign tokens.
- `src/BerylBga.cpp` — Host loader, buffer binding, and per-request stage gate plumbing for MLX / Metal native inference runtimes.
- `tests/metal_parity.cpp` — Bitwise parity tests against `beryl.ops` across Apple Silicon unified memory dtypes (FP32 / FP16 / BF16).
