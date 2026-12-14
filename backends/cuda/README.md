# CUDA Backend (Planned Extraction)

Target layout for the fused CUDA C++ BGA v1–v3 backend:

- `include/beryl/gated_activation.hpp` — C++20 host interface (`BGASidecar`, window lease RAII, hot-reload gate, multi-GPU replication).
- `src/gated_activation.cu` — Vectorized `float4` register-resident kernels for FP32 and BF16 with PDL overlap, supporting up to 8 axes, linear + spherical geodesic rotation, and per-token stage bitmasks.
- `src/probe_bus.cu` — Read-only `.bop` multi-site EMA controller and `.bep` shallow entropy probe kernels.
- `tests/gated_activation_parity.cpp` — GPU unit tests covering 0-ULP bypass, spherical norm invariance, hot-reload rollback safety, and fail-closed poisoning guards.
