# Beryl Engine Backends & Parity Contract

All Beryl execution backends execute the exact same `.bga` binary file and must pass the shared numerical and isolation contract against `beryl.ops` (the golden FP32 reference oracle):

## Mandatory Backend Invariants

1. **0-ULP Benign Pass-Through**:
   When global enable is off, `token_gate[t] & 0x01 == 0`, stage mask rejects, or no detector fires, the kernel MUST NOT load `dir_v` and MUST NOT store to `y` (even lossless `BF16 -> FP32 -> BF16` re-encoding is forbidden).
2. **Numerical Parity**:
   - FP32 path: relative norm preservation error `< 1e-6`, vector parity error `< 1e-6` against `beryl.ops`.
   - BF16 / FP16 path: matches FP32 reference after single round-to-nearest-even cast (`norm_rel < 1e-4`).
3. **CUDA Graph / Command-Buffer Pointer Invariance**:
   All runtime state (`state_word`, `token_gate`, `params4`, `dir_v`, `det_v`) MUST reside in pre-allocated fixed-address buffers. Hot-reloading a `.bga` file updates payloads in place behind a window lease without changing device pointers or breaking captured execution graphs.
4. **Same-Batch Per-Request & Prefix-Cache Isolation**:
   Requests with different `token_gate` settings sharing a continuous batch MUST be isolated in prefix / RadixCache / disk session caches and speculative suffix pools so gated and ungated prefixes never cross-contaminate.
5. **Speculative `</think>` Boundary Truncation**:
   When stage-gated axes (`ThinkOnly` or explicit `StageMask`) or `.bop` controllers are active under speculative decoding, verification MUST truncate acceptance at `</think>` token boundaries so post-thinking answer tokens never execute under `GATE_IN_THINK`.

## Backends

- [`cuda/`](cuda/README.md): Standalone `libberyl_cuda` (BGA3 8-axis + `BOP1` read-only probe + 2 GPU parity binaries).
- [`triton/`](triton/README.md): Triton BGA3 fused sidecar + SGLang per-request RadixCache isolation hook + tests.
- [`metal/`](metal/README.md): Apple Silicon Metal 4 BGA3 register-resident kernels + C++20 host loader.
- [`vllm/`](vllm/README.md): Planned out-of-tree vLLM fixed-address `in_graph` plugin architecture.
