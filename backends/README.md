# Beryl Engine Backends & Parity Contract

All Beryl execution backends execute the exact same `.bga` binary file and must pass the shared numerical and isolation contract against `beryl.ops` (the golden FP32 reference oracle):

## Mandatory Backend Invariants

1. **0-ULP Benign Pass-Through**:
   When global enable is off, `token_gate[t] & 0x01 == 0`, stage mask rejects, cross-layer consensus vetoes, or no detector fires, the kernel MUST NOT modify `y` (even lossless `BF16 -> FP32 -> BF16` re-encoding is forbidden).
2. **Numerical Parity**:
   - FP32 path: relative norm preservation error `< 1e-6`, vector parity error `< 1e-6` against `beryl.ops`.
   - BF16 / FP16 path: matches FP32 reference after single round-to-nearest-even cast (`norm_rel < 1e-4`).
3. **CUDA Graph / Command-Buffer Pointer Invariance**:
   All runtime state (`state_word`, `token_gate`, `params4`, `dir_v`, `det_v`) MUST reside in pre-allocated fixed-address buffers. Hot-reloading a `.bga` file updates payloads in place behind a window lease without changing device pointers or breaking captured execution graphs.
4. **Same-Batch Per-Request & Prefix-Cache Isolation**:
   Requests with different `token_gate` settings sharing a continuous batch MUST be isolated in prefix / RadixCache / paged SSD caches and speculative suffix pools so gated and ungated prefixes never cross-contaminate.
5. **Speculative `</think>` Boundary Truncation**:
   When stage-gated axes (`ThinkOnly` or explicit `StageMask`) or embedded `BOP1` controllers are active under speculative decoding, verification MUST truncate acceptance at `</think>` token boundaries so post-thinking answer tokens never execute under `GATE_IN_THINK`.
6. **Fail-Closed Unknown or Unsupported Chunks**:
   Every backend consumes single `.bga` files via `BERYL_BGA_PATH` (or `BERYL_BGA_MAP`) and MUST fail closed if an embedded chunk (such as `BRL1` on native C++/Metal/MLX backends) is not yet implemented by that backend.

## Supported Backends

- [`common/`](common/include/beryl_common/bga_wire.hpp): Shared header-only C++20 `.bga` binary wire parser & validator (`BGA1-3`, `BGX3`, `BOP1`, `BRL1`) reused across CUDA, Metal, and `llama.cpp`.
- [`cuda/`](cuda/README.md): Standalone `libberyl_cuda` (BGA3 / `BGX3` 8-axis + embedded `BOP1` read-only probe + 2 GPU parity binaries).
- [`triton/`](triton/README.md): Fused Triton `BGX3` & `BRL1` sidecar + zero-fork SGLang hook (covering standard Llama/Qwen/Gemma/DeepSeek/Mixtral models & bespoke TP layer boundaries) + HuggingFace `attach_hf_layers()` + `LowRankRuntime` & `BatchLowRankExecutor`.
- [`vllm/`](vllm/README.md): Zero-fork out-of-tree `vLLM v1` plugin (`vllm.general_plugins` + `torch.library.custom_op` + `torch.compile` / CUDA Graph + `BGA1-3/BGX3`, `BOP1`, and continuous-batching `BRL1` + Prefix-Cache isolation).
- [`metal/`](metal/README.md): Standalone Apple Silicon Metal (MSL 3.1+) `BGX3` reference kernels (BF16 / FP16 / FP32) + C++20 host loader + live GPU parity CMake test suite.
- [`mlx/`](mlx/README.md): Zero-fork Apple Silicon MLX backend (`mx.fast.metal_kernel` `BGX3` + `BOP1`) for **`mlx-lm`**, **`mlx-vlm`**, and **`oMLX`** (multi-model routing + RAM/SSD Paged Prefix-Cache salt isolation + fail-closed ASGI/HTTP gating).
- [`llama-cpp/`](llama-cpp/README.md): Zero-fork `LD_PRELOAD` / `DYLD_INSERT_LIBRARIES` & static C++20 backend for **`llama.cpp`** (`llama-server`, `llama-cli`, `llama-cpp-python`) and **`Ollama`** (CUDA zero-copy GPU fast path via `libberyl_cuda` + Host CPU + universal Metal/Vulkan/ROCm 0-ULP host-roundtrip fallback).
