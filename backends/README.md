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
   Every backend consumes single `.bga` files via `BERYL_BGA_PATH` (or `BERYL_BGA_MAP`) and MUST fail closed if an embedded chunk (such as an unknown future TLV tag or unsupported op code) is not implemented by that backend.

## Supported Backends

- [`common/`](common/include/beryl_common/bga_wire.hpp): Shared header-only C++20 `.bga` binary wire parser, validator, and structured `BOP1`/`BRL1` decoders (`BGA1-3`, `BGX3`, `BOP1`, `BRL1`) reused across CUDA, Metal, and `llama.cpp`.
- [`cuda/`](cuda/README.md): Standalone `libberyl_cuda` static library for source-level C++/CUDA engine integration (FP32 / BF16 / FP16 `BGA1-3/BGX3` 8-axis + embedded `BOP1` read-only probe + CUDA-Graph-safe `BRL1` low-rank executor + 3 GPU parity binaries; also linked by `backends/llama-cpp` for CUDA zero-copy execution).
- [`triton/`](triton/README.md): Fused Triton `BGX3` & `BRL1` sidecar with CUDA-Graph-safe hot reload + zero-fork SGLang hook (wheel `.pth` autoload, `BERYL_BGA_MAP`, standard Llama/Qwen/Gemma/DeepSeek/Mixtral models, bespoke TP layer boundaries, and `</think>` speculative boundary truncation) + unified HuggingFace `attach_hf_model()` (`generate()` lifecycle) & `LowRankRuntime`.
- [`vllm/`](vllm/README.md): Zero-fork out-of-tree `vLLM v1` plugin (`vllm.general_plugins` + `torch.library.custom_op` + `torch.compile` / CUDA Graph + hot reload + `BERYL_BGA_MAP` + `BGA1-3/BGX3`, `BOP1`, continuous-batching `BRL1`, `</think>` speculative truncation, and Prefix-Cache isolation).
- [`trtllm/`](trtllm/README.md): Zero-fork **TensorRT-LLM (PyTorch Backend)** plugin (wheel `.pth` autoload + `torch.library.custom_op` + `PyTorchModelEngine` & `OpenAIServer` ASGI middleware + `BGA1-3/BGX3`, `BOP1`, continuous-batching `BRL1`, KV cache salt, and `PatchContract` drift diagnostics).
- [`metal/`](metal/README.md): Native Apple Silicon Metal (MSL 3.1+) kernels for `BGA1-3/BGX3`, `BOP1`, and `BRL1` (FP32 / FP16 / BF16) + C++20 PIMPL `libberyl_metal_runtime` static library + live Apple GPU parity CMake test suite.
- [`mlx/`](mlx/README.md): Zero-fork Apple Silicon MLX backend (wheel `.pth` autoload, fused `mx.fast.metal_kernel` `BGX3` + `BOP1` + `BRL1`) for **`mlx-lm`**, **`mlx-vlm`**, and **`oMLX`** (multi-model routing, continuous-batching `BOP1` logit nudging & `BRL1` AutoRoute, RAM/SSD Paged Prefix-Cache salt isolation, and fail-closed ASGI/HTTP gating).
- [`llama-cpp/`](llama-cpp/README.md): Zero-fork `LD_PRELOAD` / `DYLD_INSERT_LIBRARIES` & static C++20 backend (POSIX + Windows static) for **`llama.cpp`** (`llama-server`, `llama-cli`, `llama-cpp-python`) and **`Ollama`** (`BGA1-3/BGX3` + `BOP1` + `BRL1`, multi-slot `inp_pos`/`inp_tokens` batch & `<think>` tracking, FP32/BF16/FP16 CUDA zero-copy fast path via `libberyl_cuda` + Host CPU + universal Metal/Vulkan/ROCm 0-ULP fallback).
