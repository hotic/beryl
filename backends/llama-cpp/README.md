# `llama.cpp` & `Ollama` Backend (`libberyl_ggml` + Zero-Fork Preload)

Zero-fork C++20 backend executing Beryl **BGA v1 / v2 / v3 (`BGX3`)** sidecars inside upstream **`llama.cpp`** (`llama-server`, `llama-cli`, `llama-completion`, `llama-cpp-python`) and **`Ollama`** (which runs upstream `llama-server` / `libggml-base.so` subprocesses inheriting environment variables).

## Architecture

1. **Zero-Fork Interposition (`libberyl_llama_preload.so` / `.dylib`)**:
   - Interposes `ggml_backend_sched_graph_compute[_async]` and chains cleanly with any existing `ggml_backend_sched_set_eval_callback`.
   - Resolves `ggml` C API symbols dynamically via `dlsym`, so a single compiled library works across both upstream `llama.cpp` (`libggml-base.so.0.27+`) and `Ollama`'s bundled `libggml-base.so.0.13+` with **zero recompilation of `llama.cpp` or `Ollama`**.
   - When `BERYL_BGA_PATH` / `BERYL_BGA_MAP` is unset (or does not match the active model's `(n_layers, n_embd)`), forwards straight to the real scheduler without installing `callback_eval` (0% overhead; CUDA Graphs stay intact).
2. **Universal `ggml_cgraph` Site Topology Discovery**:
   - Maps attention/SSM sublayer outputs (`site = 2*l`) and FFN/MoE sublayer outputs (`site = 2*l + 1`) across **all** `llama.cpp` model families:
     - Explicit names (`attn_post_norm-l` / `ffn_post_norm-l` prioritized for Gemma 2/3 sandwich norms, followed by `attn_out-l`, `attn_output-l`, `linear_attn_out-l`, `ssm_out-l`, `ffn_out-l`, `ffn_moe_out-l`).
     - Automatic residual-add operand resolution via `ffn_inp-l` and `l_out-l` for architectures whose `build_attn()` omits explicit `cb("attn_out")` (e.g., Qwen3, Qwen3-MoE, Gemma3).
     - Excludes speculative/MTP draft nodes (`mtp_attn_out-*`, `mtp_ffn_out-*`) from main transformer layer counts and steering.
     - Fails closed at startup if `BERYL_BGA_PATH` is unreadable, invalid, or embeds `BOP1`/`BRL1` chunks not supported by `libberyl_ggml`.
3. **Three-Tier Device Execution (0-ULP Guaranteed Everywhere)**:
   - **CUDA Zero-Copy GPU Fast Path** (`-DBERYL_LLAMA_ENABLE_CUDA=ON`): links `libberyl_cuda` and executes `BGX3` kernels directly on `ggml-cuda` device pointers (including multi-GPU `CUDA0`/`CUDA1` auto-detection via `cudaPointerGetAttributes`) with **0 bytes PCIe transfer**.
   - **Host In-Place Path**: executes FP32 / FP16 / BF16 `BGX3` directly in-place on CPU / unified host buffers with strict 0-ULP zero-write on benign rows.
   - **Universal Device Fallback (Metal / Vulkan / ROCm / SYCL)**: reads active site tensors via `ggml_backend_tensor_get`, evaluates `BGX3` on host, and **skips `ggml_backend_tensor_set` completely whenever `n_modified == 0`** (preserving 0-ULP on GPU; note that `ggml_backend_tensor_get` incurs a synchronous device-to-host read at each active site—for zero-sync Apple Silicon Metal serving, prefer [`backends/mlx`](../mlx/README.md)).
4. **Multi-Model Routing & Hot Reload**:
   - Supports `BERYL_BGA_MAP="/path/a.bga,/path/b.bga"` (or `name=/path/a.bga,...`) so `Ollama` and multi-model `llama-server` setups automatically route each GGUF model to the sidecar matching its `(n_layers, n_embd)` geometry.
   - Optional `BERYL_BGA_HOT_RELOAD=1` reloads `.bga` payloads between graph evaluations on mtime/size change.

## Build

```bash
# CPU / universal backend (Linux or macOS)
cmake -S backends/llama-cpp -B build/llama-cpp
cmake --build build/llama-cpp -j
ctest --test-dir build/llama-cpp --output-on-failure

# Linux + NVIDIA CUDA zero-copy GPU fast path (links libberyl_cuda)
cmake -S backends/llama-cpp -B build/llama-cpp-cuda -DBERYL_LLAMA_ENABLE_CUDA=ON
cmake --build build/llama-cpp-cuda -j
ctest --test-dir build/llama-cpp-cuda --output-on-failure
```

## Quick Start

### 1. Stock `llama-server` / `llama-cli` (Zero-Fork)

```bash
# Linux (CUDA zero-copy or CPU)
LD_PRELOAD=/path/to/build/llama-cpp-cuda/libberyl_llama_preload.so \
BERYL_BGA_PATH=/path/to/model.bga \
llama-server -m /path/to/model.gguf -ngl 99 --port 8080

# macOS (Homebrew / self-built llama-server; uses native Mach-O __DATA,__interpose)
DYLD_INSERT_LIBRARIES=/path/to/build/llama-cpp/libberyl_llama_preload.dylib \
BERYL_BGA_PATH=/path/to/model.bga \
llama-server -m /path/to/model.gguf -ngl 99 --port 8080
```

### 2. Stock `Ollama` (Zero-Fork on Linux; Source Hook on macOS Hardened Runtime / Windows)

Because `Ollama`'s `SetupLlamaServerCommandEnv` inherits `os.Environ()` into every spawned `llama-server` subprocess:

```bash
# Foreground run
./backends/llama-cpp/scripts/ollama-beryl.sh serve \
  --lib /path/to/build/llama-cpp-cuda/libberyl_llama_preload.so \
  --bga /path/to/model.bga

# Or install persistent Linux systemd drop-in (/etc/systemd/system/ollama.service.d/beryl.conf)
sudo ./backends/llama-cpp/scripts/ollama-beryl.sh install-systemd \
  --lib /path/to/build/llama-cpp-cuda/libberyl_llama_preload.so \
  --map "/sidecars/qwen3-35b.bga,/sidecars/nemotron-74b.bga"
```

For Windows, statically linked binaries, or notarized macOS `Ollama.app` bundles where Hardened Runtime strips `DYLD_INSERT_LIBRARIES`, see [`patches/llama-cpp-source-hook.md`](patches/llama-cpp-source-hook.md) for the 6-line static CMake integration.
