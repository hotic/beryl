# `llama.cpp` & `Ollama` Backend (`libberyl_ggml` + Zero-Fork Preload)

Zero-fork C++20 backend executing full single-format `.bga` containers — **BGA v1 / v2 / v3 (`BGX3`)**, embedded read-only **`BOP1`** overthinking probes, and embedded **`BRL1`** low-rank subspace adapters (`OP_LOWRANK_SILU`, `OP_ORTHO_ROT`, `AutoRoute`) in any combination (BGA-only, BOP1-only, BRL1-only, or 3-in-1) — inside upstream **`llama.cpp`** (`llama-server`, `llama-cli`, `llama-completion`, `llama-cpp-python`) and **`Ollama`**.

## Architecture

1. **Zero-Fork Interposition (`libberyl_llama_preload.so` / `.dylib`) & Cross-Platform Static Integration**:
   - On Linux (`LD_PRELOAD`) and macOS (`DYLD_INSERT_LIBRARIES` via native Mach-O `__DATA,__interpose`), interposes `ggml_backend_sched_graph_compute[_async]` and chains cleanly with any existing `ggml_backend_sched_set_eval_callback`.
   - Resolves `ggml` C API symbols dynamically (`dlsym` on Unix/macOS, `GetModuleHandleA` / `GetProcAddress` on Windows), so a single library works across upstream `llama.cpp` (`libggml-base.so.0.27+`), `Ollama` (`libggml-base.so.0.13+`), and static Windows MSVC/MinGW builds.
   - On Windows (`WIN32`), `CMakeLists.txt` builds `beryl_ggml` static library and `test_beryl_ggml` cleanly while skipping the Unix preload shared library.
   - When `BERYL_BGA_PATH` / `BERYL_BGA_MAP` is unset (or does not match the active model's `(n_layers, n_embd)`), forwards straight to the real scheduler without installing `callback_eval` (0% overhead; CUDA Graphs stay intact).
2. **Universal `ggml_cgraph` Site Topology & Continuous-Batching Discovery**:
   - Maps attention/SSM sublayer outputs (`site = 2*l`) and FFN/MoE sublayer outputs (`site = 2*l + 1`) across **all** `llama.cpp` model families:
     - Explicit names (`attn_post_norm-l` / `ffn_post_norm-l` prioritized for Gemma 2/3 sandwich norms, followed by `attn_out-l`, `attn_output-l`, `linear_attn_out-l`, `ssm_out-l`, `ffn_out-l`, `ffn_moe_out-l`).
     - Automatic residual-add operand resolution via `ffn_inp-l` and `l_out-l` for architectures whose `build_attn()` omits explicit `cb("attn_out")` (e.g., Qwen3, Qwen3-MoE, Gemma3).
     - Excludes speculative/MTP draft nodes (`mtp_attn_out-*`, `mtp_ffn_out-*`) from main transformer layer counts and steering.
   - Discovers `inp_pos`, `inp_tokens`, `out_ids` (with `inp_out_ids` compatibility), and `result_output` / `logits` nodes (including leaf operands) to accurately segment `-np > 1` continuous batches (including 4-plane M-RoPE equal-position vision spans such as `[7, 7, 7]`):
     - Concurrent decode slots (`len == 1, pos > 0`) are tagged `IN_ANSWER` / `IN_THINK` (never misclassified as `IN_PREFILL`).
     - Prefill segments (`len > 1` or fresh `pos == 0`) tag the prefix as `IN_PREFILL`, tail `BERYL_PREFILL_TAIL_TOKENS` (default `1`) as `IN_ANSWER` / `IN_THINK` for BGA/BGX3, and restrict `BRL1` strictly to the single final prompt-boundary token (`row_is_boundary == 1`, never non-boundary prefill body rows even when `BERYL_PREFILL_TAIL_TOKENS > 1`). Empty `out_ids` intermediate prefill chunks emit zero boundaries and zero `BRL1` writes.
     - Slot tracking state is scoped per `ggml_backend_sched*` (zero cross-context leakage). When `inp_tokens` and `BERYL_THINK_END_ID` (or `beryl_llama_set_think_ids`) are present, tracks `<think>` / `</think>` causally per slot across decode steps.
     - **Pure `LD_PRELOAD` Multi-Slot Limitations & Embedder Recommendation**: upstream `ggml_cgraph` does not expose `llama_seq_id` or KV-prefix-hit flags as graph tensors. Under pure `LD_PRELOAD` without explicit metadata, (1) if multiple concurrent slots share the exact same `last_pos` on the next step, Beryl detects the multi-candidate ambiguity and conservatively resets `in_think` / `brl_latched` / `overthink` on those ambiguous slots to prevent cross-request contamination; and (2) a single-token prompt tail after a KV-prefix cache hit (`len == 1, pos > 0`) is indistinguishable from a decode token from `inp_pos` alone. For deterministic `-np > 1` multi-slot tracking and exact prefix-hit prompt boundaries, embedders should pass real per-token metadata via `beryl_llama_set_batch_meta(seq_ids, is_prompt_boundary, is_prefill, n_tokens)` before `graph_compute`.
     - Fails closed at startup if `BERYL_BGA_PATH` / `BERYL_BGA_MAP` points to a corrupt, truncated, or invalid `.bga` file.
3. **Full `.bga` Container Runtime & Three-Tier Device Execution (0-ULP Guaranteed Everywhere)**:
   - **`BOP1` Overthinking Probe**: strictly read-only dot-product accumulation on tap sites (`tensor_get` only on non-host devices, never writes activations); advances per-slot `OverthinkTrackerState` on `result_output` / `logits` and adds soft `</think>` logit bias **only** to the target token when `bias > 0.0f` (`bias == 0.0f` performs zero writes).
   - **`BRL1` Low-Rank Subspace Adapter**: supports `OP_LOWRANK_SILU`, `OP_ORTHO_ROT`, and multi-site `AutoRoute` (latched per slot at prompt boundaries), with FP32 accumulation, unified site order (`BOP1` -> `BGA/BGX3` -> `BRL1`), and per-coordinate zero-delta 0-ULP protection (preserving `-0.0`). On mixed CPU/CUDA or multi-GPU split offload where BRL1 route and write sites do not reside on the same CUDA device, the full BRL1 chain falls back cleanly to host evaluation so `AutoRoute` latches never break.
   - **CUDA Zero-Copy GPU Fast Path** (`-DBERYL_LLAMA_ENABLE_CUDA=ON`): links `libberyl_cuda` and executes FP32 / **FP16** / BF16 `BGX3` and `BRL1` kernels directly on `ggml-cuda` device pointers (including multi-GPU `CUDA0`/`CUDA1` auto-detection via `cudaPointerGetAttributes`, serialized per graph eval against concurrent schedulers) with **0 bytes PCIe transfer**.
   - **Host In-Place Path**: executes FP32 / FP16 / BF16 `BGX3`, `BOP1`, and `BRL1` directly in-place on CPU / unified host buffers with strict 0-ULP zero-write on benign/disabled rows.
   - **Universal Device Fallback (Metal / Vulkan / ROCm / SYCL)**: reads active site tensors via `ggml_backend_tensor_get`, evaluates observations and steering on host, and **skips `ggml_backend_tensor_set` completely whenever `n_modified == 0`** (preserving 0-ULP on GPU; for zero-sync Apple Silicon Metal serving, prefer [`backends/mlx`](../mlx/README.md)).
4. **Multi-Model Routing, Hot Reload & Embedder C API**:
   - Supports `BERYL_BGA_MAP="/path/a.bga,/path/b.bga"` (or `name=/path/a.bga,...`) so `Ollama` and multi-model `llama-server` setups automatically route each GGUF model to the sidecar matching its `(n_layers, n_embd)` geometry.
   - Optional `BERYL_BGA_HOT_RELOAD=1` reloads `.bga` payloads between graph evaluations on mtime/size change.
   - Direct C API exports in [`include/beryl_llama/beryl_ggml.hpp`](include/beryl_llama/beryl_ggml.hpp):
     - `beryl_llama_init_from_env()`, `beryl_llama_load_file(path)`
     - `beryl_llama_set_enabled(on)`, `beryl_llama_is_enabled()`, `beryl_llama_set_in_think(on)`
     - `beryl_llama_set_think_ids(start_id, end_id)`
     - `beryl_llama_set_token_gates(gates, n_tokens)` (inject per-token 0/1 or stage-bitmask isolation; pass `nullptr, 0` to clear)
     - `beryl_llama_set_batch_meta(seq_ids, is_prompt_boundary, is_prefill, n_tokens)` (inject exact `llama_seq_id`, prompt-boundary, and prefill flags; pass `nullptr, nullptr, nullptr, 0` to clear)
     - `beryl_llama_reset_slot(slot)`, `beryl_llama_reset_all_slots()`

## Environment Variables

| Variable | Description |
| --- | --- |
| `BERYL_BGA_PATH` | Path to a single `.bga` sidecar container (BGA / BOP1 / BRL1 / combined). |
| `BERYL_BGA_MAP` | Comma-separated list of `[name=]/path/to/sidecar.bga` for multi-model routing by `(n_layers, n_embd)`. |
| `BERYL_DEFAULT_GATE` | Global enable default (`1`/`0`, default `1`). |
| `BERYL_THINK_START_ID` | Optional `<think>` token ID for automatic per-slot causal `<think>` tracking. |
| `BERYL_THINK_END_ID` | Optional `</think>` token ID enabling `BOP1` logit nudging and automatic `<think>` exit tracking. |
| `BERYL_PREFILL_TAIL_TOKENS` | Number of trailing prefill tokens assigned to decode stage (`IN_ANSWER`/`IN_THINK`, default `1`, range `0..64`). |
| `BERYL_BGA_HOT_RELOAD` | Set `1` to hot-reload modified `.bga` files between graph evaluations. |
| `BERYL_LLAMA_FORCE_CPU_FALLBACK` | Set `1` to bypass the CUDA zero-copy fast path and use universal host/device fallback. |
| `BERYL_TRACE` | Set `1` to log per-graph evaluation diagnostics (`active_sites`, `applied`, `cuda`, `rows_mod`, `bop_bias`). |

## Build

```bash
# CPU / universal backend (Linux, macOS, or Windows static lib)
cmake -S backends/llama-cpp -B build/llama-cpp -DCMAKE_BUILD_TYPE=Release
cmake --build build/llama-cpp -j
ctest --test-dir build/llama-cpp --output-on-failure

# Linux + NVIDIA CUDA zero-copy GPU fast path (links libberyl_cuda)
cmake -S backends/llama-cpp -B build/llama-cpp-cuda -DCMAKE_BUILD_TYPE=Release -DBERYL_LLAMA_ENABLE_CUDA=ON
cmake --build build/llama-cpp-cuda -j
ctest --test-dir build/llama-cpp-cuda --output-on-failure
```

## Quick Start

### 1. Stock `llama-server` / `llama-cli` (Zero-Fork)

```bash
# Linux (CUDA zero-copy or CPU; optional BOP1 </think> token IDs)
LD_PRELOAD=/path/to/build/llama-cpp-cuda/libberyl_llama_preload.so \
BERYL_BGA_PATH=/path/to/model.bga \
BERYL_THINK_START_ID=151667 BERYL_THINK_END_ID=151668 \
llama-server -m /path/to/model.gguf -ngl 99 -np 4 --port 8080

# macOS (Homebrew / self-built llama-server; uses native Mach-O __DATA,__interpose)
DYLD_INSERT_LIBRARIES=/path/to/build/llama-cpp/libberyl_llama_preload.dylib \
BERYL_BGA_PATH=/path/to/model.bga \
llama-server -m /path/to/model.gguf -ngl 99 -np 4 --port 8080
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
