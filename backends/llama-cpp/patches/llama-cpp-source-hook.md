# Optional Static / Source Integration for `llama.cpp` and `Ollama`

When dynamic preloading (`LD_PRELOAD` / `DYLD_INSERT_LIBRARIES`) is unavailable — for example on **Windows**, **macOS Hardened Runtime / notarized `.app` bundles** (such as `Ollama.app`), or statically linked `llama-server` builds — link `libberyl_ggml` directly into `llama.cpp` with a 6-line hook inside `src/llama-context.cpp` (or inside Ollama's `llama/compat/` patch series).

## 1. Link `beryl_ggml` in `llama.cpp` CMake

Add `beryl_ggml` as a subdirectory in `llama.cpp/CMakeLists.txt` (or `ollama/llama/server/CMakeLists.txt`):

```cmake
add_subdirectory(/path/to/beryl/backends/llama-cpp beryl_llama_build)
target_link_libraries(llama PRIVATE beryl_ggml)
```

Pass `-DBERYL_LLAMA_ENABLE_CUDA=ON` on CUDA builds to enable zero-copy GPU execution via `libberyl_cuda`.

## 2. Minimal Source Hook (`src/llama-context.cpp`)

At the graph execution call site inside `llama_context::graph_compute` (`ggml_backend_sched_graph_compute_async(sched.get(), gf)`):

```cpp
#include "beryl_llama/beryl_ggml.hpp"

// Inside llama_context::graph_compute(ggml_cgraph * gf, bool batched):
thread_local beryl::llama::RuntimeEngine::ActiveEvalState beryl_state;
auto & beryl_rt = beryl::llama::RuntimeEngine::instance();
beryl_rt.init_from_env();
const bool beryl_active = beryl_rt.prepare_graph_eval(gf, beryl_state, sched.get());
if (beryl_active) {
    beryl_state.chained_cb = cparams.cb_eval;
    beryl_state.chained_user_data = cparams.cb_eval_user_data;
    ggml_backend_sched_set_eval_callback(sched.get(), &beryl::llama::RuntimeEngine::eval_callback, &beryl_state);
}
const auto status = ggml_backend_sched_graph_compute_async(sched.get(), gf);
if (beryl_active) {
    ggml_backend_sched_set_eval_callback(sched.get(), cparams.cb_eval, cparams.cb_eval_user_data);
    beryl_rt.finish_graph_eval(beryl_state);
}
```

When `BERYL_BGA_PATH` / `BERYL_BGA_MAP` is unset or does not match the loaded GGUF model's `(n_layers, n_embd)`, `beryl_active` is `false`, `cb_eval` remains `nullptr`, and upstream CUDA Graph / Metal command-buffer execution runs at 100% stock speed.
