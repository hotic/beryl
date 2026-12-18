// Zero-fork LD_PRELOAD (Linux) / DYLD_INSERT_LIBRARIES (macOS) interposer for llama.cpp, llama-server, and Ollama.
// Intercepts ggml_backend_sched_graph_compute[_async], chains any host eval callback, and attaches
// Beryl BGX3 steering ONLY to active sublayer sites matching the running model's (n_layers, n_embd).

#include "beryl_llama/beryl_ggml.hpp"

#include <cstdio>
#include <dlfcn.h>
#include <mutex>
#include <unordered_map>

namespace {

using EvalCallbackFn = bool (*)(struct ggml_tensor*, bool, void*);
using SetEvalCbFn = void (*)(struct ggml_backend_sched*, EvalCallbackFn, void*);
using GraphComputeFn = int (*)(struct ggml_backend_sched*, struct ggml_cgraph*);

struct HostCbEntry {
    EvalCallbackFn cb = nullptr;
    void* user_data = nullptr;
};

std::mutex g_cb_mu;
std::unordered_map<struct ggml_backend_sched*, HostCbEntry> g_host_cbs;

thread_local bool g_in_interposed_compute = false;
thread_local beryl::llama::RuntimeEngine::ActiveEvalState g_eval_state;

int run_interposed(struct ggml_backend_sched* sched, struct ggml_cgraph* graph,
                   GraphComputeFn real_fn, SetEvalCbFn real_set_cb) {
    if (!real_fn) return -1;
    if (g_in_interposed_compute || !sched || !graph) {
        return real_fn(sched, graph);
    }

    auto& rt = beryl::llama::RuntimeEngine::instance();
    rt.init_from_env();
    if (!rt.has_any_sidecar() || !rt.enabled()) {
        return real_fn(sched, graph);
    }

    if (!real_set_cb) {
        return real_fn(sched, graph);
    }

    g_in_interposed_compute = true;
    int status = 0;
    if (rt.prepare_graph_eval(graph, g_eval_state, sched)) {
        HostCbEntry prev{};
        {
            std::lock_guard<std::mutex> lk(g_cb_mu);
            auto it = g_host_cbs.find(sched);
            if (it != g_host_cbs.end()) prev = it->second;
        }
        g_eval_state.chained_cb = prev.cb;
        g_eval_state.chained_user_data = prev.user_data;

        real_set_cb(sched, &beryl::llama::RuntimeEngine::eval_callback, &g_eval_state);
        status = real_fn(sched, graph);
        real_set_cb(sched, prev.cb, prev.user_data);
        rt.finish_graph_eval(g_eval_state);

        if (g_eval_state.trace) {
            std::fprintf(stderr,
                         "[beryl-llama] graph eval: active_sites=%zu applied=%llu cuda=%llu rows_mod=%llu bop_bias=%llu\n",
                         g_eval_state.active_tensors.size(),
                         static_cast<unsigned long long>(g_eval_state.sites_applied),
                         static_cast<unsigned long long>(g_eval_state.cuda_applied),
                         static_cast<unsigned long long>(g_eval_state.rows_modified),
                         static_cast<unsigned long long>(g_eval_state.bop_biases_applied));
        }
    } else {
        status = real_fn(sched, graph);
    }
    g_in_interposed_compute = false;
    return status;
}

void record_host_cb(struct ggml_backend_sched* sched, EvalCallbackFn callback, void* user_data) {
    if (!sched) return;
    std::lock_guard<std::mutex> lk(g_cb_mu);
    if (callback) {
        g_host_cbs[sched] = HostCbEntry{callback, user_data};
    } else {
        g_host_cbs.erase(sched);
    }
}

} // namespace

#ifdef __APPLE__

// On macOS arm64 dyld4, two-level namespace Mach-O binaries require __DATA,__interpose
// (DYLD_INTERPOSE) rather than DYLD_FORCE_FLAT_NAMESPACE. Inside this dylib, calling the
// original symbol names directly invokes the target libggml-base implementation without recursion.
extern "C" {
void ggml_backend_sched_set_eval_callback(struct ggml_backend_sched* sched,
                                          EvalCallbackFn callback,
                                          void* user_data);
int ggml_backend_sched_graph_compute(struct ggml_backend_sched* sched, struct ggml_cgraph* graph);
int ggml_backend_sched_graph_compute_async(struct ggml_backend_sched* sched, struct ggml_cgraph* graph);
}

namespace {

void beryl_interpose_set_eval_cb(struct ggml_backend_sched* sched,
                                 EvalCallbackFn callback,
                                 void* user_data) {
    record_host_cb(sched, callback, user_data);
    ggml_backend_sched_set_eval_callback(sched, callback, user_data);
}

int beryl_interpose_graph_compute(struct ggml_backend_sched* sched, struct ggml_cgraph* graph) {
    return run_interposed(sched, graph, &ggml_backend_sched_graph_compute,
                          &ggml_backend_sched_set_eval_callback);
}

int beryl_interpose_graph_compute_async(struct ggml_backend_sched* sched, struct ggml_cgraph* graph) {
    return run_interposed(sched, graph, &ggml_backend_sched_graph_compute_async,
                          &ggml_backend_sched_set_eval_callback);
}

struct DyldInterposeEntry {
    const void* replacement;
    const void* replacee;
};

__attribute__((used, section("__DATA,__interpose")))
static const DyldInterposeEntry kBerylInterposeTable[] = {
    {reinterpret_cast<const void*>(&beryl_interpose_set_eval_cb),
     reinterpret_cast<const void*>(&ggml_backend_sched_set_eval_callback)},
    {reinterpret_cast<const void*>(&beryl_interpose_graph_compute),
     reinterpret_cast<const void*>(&ggml_backend_sched_graph_compute)},
    {reinterpret_cast<const void*>(&beryl_interpose_graph_compute_async),
     reinterpret_cast<const void*>(&ggml_backend_sched_graph_compute_async)},
};

} // namespace

#else

namespace {

SetEvalCbFn resolve_real_set_eval_cb() {
    static SetEvalCbFn fn = reinterpret_cast<SetEvalCbFn>(
        dlsym(RTLD_NEXT, "ggml_backend_sched_set_eval_callback"));
    return fn;
}

GraphComputeFn resolve_real_compute() {
    static GraphComputeFn fn = reinterpret_cast<GraphComputeFn>(
        dlsym(RTLD_NEXT, "ggml_backend_sched_graph_compute"));
    return fn;
}

GraphComputeFn resolve_real_compute_async() {
    static GraphComputeFn fn = reinterpret_cast<GraphComputeFn>(
        dlsym(RTLD_NEXT, "ggml_backend_sched_graph_compute_async"));
    return fn;
}

} // namespace

extern "C" {

__attribute__((visibility("default")))
void ggml_backend_sched_set_eval_callback(struct ggml_backend_sched* sched,
                                          EvalCallbackFn callback,
                                          void* user_data) {
    record_host_cb(sched, callback, user_data);
    if (auto real_fn = resolve_real_set_eval_cb()) {
        real_fn(sched, callback, user_data);
    }
}

__attribute__((visibility("default")))
int ggml_backend_sched_graph_compute(struct ggml_backend_sched* sched, struct ggml_cgraph* graph) {
    return run_interposed(sched, graph, resolve_real_compute(), resolve_real_set_eval_cb());
}

__attribute__((visibility("default")))
int ggml_backend_sched_graph_compute_async(struct ggml_backend_sched* sched, struct ggml_cgraph* graph) {
    return run_interposed(sched, graph, resolve_real_compute_async(), resolve_real_set_eval_cb());
}

} // extern "C"

#endif
