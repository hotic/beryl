// Zero-fork LD_PRELOAD / DYLD_INSERT_LIBRARIES interposer for llama.cpp, llama-server, and Ollama.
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

int run_interposed(struct ggml_backend_sched* sched, struct ggml_cgraph* graph, GraphComputeFn real_fn) {
    if (!real_fn) return -1;
    if (g_in_interposed_compute || !sched || !graph) {
        return real_fn(sched, graph);
    }

    auto& rt = beryl::llama::RuntimeEngine::instance();
    rt.init_from_env();
    if (!rt.has_any_sidecar() || !rt.enabled()) {
        return real_fn(sched, graph);
    }

    auto real_set_cb = resolve_real_set_eval_cb();
    if (!real_set_cb) {
        return real_fn(sched, graph);
    }

    g_in_interposed_compute = true;
    int status = 0;
    if (rt.prepare_graph_eval(graph, g_eval_state)) {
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

        if (g_eval_state.trace) {
            std::fprintf(stderr,
                         "[beryl-llama] graph eval: active_sites=%zu applied=%llu rows_mod=%llu\n",
                         g_eval_state.active_tensors.size(),
                         static_cast<unsigned long long>(g_eval_state.sites_applied),
                         static_cast<unsigned long long>(g_eval_state.rows_modified));
        }
    } else {
        status = real_fn(sched, graph);
    }
    g_in_interposed_compute = false;
    return status;
}

} // namespace

extern "C" {

__attribute__((visibility("default")))
void ggml_backend_sched_set_eval_callback(struct ggml_backend_sched* sched,
                                          EvalCallbackFn callback,
                                          void* user_data) {
    if (sched) {
        std::lock_guard<std::mutex> lk(g_cb_mu);
        if (callback) {
            g_host_cbs[sched] = HostCbEntry{callback, user_data};
        } else {
            g_host_cbs.erase(sched);
        }
    }
    if (auto real_fn = resolve_real_set_eval_cb()) {
        real_fn(sched, callback, user_data);
    }
}

__attribute__((visibility("default")))
int ggml_backend_sched_graph_compute(struct ggml_backend_sched* sched, struct ggml_cgraph* graph) {
    return run_interposed(sched, graph, resolve_real_compute());
}

__attribute__((visibility("default")))
int ggml_backend_sched_graph_compute_async(struct ggml_backend_sched* sched, struct ggml_cgraph* graph) {
    return run_interposed(sched, graph, resolve_real_compute_async());
}

} // extern "C"
