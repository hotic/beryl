# TensorRT-LLM (PyTorch Backend) Zero-Fork Integration

`beryl-trtllm` integrates Beryl `.bga` sidecars (`BGA1-3/BGX3`, `BOP1`, and `BRL1`) into **TensorRT-LLM's PyTorch backend** (`tensorrt_llm._torch`) without forking or modifying TensorRT-LLM source code.

## Architecture

1. **Zero-Overhead `.pth` Wheel Autoload & Fail-Closed Startup Blocking**:
   Installing `beryl-trtllm` places `beryl_trtllm_autoload.pth` directly in `site-packages`. When none of `BERYL_BGA_PATH`, `BERYL_BGA_MAP`, `BERYL_PER_REQUEST`, or `BERYL_MODE=per_request` is active, the `.pth` line short-circuits without importing `beryl_trtllm` or `torch` (0 overhead). When configured, it invokes `install_trtllm_hooks_from_pth()`:
   - On valid configuration, registers a lazy `sys.meta_path` finder targeting `tensorrt_llm._torch.pyexecutor.model_engine` (`PyTorchModelEngine`), `tensorrt_llm.serve.openai_server` (`OpenAIServer`, supporting both `self.generator` and `self.llm`), and optional `tensorrt_llm._torch.pyexecutor.py_executor` (`PyExecutor`).
   - On invalid configuration (e.g. `BERYL_PER_REQUEST=1` with missing `BERYL_BGA_PATH`/`BERYL_BGA_MAP` or a corrupt `.bga`), arms a fail-closed `MetaPathFinder` so any subsequent `import tensorrt_llm` aborts startup immediately rather than continuing silently past CPython's `.pth` error handler.
   Every target is validated against a declarative `PatchContract` with structured diagnostics via `get_trtllm_hook_diagnostics()`.
2. **Dedicated Zero-Graph-Break `torch.library.custom_op`**:
   Registers `torch.ops.beryl_trtllm.apply_site` (`mutates_args=("hidden_states",)` + `register_fake`) in its own namespace so `torch.compile`, TensorRT-LLM PyTorch CUDA Graphs, and in-process coexistence with `beryl-vllm` (`torch.ops.beryl.apply_site`) remain strictly isolated.
3. **Architecture-Agnostic Layer Discovery & Fail-Closed Parallelism Checks**:
   `discover_trtllm_decoder_layers` and `attach_beryl_to_trtllm_model` attach Attention (`site = 2*l`) and MLP/MoE (`site = 2*l + 1`) hooks across Llama, Qwen2, Qwen3, DeepSeek V2/V3, Gemma 2/3 (sandwich `post_attention_layernorm` / `post_feedforward_layernorm`), Mistral, and Mixtral. Unsupported modes (`PP > 1`, Sequence Parallelism, Context Parallelism, Attention DP, or `TP > 1` with `reduce_results=False`) fail closed; `TP > 1` uses `rank0_coeff` broadcast synchronization via `tensorrt_llm._torch.distributed` or `torch.distributed`.
4. **Full `BGX3` + `BOP1` + `BRL1` Continuous Batching, Hot-Reload, Top-Level `cache_salt` & Lifecycle Cleanup**:
   Before each `PyTorchModelEngine.forward` step, `beryl-trtllm` invokes `maybe_reload_sidecar()`, populates per-token `TokenGate` bitmasks and `BRL1` AutoRoute row assignments, and applies mixed-batch `BOP1` `</think>` logit nudging (skipping unfinished prefill chunks). Request submission passes composed `cache_salt` through the top-level `generate_async(..., cache_salt=...)` keyword argument (failing closed if upstream lacks `cache_salt` support when KV isolation is required) and wraps async generation outputs so `finish_trtllm_request` runs on completion, error, or cancellation.
5. **Unified Fail-Closed HTTP Gate Middleware**:
   `BerylTRTLLMAsgiMiddleware` attaches to `OpenAIServer.app`, enforces `beryl.http_gate.resolve_http_gate` (`X-Beryl-Gate` header or top-level JSON `beryl_gate`, returning HTTP 400 on conflict or disallowed fields), and delegates post-body `receive()` calls to the real ASGI transport so streaming responses remain intact.

## Quick Start

```bash
pip install -e . -e backends/triton -e backends/trtllm

# Always-on .bga sidecar (single model)
BERYL_BGA_PATH=/path/to/model.bga \
trtllm-serve <model-id> --backend pytorch

# Multi-model routing via BERYL_BGA_MAP + per-request 0/1 HTTP toggle
BERYL_BGA_MAP='Qwen3-8B=/sidecars/qwen3-8b.bga,Llama-3.3-70B=/sidecars/llama-70b.bga' \
BERYL_PER_REQUEST=1 \
BERYL_DEFAULT_GATE=0 \
trtllm-serve <model-id> --backend pytorch
```

When running directly from the monorepo without installing the wheel, prepend `PYTHONPATH=backends/trtllm` to activate via `sitecustomize.py`.

Toggle steering per request with header `X-Beryl-Gate: 1` (or `0` for strict `0-ULP` Stock) or top-level JSON field `"beryl_gate": 1` (conflicts return HTTP 400).
