# vLLM Backend (Zero-Fork Out-of-Tree Plugin)

`beryl-vllm` integrates Beryl BGA v1–v3 (`BGX3`) into vLLM v1 **without forking or patching a single line of vLLM source code**.

## Architecture

1. **Official `vllm.general_plugins` Entry Point**:
   Declared in [`pyproject.toml`](pyproject.toml) (`beryl = "beryl_vllm:register"`). When `BERYL_BGA_PATH` is unset, `register()` is a complete no-op with zero overhead.
2. **Zero-Graph-Break `torch.library.custom_op`**:
   Dispatches into `beryl_triton`'s fixed-address Triton `BGX3` fused in-place kernel via `torch.ops.beryl.apply_site` (with `register_fake`), remaining fully compatible with `torch.compile` / Inductor and Piecewise / Full CUDA Graphs.
3. **Architecture-Agnostic Layer Discovery (Including Gemma 2/3 Sandwich Norms)**:
   Attaches lightweight post-AllReduce, pre-residual-add hooks to Attention (`site = 2*l`) and MLP/FFN (`site = 2*l + 1`) modules across Llama, Qwen2/3/3.5, Gemma 2/3 (`post_attention_layernorm` / `post_feedforward_layernorm`), DeepSeek, and Mistral/Mixtral models—skipping inactive sites automatically and failing closed on unsupported `PP > 1` or `Sequence Parallelism`.
4. **Exact Per-Token Stage Gating (`IN_PREFILL` / `IN_THINK` / `IN_ANSWER`), `BOP1`, `BRL1`, Hot Reload, `</think>` Speculative Truncation & Prefix-Cache Isolation**:
   Reads `InputBatch` (`num_prompt_tokens`, `num_computed_tokens_cpu`) and `SchedulerOutput` per step to populate `TokenGate` (`ENABLE | IN_PREFILL` for context tokens, `ENABLE | IN_THINK` inside unclosed `<think>` blocks, `ENABLE | IN_ANSWER` for prompt-tail decision & answer decode tokens, `0` for disabled requests), runs graph-safe `maybe_reload()` when `BERYL_BGA_HOT_RELOAD=1`, supports `BERYL_BGA_MAP` multi-model routing, configures continuous-batching `BRL1` AutoRoute & boundary writes, applies mixed-batch `BOP1` `</think>` logit nudging and KMP `</think>` speculative acceptance truncation, and stamps content-hashed `cache_salt` (`__beryl_gate:1:<digest>:tk0__` for `StageMask.ALL` full Prefix-Cache sharing, or `:tk<K>:ph<hash>` for stage-sensitive / `BRL1` artifacts).

## Quick Start

```bash
pip install -e . -e backends/triton -e backends/vllm

# Always-on .bga sidecar (axes, BOP1 probe, and/or BRL1 low-rank adapter)
BERYL_BGA_PATH=/path/to/model.bga vllm serve <model-id>

# Per-request 0/1 toggle with Prefix-Cache isolation and GPU FPR telemetry
BERYL_BGA_PATH=/path/to/model.bga \
BERYL_PER_REQUEST=1 \
BERYL_DEFAULT_GATE=0 \
BERYL_TELEMETRY_SOCK=/tmp/beryl_vllm.sock \
vllm serve <model-id>
```

Toggle per request using the unified Beryl HTTP contract: header `X-Beryl-Gate: 1` (or `0` for strict `0-ULP` Stock) or top-level JSON field `"beryl_gate": 1` (conflicts or legacy `extra_args` / `cache_salt` mixing return `HTTP 400`).
