# vLLM Backend (Zero-Fork Out-of-Tree Plugin)

`beryl-vllm` integrates Beryl BGA v1–v3 (`BGX3`) into vLLM v1 **without forking or patching a single line of vLLM source code**.

## Architecture

1. **Official `vllm.general_plugins` Entry Point**:
   Declared in [`pyproject.toml`](pyproject.toml) (`beryl = "beryl_vllm:register"`). When `BERYL_BGA_PATH` is unset, `register()` is a complete no-op with zero overhead.
2. **Zero-Graph-Break `torch.library.custom_op`**:
   Dispatches into `beryl_triton`'s fixed-address Triton `BGX3` fused in-place kernel via `torch.ops.beryl.apply_site` (with `register_fake`), remaining fully compatible with `torch.compile` / Inductor and Piecewise / Full CUDA Graphs.
3. **Architecture-Agnostic Layer Discovery**:
   Attaches lightweight post-AllReduce, pre-residual-add hooks to Attention (`site = 2*l`) and MLP/FFN (`site = 2*l + 1`) modules across Llama, Qwen2/3/3.5, Gemma, DeepSeek, and Mistral/Mixtral models—skipping inactive sites automatically.
4. **Exact Per-Token Stage Gating & Prefix-Cache Isolation**:
   Reads `InputBatch` (`num_prompt_tokens`, `num_computed_tokens_cpu`) and `SchedulerOutput` per step to populate `TokenGate` (`ENABLE | IN_PREFILL` for context tokens, `ENABLE | IN_ANSWER` for the final decision & decode tokens, `0` for disabled requests) and stamps `cache_salt = "__beryl_gate:{0|1}__"` when `BERYL_PER_REQUEST=1`.

## Quick Start

```bash
pip install -e python -e backends/triton -e backends/vllm

# Always-on BGA3 sidecar
BERYL_BGA_PATH=/path/to/model.bga vllm serve <model-id>

# Per-request 0/1 toggle with Prefix-Cache isolation and GPU FPR telemetry
BERYL_BGA_PATH=/path/to/model.bga \
BERYL_PER_REQUEST=1 \
BERYL_DEFAULT_GATE=0 \
BERYL_TELEMETRY_SOCK=/tmp/beryl_vllm.sock \
vllm serve <model-id>
```

Send `"extra_args": {"beryl_gate": 1}` (or `0` for strict 0-ULP Stock) on a per-request basis.
