# Triton Backend (SGLang / vLLM / PyTorch)

Target layout for the Triton fused sidecar backend:

- `beryl_triton/kernels.py` — Fused in-place Triton kernels for BGA v1–v3 (`LINEAR`, `SPHERICAL`, stage bitmask, and TP > 1 rank-0 coefficient broadcast to prevent tensor-parallel divergence).
- `beryl_triton/sglang_hook.py` — Continuous-batching hook with fixed-address `token_gate` buffers (CUDA Graph safe) and four-way RadixCache prefix isolation between gated and ungated requests.
- `beryl_triton/vllm_hook.py` — Out-of-tree vLLM integration following fixed-address `in_graph` payload buffers.
- `tests/test_per_request_isolation.py` — Mixed-batch parity and prefix-cache non-interference tests.
