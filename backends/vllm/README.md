# vLLM Backend (Planned Out-of-Tree Plugin)

Planned architecture for integrating Beryl BGA v1–v3 into vLLM without forking core model files:

1. **Fixed-Address `in_graph` Payload Buffers**:
   Allocate persistent device buffers (`state_buf`, `token_gate_mask`, per-site `params4`/`dir_v`/`det_v`) so captured vLLM CUDA Graphs remain invariant across requests and hot-reloads.
2. **Prefix-Cache Isolation**:
   Stamp `cache_salt` (or vLLM block hash extra key) per request gate state (`__beryl_gate:0__` vs. `__beryl_gate:1__`) so gated and ungated requests never share KV blocks.
3. **Kernel Reuse**:
   Dispatches directly into [`backends/triton/beryl_triton/sidecar.py`](../triton/beryl_triton/sidecar.py) (`BGARuntimeSidecar.apply_site`) with rank-0 TP coefficient sync.
