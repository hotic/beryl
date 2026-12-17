# Beryl Read-Only Probe Specification (`BOP1` Chunk inside `.bga`)

Not every runtime control task belongs in mid-layer residual mutation. Empirical evaluation shows that mutating hidden states to control long-horizon reasoning termination can introduce trajectory variance ("butterfly effect"), whereas **read-only activation probing coupled with soft output-head logit bias** preserves `0-ULP` transformer activations while providing smooth, high-precision control.

Beryl embeds read-only overthinking probes as an optional trailing `BOP1` chunk inside `.bga` containers (`BGA_FLAG_HAS_BOP = 0x08`), sharing the exact same sublayer site indexing (`site = 2 * layer + half`). There is no separate standalone file suffix: a probe-only deployment is simply a compact (~50 KB) `.bga` container with `version = 3, n_axes = 0`.

---

## 1. Embedded `BOP1` Chunk Layout

- **Magic**: `0x31504F42` (`"BOP1"`).
- **Supported runtimes**: Basalt CUDA (`libberyl_cuda`), SGLang / Triton (`beryl-triton`), vLLM v1 (`beryl-vllm`), and Apple Silicon MLX / oMLX (`beryl-mlx`).
- **Canonical wire layout** (little-endian):
  - `hdr[8]` (`uint32[8]`, 32 bytes): `{ 0x31504F42, 1, n_layers, n_embd, n_probes, gen, 0, 0 }` (`1 <= n_probes <= 16`).
  - `cfg` (`float32[8]`, 32 bytes): `(ema_alpha, thresh, k_consec, min_think_toks, bias_init, bias_step, max_bias, decay_rate)`.
  - For each probe `i in [0, n_probes)` (interleaved):
    - `spec[i]` (`<2i2f`, 16 bytes): `(int32 layer, int32 half, float32 mu, float32 inv_sd)`.
    - `vec[i]` (`float32[n_embd]`, `n_embd * 4` bytes): unit-normalized probe direction.
- **Default tap sites**: Attention/SSM outputs only (`half = 0`, up to 16 sites), leaving MoE fused epilogues untouched and guaranteeing **0-ULP non-invasive hidden-state reads** for identical input token histories (once a non-zero `</think>` bias changes a sampled token, subsequent token histories naturally diverge from Stock).
- **Per-token score accumulation**:
  For each configured probe $i \in [0, P)$ at site $s_i$:
  $$z_t = \sum_{i=0}^{P-1} \left(\langle y_{t, s_i}, w_i \rangle - \mu_i\right) \cdot \text{inv\_sd}_i$$
  where $\text{inv\_sd}_i = \frac{1}{\sigma_i \cdot P}$ normalizes the sum to a mean z-score across sites.
- **Stateful EMA + streak controller (strictly inside `<think>`)**:
  - Tracks per-request `(think_toks, ema, streak, excess)` isolated by `(session, req_id)`.
  - Advances **only on committed tokens** (`[0, n_keep)` in speculative decoding). Exact greedy parity between `spec = 8/16` and `spec = 0` further requires advancing a speculative temporary controller copy across candidate draft positions during block verification, applying the resulting biased distribution $p_t'$ during verification/rejection sampling, and committing only the accepted prefix state while discarding rejected branches.
  - Once `think_toks >= min_think_toks` and `ema > thresh` for `k_consec` consecutive committed tokens, adds a bounded linear ramp bias solely to the `</think>` closing token logit (`bias_init + bias_step * (excess - 1)`, capped at `max_bias`), leaving all other logits `0-ULP` untouched (backends that restore logits after sampling MUST restore saved original values rather than subtracting bias).
  - Outside `<think>`, bias is strictly `0.0` (`0-ULP` identical against stock for identical histories).

---

## 2. Single-Artifact Contract (`BERYL_BGA_PATH`)

All serving runtimes accept a single `.bga` file via **`BERYL_BGA_PATH`** (or multi-model `BERYL_BGA_MAP`) and fail closed on non-`.bga` files or directory paths:

1. **Combined `.bga` container**: carries directional BGA axes + optional `BGX3` + embedded `BOP1` chunk (packed via `beryl pack steer.bga --probe overthink.bga -o release.bga`).
2. **Probe-only `.bga` container**: `version = 3, n_axes = 0` with `BGA_FLAG_HAS_BOP` (~50 KB), executing pure read-only probing with `0-ULP` hidden states and `residual_digest = None`.

Coexistence invariants:

1. Both residual `.bga` and read-only `BOP1` channels use immutable GPU buffer addresses under CUDA Graph capture (hot-reload updates payloads in-place behind window leases for the same execution profile; changing active site sets or graph topology requires recapturing).
2. All per-request state is keyed by `(slot / session, monotonic req_id)` with zero cross-slot leakage in continuous batching.
3. Speculative decoding truncates draft acceptance cleanly at `</think>` boundaries so answer tokens never execute under `GATE_IN_THINK`.
4. Updating `BOP1` parameters inside a `.bga` file never changes `residual_digest`, preserving existing Prefix / Radix KV caches.
