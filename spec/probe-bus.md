# Beryl Read-Only Probe Bus Specification (`.bop` / `.bep`)

Not every runtime control task belongs in mid-layer residual mutation. Empirical evaluation shows that mutating hidden states to control long-horizon reasoning termination can introduce trajectory variance ("butterfly effect"), whereas **read-only activation probing coupled with soft output-head or router hints** preserves `0-ULP` transformer activations while providing smooth, high-precision control.

Beryl defines two companion read-only probe formats that share the exact same sublayer site indexing (`site = 2 * layer + half`) as `.bga`:

---

## 1. `.bop` — Multi-Site Read-Only Overthinking Probe (`BOP1`)

- **Magic**: `0x31504F42` (`"BOP1"`).
- **Default tap sites**: Attention/SSM outputs only (`half = 0`, up to 16 sites), leaving MoE fused epilogues completely untouched and guaranteeing **0-ULP identical hidden states** across every transformer layer.
- **Per-token score accumulation**:
  For each configured probe $i \in [0, P)$ at site $s_i$:
  $$z_t = \sum_{i=0}^{P-1} \left(\langle y_{t, s_i}, w_i \rangle - \mu_i\right) \cdot \text{inv\_sd}_i$$
  where $\text{inv\_sd}_i = \frac{1}{\sigma_i \cdot P}$ normalizes the sum to a mean z-score across sites.
- **Stateful EMA + streak controller (strictly inside `<think>`)**:
  - Tracks per-request `(think_toks, ema, streak, excess)` isolated by `(session, req_id)`.
  - Advances **only on committed tokens** (`[0, n_keep)` in speculative decoding) so speculative verification with `spec = 8/16` matches `spec = 0` token-for-token.
  - Once `think_toks >= min_think_toks` and `ema > thresh` for `k_consec` consecutive committed tokens, adds a bounded linear ramp bias solely to the `</think>` closing token logit (`bias_init + bias_step * excess`, capped at `max_bias`), then restores logits bit-for-bit after sampling.
  - Outside `<think>`, bias is strictly `0.0` (verified `0-ULP` identical against stock).

---

## 2. `.bep` — Shallow Entropy Routing Probe (`BEP1`)

- **Magic**: `0x31504542` (`"BEP1"`).
- **Purpose**: Predicts low-entropy ("easy / deterministic") tokens from shallow-to-mid sublayer activations (`dot(y, w)`) and emits an advisory per-token `top_k` ceiling for downstream MoE routers.
- **Safety invariant**: High-entropy tokens (`score > thresh`) take the full stock Top-K route with `0-ULP` parity.

---

## 3. Coexistence Contract

A serving instance may mount `.bga` (write channel), `.bop` (read-only sampler controller), and `.bep` (read-only router controller) simultaneously:

1. All three use immutable GPU buffer addresses under CUDA Graph capture (hot-reload updates payloads in-place behind window leases).
2. All per-request state is keyed by `(slot / session, monotonic req_id)` with zero cross-slot leakage in continuous batching.
3. Speculative decoding truncates draft acceptance cleanly at `</think>` boundaries so answer tokens never execute under `GATE_IN_THINK`.
