# BGA Binary & Mathematical Specification (v1 / v2 / v3)

**BGA (Beryl Gated Activation)** defines a compact, little-endian, engine-agnostic binary format for runtime-gated residual-stream interventions inside transformer inference engines.

The same `.bga` file executes with identical mathematical semantics across CUDA, Triton, Metal, and CPU reference backends.

---

## 1. Site Addressing Convention

A transformer with $L$ layers exposes $S = 2L$ sublayer write sites:

- `site = 2 * l + 0`: Output of layer $l$'s attention / state-space sublayer, immediately before residual addition.
- `site = 2 * l + 1`: Output of layer $l$'s FFN / MoE sublayer, immediately before residual addition.

Each site holds up to $A$ independent steering axes (`1 <= A <= 8`).

---

## 2. Binary Wire Layout

All integers are unsigned 32-bit little-endian (`<I`); all floating-point values are IEEE-754 binary32 (`<f`).

### 2.1 Fixed 32-Byte Header (`uint32_t hdr[8]`)

| Word | Byte Offset | Field | Meaning |
|---:|---:|---|---|
| `hdr[0]` | `0` | `magic` | `0x31414742` (`"BGA1"`). Readers MUST also accept legacy `"BGA2"` (`0x32414742`) and `"BGA3"` (`0x33414742`). Writers default to `"BGA1"` for maximum cross-loader compatibility. |
| `hdr[1]` | `4` | `version` | `1` = BGA1, `2` = BGA2, `3` = BGA3. |
| `hdr[2]` | `8` | `n_layers` | Number of transformer layers $L > 0$. |
| `hdr[3]` | `12` | `n_embd` | Hidden dimension $N > 0$. |
| `hdr[4]` | `16` | `flags` | Bitmask (see Section 2.2). |
| `hdr[5]` | `20` | `gen` | Monotonic generation counter for graph-safe hot-reload detection. |
| `hdr[6]` | `24` | `n_axes` | Ignored (treated as `1`) when `version == 1`. Must satisfy `1 <= n_axes <= 4` for `version == 2`, and `1 <= n_axes <= 8` for `version == 3` (or `0` for tail-only `BGA3` containers when `BGA_FLAG_HAS_BOP` and/or `BGA_FLAG_HAS_BRL` is set). |
| `hdr[7]` | `28` | `axis_modes` | Must be `0` for `version <= 2`. For `version == 3`, packs a 2-bit mode code per axis in bits `[2*a, 2*a + 1]` for `a in [0, 7]` (bits `0..15`), plus optional stage-mask extension flags in bits `16..31`. |

### 2.2 Header Flags (`hdr[4]`)

| Bit | Mask | Name | Meaning |
|---:|---:|---|---|
| `0` | `0x01` | `BGA_FLAG_HAS_DET` | File includes a separate detector tensor `det_v` after `dir_v`. |
| `1` | `0x02` | `BGA_FLAG_GATE_RELU` | When set, clamps excess via `max(val - c, floor)`; when clear, uses unclamped `val - c`. |
| `2` | `0x04` | `BGA_FLAG_HAS_EXT` | Optional BGA3 trailing extension block (`BGX3`) follows `det_v` (Section 2.4). |
| `3` | `0x08` | `BGA_FLAG_HAS_BOP` | Optional tail-appended `BOP1` read-only overthinking probe chunk follows `BGX3` (Section 2.5). |
| `4` | `0x10` | `BGA_FLAG_HAS_BRL` | Optional tail-appended `BRL1` low-rank residual subspace chunk follows `BGX3` / `BOP1` (Section 2.6). |

### 2.3 Core Tensor Payload

Let $S = 2L$, $A = \text{n\_axes}$, and $N = \text{n\_embd}$. All tensors are contiguous C-order `float32`:

1. **`params4`**: shape `[S, A, 4]`, size $S \cdot A \cdot 16$ bytes.
   Each 4-tuple is `(w, c, floor, thresh)`:
   - `w`: steering weight / angular gain (if `w == 0.0`, this `(site, axis)` entry is inactive).
   - `c`: projection baseline / crest offset.
   - `floor`: lower bound inside `max(excess, floor)` (typically `0.0`).
   - `thresh`: detector firing threshold on `dot(y, det_v)`.
2. **`dir_v`**: shape `[S, A, N]`, size $S \cdot A \cdot N \cdot 4$ bytes.
   Unit-normalized steering directions ($\|r_{s,a}\|_2 = 1$ for active entries).
3. **`det_v`** (present iff `flags & BGA_FLAG_HAS_DET`): shape `[S, A, N]`, size $S \cdot A \cdot N \cdot 4$ bytes.
   Detector probe vectors (typically Fisher-LDA discriminants).

### 2.4 Optional BGA3 Extension Block (`BGA_FLAG_HAS_EXT`)

When `version >= 3` and `(flags & BGA_FLAG_HAS_EXT) != 0`, a tagged extension block immediately follows the core payload:

- `ext_magic` (`uint32`): `0x33584742` (`"BGX3"`).
- `ext_version` (`uint32`): `1`.
- `axis_stage_mask` (`uint8[8]`): explicit 3-bit stage allowlist per axis (`bit 0 = Prefill`, `bit 1 = Think`, `bit 2 = Answer`; `0x07` = all stages).
- `n_agg_gates` (`uint32`): number of cross-layer multi-site / EMA gate definitions (`0 <= n_agg_gates <= A`).
- For each aggregator gate:
  - `axis_id` (`uint32`), `n_tap_sites` (`uint32`), `ema_alpha` (`float32`), `agg_thresh` (`float32`), `k_consec` (`uint32`), `decay_rate` (`uint32`).
  - `tap_sites` (`uint32[n_tap_sites]`): upstream sites whose detector projections contribute to the aggregated consensus score.
  - `tap_mu` (`float32[n_tap_sites]`), `tap_inv_sd` (`float32[n_tap_sites]`): per-tap accumulation rule:
    - When `tap_inv_sd[i] > 0`: accumulates normalized z-score $(\langle y_{s_i}, d_{s_i, a} \rangle - \mu_i) \cdot \text{inv\_sd}_i$.
    - When `tap_inv_sd[i] < 0`: **consensus vote mode**, accumulating $+1.0$ iff $\langle y_{s_i}, d_{s_i, a} \rangle > \mu_i$ (allowing clean $K$-of-$M$ cross-layer voting where `agg_thresh = K - 0.5`).
  - **Runtime stateless consensus contract**: Production serving runtimes (CUDA, Triton, vLLM, SGLang, Metal, MLX, llama.cpp) execute stateless intra-forward cross-layer consensus (`ema_alpha == 1.0` and `k_consec == 1`), which resets at the first tap site per token row, accumulates only on tokens satisfying the axis's stage mask, ANDs consensus with the local site detector threshold (`local_fired && acc > agg_thresh`), and preserves exact compatibility with prefix caching, speculative decoding rollback, and CUDA Graphs. Runtime loaders MUST reject stateful `AggGateSpec` (`ema_alpha != 1.0` or `k_consec != 1`) with an explicit error rather than silently ignoring those fields; stateful cross-token EMA remains supported by the offline causal replay oracle (`beryl.ops.apply_bga_sequence`).

Because the extension block is appended after `det_v`, core tensor offsets remain unchanged; however, `BGX3` carries safety- and stage-constraining gates (stage masks and cross-layer consensus), so production loaders that do not understand `BGA_FLAG_HAS_EXT` MUST reject the file rather than silently executing unconstrained core tensors.

### 2.5 Optional Tail-Appended Read-Only Probe Chunk (`BOP1`) & Cache-Salt Digest

Immediately after the `BGX3` block (or after core tensors when `BGA_FLAG_HAS_EXT == 0`), a `.bga` file MAY embed one `BOP1` chunk (`BGA_FLAG_HAS_BOP`). Its `(n_layers, n_embd)` MUST match the enclosing `.bga` header, and the header flag `BGA_FLAG_HAS_BOP` MUST match chunk presence bidirectionally.

- **Probe-only container**: Setting `version = 3, n_axes = 0` with `BGA_FLAG_HAS_BOP` produces a compact (~50 KB) zero-residual `.bga` container with 0 bytes of core tensor payload.
- **Residual-only Prefix-Cache digest & stage-provenance caveat**: Serving engines compute the 12-hex prefix-cache isolation digest (`__beryl_gate:1:<digest>__`, composed with any caller-provided salt as `<user_salt>|__beryl_gate:1:<digest>__`) exclusively over residual-mutating parameters (directional axes and any embedded `BRL1` chunk, excluding `BGA_FLAG_HAS_BOP`). Embedding or tuning read-only `BOP1` parameters NEVER invalidates cached KV prefixes. Note that when stage-dependent masks (`StageMask != ALL`) are active, identical token prefixes computed in different stages (e.g., generated under `ANSWER`/`THINK` vs. re-ingested under `PREFILL` in a later turn) can yield different KV/SSM states; strict multi-turn equivalence requires either `StageMask.ALL` or stage-aware cache provenance.

### 2.6 Optional Tail-Appended Low-Rank Subspace Chunk (`BRL1`)

A `.bga` container MAY also embed one packed little-endian `BRL1` chunk (`BGA_FLAG_HAS_BRL`, magic `0x314C5242` / `"BRL1"`, version `1`) carrying end-to-end trained low-rank residual-stream operators (`OP_LOWRANK_SILU = 0` or baked `OP_ORTHO_ROT = 1` with `rank >= 2`) plus an optional upstream read-only prompt-boundary Fisher-LDA router (`route_boundary_k in {0, 1}`).

- **Low-rank-only container**: Setting `version = 3, n_axes = 0` with `BGA_FLAG_HAS_BRL` produces a compact (~100–660 KB) low-rank-only `.bga` file with 0 bytes of directional-axis payload.
- **Whole-chunk integrity & fail-closed validation**: The 64-byte `BRL1` header (`<IHHIIHHHHQII24s`) carries `dtype_code` (`0=FP16`, `1=BF16`, `2=FP32`), `(n_layers, n_embd)` (MUST match enclosing `.bga`), `n_write`, `n_route`, `route_boundary_k`, `required_caps` (must-understand feature bits), whole-chunk IEEE `crc32` (computed with bytes `[32:36]` zeroed), and a 24-byte `model_fingerprint`. Loaders MUST fail closed on unknown capabilities, non-finite values, post-encoding overflow, broken orthogonality/`SO(r)`, causality violations (`max(route_sites) < min(write_sites)`), or unsupported native backends.
- **Conservative Prefix-Cache boundary rule**: When a `BRL1` chunk activates on a prompt `P`, prefix body `[0 .. len(P)-2]` remains strictly `0-ULP` stock while intervention begins at boundary token `P[-1]` and continues through decode. Serving engines MUST only publish complete blocks strictly before `len(P) - 1` into shared stock prefix caches (`P[-1]` and later blocks remain private); multi-turn stock-history recomputes from the prior intervention boundary.

---

## 3. Per-Token Gate Bitmask (`token_gate[t]`)

Every token $t$ in a batch carries a `uint8` gate mask `token_gate[t]` (default `0x01` when omitted):

| Bit | Mask | Name | Meaning |
|---:|---:|---|---|
| `0` | `0x01` | `GATE_ENABLE` | Per-request master switch (`0` = bypass with strict 0-ULP write avoidance). |
| `1` | `0x02` | `GATE_IN_THINK` | Token is inside an active `<think>` reasoning block. |
| `2` | `0x04` | `GATE_IN_PREFILL` | Token belongs to prompt prefill (optional; used by `axis_stage_mask`). |
| `3` | `0x08` | `GATE_IN_ANSWER` | Token belongs to visible answer generation outside `<think>`. |

### 3.1 Per-Axis 2-Bit Modes (`hdr[7]`)

| Code | Name | Operator | Stage Condition |
|---:|---|---|---|
| `0` | `LINEAR` | Linear projection removal | Any stage with `GATE_ENABLE` |
| `1` | `SPHERICAL` | Norm-preserving spherical geodesic rotation | Any stage with `GATE_ENABLE` |
| `2` | `LINEAR_THINK_ONLY` | Linear projection removal | Requires `GATE_ENABLE \| GATE_IN_THINK` |
| `3` | `SPHERICAL_THINK_ONLY` | Norm-preserving spherical geodesic rotation | Requires `GATE_ENABLE \| GATE_IN_THINK` |

When `BGA_FLAG_HAS_EXT` supplies explicit `axis_stage_mask[a]`, backends check stage bits against `axis_stage_mask[a]` in addition to `GATE_ENABLE`:

- **Semantic Template Boundary Window (`BERYL_PREFILL_TAIL_TOKENS`)**: Under `StageMask.DECODE` (`THINK | ANSWER`), prompt body tokens (`pos < n_prompt - K`) receive `GATE_IN_PREFILL`, trailing semantic boundary tokens (`n_prompt - K <= pos < n_prompt`) receive `GATE_IN_ANSWER`, and any already-generated positions (`pos >= n_prompt`, e.g., KV-preemption recomputation) unconditionally receive `GATE_IN_ANSWER`.
  - **Provenance & `K = 0` unconfirmed fallback**: Under `BERYL_PREFILL_TAIL_TOKENS=auto` (default), `K` is resolved **once** after tokenization and returns `len(sfx)` ONLY when the request has confirmed chat-template provenance (e.g., `/v1/chat/completions`) AND `prompt_token_ids` matches a detected template suffix `sfx` (e.g., `K = 9` no-think / `K = 7` think on Qwen3/3.8). For raw completions (`/v1/completions`), unknown provenance, unmatched templates, or backends without full-prompt offset metadata (such as tensor-only MLX forward hooks unless explicitly provided via `set_request_prefill_tail_tokens` or integer `BERYL_PREFILL_TAIL_TOKENS`), `auto` resolves to `K = 0` so unconfirmed prompt tokens are never treated as generation-stage boundary tokens.
  - **Prefix-cache isolation invariant (`:tk<K>:ph<hash>`)**: Whenever residual steering is active (`gate == 1`, `digest` present) and `K > 0`, the stage mask of positions `[n_prompt - K .. n_prompt - 1]` depends on where the original prompt ends. Backends freeze `K` once per request and embed both `:tk<K>` and `:ph<sha256(prompt_token_ids)[:12]>` into the request's `cache_salt` so `P` and `P + suffix` never cross-contaminate KV/SSM cache entries across mutated tail positions. Probe-only `.bga` containers (`digest` absent) omit `:tk` and `:ph` and retain full cross-prompt prefix-cache sharing.

---

## 4. Mathematical Semantics & 0-ULP Invariant

For token $t$ at site $s$ with sublayer output vector $y \in \mathbb{R}^N$:

### 4.1 Strict 0-ULP Bypass Invariant

Beryl distinguishes three levels of fidelity: (a) **local operator 0-ULP bypass** (guaranteed below), (b) **execution-graph fidelity** (plugin present but gates disabled), and (c) **full-trajectory fidelity** (entire generation matches Stock; once any upstream token fires or a `.bop` nudge alters sampling, downstream KV/SSM states and tokens naturally diverge).

If ANY of the following holds for token $t$ at site $s$:
1. Global enable flag is `0`,
2. `(token_gate[t] & 0x01) == 0`,
3. No axis $a$ at site $s$ is active (`w == 0` or stage gate rejects), or
4. No active axis detector fires (`dot(y, det) <= thresh`, or an active cross-layer consensus gate vetoes),

then the backend **MUST NOT load `dir_v` and MUST NOT write back to `y` in memory**. Even lossless round-trip conversions (`BF16 -> FP32 -> BF16`) are forbidden on unmodified tokens.

### 4.2 Sequential Axis Evaluation

When `y` is loaded into FP32 registers, axes $a = 0, \dots, A - 1$ are evaluated **sequentially in ascending order** on the running FP32 state `yf` (so earlier active axes at the same site update `yf` before later axes evaluate their dot products).

#### Mode `LINEAR` (`mode & 1 == 0`)

1. If `has_det`: compute $s_d = \langle y_f, d_{s,a} \rangle$. Skip axis if $s_d \le \text{thresh}_{s,a}$.
2. Compute $s_r = \langle y_f, r_{s,a} \rangle$, excess $e = \max(s_r - c_{s,a},\ \text{floor}_{s,a})$ if `BGA_FLAG_GATE_RELU` else $(s_r - c_{s,a})$, and:
   $$\text{coeff} = w_{s,a} \cdot e$$
3. If $\text{coeff} \ne 0$:
   $$y_f \leftarrow y_f - \text{coeff} \cdot r_{s,a}$$

#### Mode `SPHERICAL` (`mode & 1 == 1`)

1. If `has_det`: compute $s_d = \langle y_f, d_{s,a} \rangle$. Skip axis if $s_d \le \text{thresh}_{s,a}$.
2. Compute $s_r = \langle y_f, r_{s,a} \rangle$, $\|y_f\|_2^2 = \langle y_f, y_f \rangle$, drive signal $\sigma = s_d$ (if `has_det`) else $s_r$, and excess $e = \max(\sigma - c_{s,a},\ \text{floor}_{s,a})$ if `BGA_FLAG_GATE_RELU` else $(\sigma - c_{s,a})$:
   $$\theta_{\text{raw}} = w_{s,a} \cdot e$$
3. Let $R = \|y_f\|_2$, $s_\perp = \sqrt{\max(\|y_f\|_2^2 - s_r^2,\ 0)}$, and $\phi = \arccos(\text{clamp}(s_r / R, -1, 1))$.
   Skip if $|\theta_{\text{raw}}| \le 10^{-8}$, $\|y_f\|_2^2 \le 10^{-24}$, or $s_\perp \le 10^{-6} R$.
4. Clamp rotation angle safely away from the poles:
   $$\theta = \text{clamp}(\theta_{\text{raw}}, -\tfrac{\pi}{2}, +\tfrac{\pi}{2})$$
   - If $\theta > 0$: $\theta \leftarrow \min(\theta,\ \max(0, \phi - 10^{-4}))$ (rotates toward $+r$).
   - If $\theta < 0$: $\theta \leftarrow -\min(-\theta,\ \max(0, \pi - \phi - 10^{-4}))$ (rotates away from $+r$).
5. Compute exact norm-preserving geodesic coefficients inside $\text{span}(y_f, r_{s,a})$:
   $$\alpha = \cos\theta - \frac{s_r}{s_\perp} \sin\theta, \qquad \gamma = \frac{\|y_f\|_2^2}{s_\perp} \sin\theta$$
   $$y_f \leftarrow \alpha \cdot y_f + \gamma \cdot r_{s,a}$$

By construction, $\|y_f'\|_2 = \|y_f\|_2$ in exact arithmetic, with FP32 relative norm error typically $< 10^{-6}$ well away from the poles ($s_\perp / \|y_f\|_2 \gg 10^{-3}$); near collinearity ($s_\perp / \|y_f\|_2 \sim 10^{-4}$), FP32 cancellation in $\|y_f\|_2^2 - s_r^2$ can produce larger relative norm drift (up to $\sim 5 \times 10^{-3}$) or trigger the pole skip guard.

> **Protected-subspace interaction**: For an orthonormal protected basis $Q$ with $Q r_{s,a} = 0$, **linear** updates $y_f' = y_f - \text{coeff} \cdot r_{s,a}$ preserve $Q y_f' = Q y_f$ exactly at site $s$. By contrast, **spherical** updates $y_f' = \alpha y_f + \gamma r_{s,a}$ scale the entire vector $y_f$ by $\alpha$, so $Q y_f' = \alpha Q y_f \ne Q y_f$ whenever $\alpha \ne 1$. Likewise, preserving sublayer output norm $\|y_f'\|_2 = \|y_f\|_2$ does not in general preserve the post-addition residual norm $\|x + y_f'\|_2$.

---

## 5. Multi-Axis Orthogonality Guideline

When packing more than 2 behavioral axes into a single BGA3 file, calibration SHOULD orthogonalize direction vectors $\{r_{s,a}\}_{a=0}^{A-1}$ per site via modified Gram-Schmidt (prioritized by safety/criticality rank) so sequential linear axis updates do not re-inject components removed along earlier steering directions. Note that intra-site orthogonality of $r_{s,a}$ does not by itself eliminate detector cross-talk ($d_{s,b}^\top r_{s,a} \ne 0$), spherical $\alpha$-scaling of other coordinates, or downstream cross-layer nonlinear coupling through `RMSNorm` / Attention / MLP blocks.
