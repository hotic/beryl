# `vs_static_steer` — Head-to-Head Comparison: Gated vs. Static Steering & Weight Surgery

Same-model, same-budget comparison across four paradigms:

1. **Stock** — unmodified baseline;
2. **Unconditional Static Steering** (e.g., always-on `erase` / `direct` / `--control-vector`);
3. **Beryl BGA2** — instantaneous conditional linear projection;
4. **Beryl BGA3** — cross-layer multi-site EMA gating + norm-preserving spherical geodesic rotation.

Measures jointly:
- Benign residual drift (`L2` perturbation & `0-ULP` pass-through fraction);
- Residual norm distortion (`max | ||y'|| / ||y|| - 1 |`) under high-intensity steering;
- Target signal suppression effectiveness.

```bash
python benchmarks/vs_static_steer/run_comparison.py
```
