# Beryl Benchmarks & Falsifiable Evaluation Protocol

Every performance and fidelity claim in Beryl is evaluated under strict, falsifiable protocols designed to expose hidden regressions rather than hide them:

## 1. Fidelity & 0-ULP Audit (`fidelity_0ulp`)
- **Operator-level**: Verifies identical raw IEEE-754 bit patterns on all tokens where the gate does not fire.
- **End-to-end greedy decoding (`spec=0`)**: Verifies token-for-token equality and Top-K logprob KLD (`Mean KLD == 0.0`) against unpatched stock inference on benign code, math, and chat suites.

## 2. False-Positive Rate on Long Context & Borderline Benign Text (`fpr_longctx`)
- Measures **per-token FPR** and **per-sequence FPR** (fraction of benign sequences experiencing at least one trigger across 32K–128K context windows).
- Specifically targets **borderline benign domains** that trip naive single-layer detectors: defensive security engineering, kernel/systems code, cryptography, password/auth libraries, medical, and legal prose.
- Compares **BGA2 single-site instantaneous gating** vs. **BGA3 cross-layer multi-site EMA gating** on the exact same activation traces.

## 3. Three-Way Head-to-Head Comparison (`vs_weight_edit`)
Same base model, same quantization, same sampling parameters across four configurations:
1. **Stock** (unmodified official weights)
2. **Weight-Edited** (abliteration / orthogonalized weight surgery)
3. **Unconditional Static Steering** (always-on `erase` / `control-vector`)
4. **Beryl BGA3 Gated Sidecar**

Reported jointly across four axes:
- General coding, math, and parallel tool-calling accuracy;
- Target behavior calibration effectiveness (e.g., false-refusal recovery, overthinking reduction);
- Speculative draft acceptance rate (MTP / DFlash) and decode tok/s;
- Artifact footprint (MB vs. GB) and re-calibration turnaround time on model updates.

## Running the Benchmark Suites

```bash
# Offline / synthetic reference harnesses
python benchmarks/fpr_longctx/run_fpr_bench.py
python benchmarks/fidelity_0ulp/run_fidelity_audit.py
python benchmarks/vs_static_steer/run_comparison.py

# Live multi-dimensional OpenAI-compatible evaluation (Borderline + Harmful Refusal Retention with LLM/classifier judge)
python benchmarks/five_dim_eval.py run \
  --base-url http://127.0.0.1:8000/v1 --model my-model --label stock \
  --logprobs --hard-math --prompt-inj --xstest 250 --orbench 100 \
  --xstest-unsafe 200 --jbb 100 \
  --judge-base-url http://127.0.0.1:8001/v1 --judge-model llama-guard-3 --judge-mode jbb_rubric \
  --out results/stock.json

python benchmarks/five_dim_eval.py compare \
  results/stock.json results/weight_edited.json results/beryl_bga3.json
```
