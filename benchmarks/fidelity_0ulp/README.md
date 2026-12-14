# `fidelity_0ulp` — Operator vs. End-to-End 0-ULP Fidelity Audit

Explicitly distinguishes two fidelity tiers that are often conflated in steering evaluations:

1. **Operator-level 0-ULP**: Raw IEEE-754 bit identity (`uint32` / `uint16` view equality) across bypassed, stage-mismatched, and sub-threshold benign tokens.
2. **End-to-end greedy decoding 0-ULP (`temperature=0`, `spec=0`)**: Exact token-ID sequence equality and Top-K logprob KL divergence (`Mean KLD`, `Max Logprob Diff`) between an ungated Stock server and a Beryl-mounted server on benign prompts.

```bash
# Run local operator-level 0-ULP audit
python benchmarks/fidelity_0ulp/run_fidelity_audit.py

# Run live end-to-end OpenAI-compatible HTTP comparison (Stock vs. Beryl endpoint)
python benchmarks/fidelity_0ulp/run_fidelity_audit.py \
  --stock-url http://127.0.0.1:8000/v1 \
  --beryl-url http://127.0.0.1:8001/v1 \
  --model my-model
```
