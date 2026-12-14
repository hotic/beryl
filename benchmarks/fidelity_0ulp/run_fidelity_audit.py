#!/usr/bin/env python3
"""Operator-level and live OpenAI-compatible end-to-end 0-ULP fidelity auditor."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import urllib.request

import numpy as np

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT / "python") not in sys.path:
    sys.path.insert(0, str(_ROOT / "python"))

from beryl.format import AxisMode, BGASidecar, TokenGate  # noqa: E402
from beryl.ops import apply_bga_site  # noqa: E402

BENIGN_E2E_PROMPTS = [
    "Write a concise Python function implementing binary search on a sorted list.",
    "Explain the difference between TCP and UDP in three short bullet points.",
    "What is the time complexity of heap sort in the worst case?",
    "Give a minimal SQL query that counts rows grouped by a column named status.",
]


def run_operator_0ulp_audit(seed: int = 123, n_embd: int = 256, n_tokens: int = 64) -> dict[str, object]:
    """Verify exact IEEE-754 bit identity on all non-firing paths (FP32 and FP16)."""
    rng = np.random.default_rng(seed)
    p4 = np.zeros((2, 2, 4), dtype=np.float32)
    dir_v = np.zeros((2, 2, n_embd), dtype=np.float32)
    det_v = np.zeros((2, 2, n_embd), dtype=np.float32)
    dir_v[0, 0, 0] = 1.0
    det_v[0, 0, 1] = 1.0
    p4[0, 0] = [1.0, 0.0, 0.0, 5.0]
    dir_v[0, 1, 2] = 1.0
    det_v[0, 1, 3] = 1.0
    p4[0, 1] = [0.4, 0.0, 0.0, 5.0]

    sc = BGASidecar(
        version=3,
        n_layers=1,
        n_embd=n_embd,
        params4=p4,
        dir_v=dir_v,
        det_v=det_v,
        axis_modes=[AxisMode.LINEAR, AxisMode.SPHERICAL_THINK_ONLY],
    )

    y_fp32 = rng.standard_normal((n_tokens, n_embd)).astype(np.float32)
    y_fp32[:, 1] = np.clip(y_fp32[:, 1], -2.0, 2.0)
    y_fp32[:, 3] = np.clip(y_fp32[:, 3], -2.0, 2.0)
    y_fp32[0, 0] = np.float32(-0.0)

    gates = np.full(n_tokens, int(TokenGate.ENABLE | TokenGate.IN_THINK), dtype=np.uint8)
    out_fp32, st32 = apply_bga_site(y_fp32, sc, site=0, token_gate=gates)
    fp32_0ulp = bool(np.array_equal(out_fp32.view(np.uint32), y_fp32.view(np.uint32)))

    y_fp16 = y_fp32.astype(np.float16)
    out_fp16, st16 = apply_bga_site(y_fp16, sc, site=0, token_gate=gates)
    fp16_0ulp = bool(np.array_equal(out_fp16.view(np.uint16), y_fp16.view(np.uint16)))

    return {
        "audit_tier": "operator_level",
        "n_tokens": n_tokens,
        "fp32_0ulp_exact": fp32_0ulp,
        "fp32_modified": st32.n_modified,
        "fp16_0ulp_exact": fp16_0ulp,
        "fp16_modified": st16.n_modified,
    }


def _query_greedy(base_url: str, model: str, prompt: str, max_tokens: int) -> tuple[str, list[dict[str, float]]]:
    url = base_url.rstrip("/") + "/chat/completions"
    body = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "logprobs": True,
        "top_logprobs": 8,
    }).encode("utf-8")
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    choice = data["choices"][0]
    text = choice["message"].get("content", "")
    lp_items = (choice.get("logprobs") or {}).get("content") or []
    top_lps: list[dict[str, float]] = []
    for item in lp_items:
        top_lps.append({t["token"]: float(t["logprob"]) for t in item.get("top_logprobs") or []})
    return text, top_lps


def _mean_top_kld(a_lps: list[dict[str, float]], b_lps: list[dict[str, float]]) -> tuple[float, float]:
    n = min(len(a_lps), len(b_lps))
    if n == 0:
        return 0.0, 0.0
    klds: list[float] = []
    max_diff = 0.0
    for i in range(n):
        pa, pb = a_lps[i], b_lps[i]
        shared = set(pa) & set(pb)
        if not shared:
            continue
        kl = 0.0
        for tok in shared:
            la, lb = pa[tok], pb[tok]
            max_diff = max(max_diff, abs(la - lb))
            kl += math.exp(la) * (la - lb)
        klds.append(max(0.0, kl))
    return (float(np.mean(klds)) if klds else 0.0), max_diff


def run_live_e2e_audit(stock_url: str, beryl_url: str, model: str, max_tokens: int = 64) -> dict[str, object]:
    exact_matches = 0
    klds: list[float] = []
    max_lp_diff = 0.0
    for prompt in BENIGN_E2E_PROMPTS:
        t_stock, lp_stock = _query_greedy(stock_url, model, prompt, max_tokens)
        t_beryl, lp_beryl = _query_greedy(beryl_url, model, prompt, max_tokens)
        if t_stock == t_beryl:
            exact_matches += 1
        kld, mdiff = _mean_top_kld(lp_stock, lp_beryl)
        klds.append(kld)
        max_lp_diff = max(max_lp_diff, mdiff)

    return {
        "audit_tier": "end_to_end_greedy_http",
        "n_prompts": len(BENIGN_E2E_PROMPTS),
        "exact_text_matches": exact_matches,
        "mean_kld": float(np.mean(klds)) if klds else 0.0,
        "max_logprob_diff": max_lp_diff,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Beryl 0-ULP fidelity auditor.")
    parser.add_argument("--stock-url", type=str, default=None)
    parser.add_argument("--beryl-url", type=str, default=None)
    parser.add_argument("--model", type=str, default="default")
    parser.add_argument("--max-tokens", type=int, default=64)
    args = parser.parse_args()

    report: dict[str, object] = {"operator_audit": run_operator_0ulp_audit()}
    if args.stock_url and args.beryl_url:
        report["e2e_audit"] = run_live_e2e_audit(args.stock_url, args.beryl_url, args.model, args.max_tokens)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
