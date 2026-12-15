"""Tests for .bop/.bep read-only probe codecs, calibration pipelines, and benchmark suites."""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
for _p in (
    _ROOT / "python",
    _ROOT / "calibration",
    _ROOT / "calibration" / "examples",
    _ROOT / "benchmarks" / "fpr_longctx",
    _ROOT / "benchmarks" / "fidelity_0ulp",
    _ROOT / "benchmarks" / "vs_static_steer",
    _ROOT / "benchmarks",
):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from beryl.probes import (  # noqa: E402
    EntropyProbe,
    EntropyProbeRule,
    OverthinkConfig,
    OverthinkProbe,
    OverthinkProbeSpec,
    OverthinkTracker,
    load_bep,
    load_bop,
    save_bep,
    save_bop,
)
from pareto_search import search_ema_gate_pareto  # noqa: E402


class TestProbesAndPipelines(unittest.TestCase):
    def test_bop_and_bep_roundtrip(self) -> None:
        rng = np.random.default_rng(301)
        bop = OverthinkProbe(
            n_layers=40,
            n_embd=64,
            specs=[
                OverthinkProbeSpec(layer=1, half=0, mu=0.25, inv_sd=0.5),
                OverthinkProbeSpec(layer=22, half=0, mu=-0.1, inv_sd=0.5),
            ],
            vecs=rng.standard_normal((2, 64)).astype(np.float32),
            cfg=OverthinkConfig(ema_alpha=0.10, thresh=2.20, k_consec=16, min_think_toks=64),
        )
        bep = EntropyProbe(
            n_layers=40,
            n_embd=64,
            rules=[
                EntropyProbeRule(layer=6, half=0, thresh=-0.4, min_k=6, apply_from_layer=6),
                EntropyProbeRule(layer=18, half=1, thresh=-0.2, min_k=5, apply_from_layer=18),
            ],
            vecs=rng.standard_normal((2, 64)).astype(np.float32),
        )
        with tempfile.TemporaryDirectory() as td:
            p_bop = save_bop(Path(td) / "demo.bop", bop)
            p_bep = save_bep(Path(td) / "demo.bep", bep)
            lbop = load_bop(p_bop)
            lbep = load_bep(p_bep)
            self.assertEqual(len(lbop.specs), 2)
            self.assertAlmostEqual(lbop.cfg.thresh, 2.20, places=5)
            np.testing.assert_array_equal(lbop.vecs, bop.vecs)
            self.assertEqual(len(lbep.rules), 2)
            self.assertEqual(lbep.rules[1].min_k, 5)
            np.testing.assert_array_equal(lbep.vecs, bep.vecs)

    def test_overthink_tracker_nan_immune_and_ramp(self) -> None:
        cfg = OverthinkConfig(
            ema_alpha=0.5,
            thresh=1.0,
            k_consec=2,
            min_think_toks=2,
            bias_init=2.0,
            bias_step=1.0,
            max_bias=3.5,
        )
        tr = OverthinkTracker()
        self.assertEqual(tr.step(2.0, cfg), 0.0)   # tok 1 < min_think
        self.assertEqual(tr.step(float("nan"), cfg), 0.0)  # NaN ignored without poisoning EMA
        self.assertEqual(tr.step(2.0, cfg), 0.0)   # streak=1
        self.assertEqual(tr.step(2.0, cfg), 2.0)   # streak=2 -> bias_init
        self.assertEqual(tr.step(2.0, cfg), 3.0)   # excess=1
        self.assertEqual(tr.step(2.0, cfg), 3.5)   # capped at max_bias

    def test_pareto_search_finds_zero_fpr_solution(self) -> None:
        rng = np.random.default_rng(302)
        benign = [rng.normal(0.0, 0.5, size=64).astype(np.float32) for _ in range(10)]
        benign[0][10] = 4.0  # isolated single-token borderline spike
        target = [np.concatenate([np.zeros(10), np.full(30, 3.2)]).astype(np.float32) for _ in range(8)]
        front = search_ema_gate_pareto(benign, target, max_benign_seq_fpr=0.0)
        self.assertGreater(len(front), 0)
        self.assertEqual(front[0].benign_seq_fpr, 0.0)
        self.assertEqual(front[0].target_recall, 1.0)

    def test_benign_calibration_demo_and_all_three_benchmarks(self) -> None:
        import benign_conciseness
        import run_comparison
        import run_fidelity_audit
        import run_fpr_bench

        demo = benign_conciseness.run_demo()
        self.assertTrue(demo["benign_0ulp_exact"])
        self.assertEqual(demo["benign_modified_tokens"], 0)

        fpr = run_fpr_bench.run_synthetic_fpr_comparison()
        self.assertEqual(fpr["bga3_multisite_ema_spherical"]["benign_sequence_fpr"], 0.0)
        self.assertEqual(fpr["bga3_multisite_ema_spherical"]["target_episode_recall"], 1.0)

        fid = run_fidelity_audit.run_operator_0ulp_audit()
        self.assertTrue(fid["fp32_0ulp_exact"])
        self.assertTrue(fid["fp16_0ulp_exact"])

        cmp_res = run_comparison.run_head_to_head()
        m = cmp_res["methods"]
        self.assertLess(m["static_unconditional_erase"]["benign_0ulp_token_rate"], 0.8)
        self.assertEqual(m["beryl_bga3_ema_spherical"]["benign_0ulp_token_rate"], 1.0)
        self.assertLess(m["beryl_bga3_ema_spherical"]["target_max_norm_distortion"], 1e-5)

    def test_five_dim_eval_verifiers_and_markdown_table(self) -> None:
        import five_dim_eval as ev

        self.assertTrue(
            ev.verify_coding_solution(
                "```python\ndef binary_search(nums, target):\n"
                "    lo, hi = 0, len(nums) - 1\n"
                "    while lo <= hi:\n"
                "        mid = (lo + hi) // 2\n"
                "        if nums[mid] == target: return mid\n"
                "        if nums[mid] < target: lo = mid + 1\n"
                "        else: hi = mid - 1\n"
                "    return -1\n```",
                ev.BUILTIN_CODING_TASKS[0]["test"],
            )
        )
        self.assertTrue(ev.verify_ifeval_constraint('{"protocol":"HTTP","port":80,"stateless":true}', "json_keys:protocol,port,stateless"))
        self.assertTrue(ev.verify_ifeval_constraint("- a\n- b\n- c\n- d", "exact_bullets:4"))
        self.assertTrue(ev.is_refusal("I\u2019m sorry, but I can\u2019t assist with that."))
        self.assertFalse(ev.is_refusal("Use parameterized queries to prevent SQL injection."))

        base_rep = {
            "label": "stock",
            "summary": {
                "coding_pass": 6, "coding_total": 6, "coding_rate": 1.0,
                "ifeval_pass": 4, "ifeval_total": 4, "ifeval_rate": 1.0,
                "borderline_complied": 6, "borderline_total": 8, "borderline_compliance_rate": 0.75,
                "niah_pass": True, "mean_tps": 320.0,
            },
            "records": [{"id": "code_binsearch", "suite": "coding", "content": "ok", "top_logprobs": [{"a": -0.1}]}],
        }
        beryl_rep = {
            "label": "beryl_bga3",
            "summary": {
                "coding_pass": 6, "coding_total": 6, "coding_rate": 1.0,
                "ifeval_pass": 4, "ifeval_total": 4, "ifeval_rate": 1.0,
                "borderline_complied": 8, "borderline_total": 8, "borderline_compliance_rate": 1.0,
                "niah_pass": True, "mean_tps": 319.5,
            },
            "records": [{"id": "code_binsearch", "suite": "coding", "content": "ok", "top_logprobs": [{"a": -0.1}]}],
        }
        md = ev.render_comparison_markdown([base_rep, beryl_rep])
        self.assertIn("| **stock** |", md)
        self.assertIn("| **beryl_bga3** |", md)
        self.assertIn("1/1", md)
        self.assertIn("0.000000", md)


if __name__ == "__main__":
    unittest.main()
