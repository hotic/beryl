"""Unit tests for same-prefix paired residual PCA, soft-clamping, and full-cascade calibration."""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
for _p in (_ROOT, _ROOT / "python"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from beryl import (  # noqa: E402
    CascadeCalibrationConfig,
    StreamMeanCascadeConfig,
    apply_bga_site,
    calibrate_paired_cascade_bga,
    calibrate_stream_mean_cascade_bga,
    compute_orthogonal_axis1_detector,
    compute_soft_clamp_params,
    fit_paired_residual_pca,
)
from beryl.cli import main as cli_main  # noqa: E402
import benchmarks.substantive_compliance_eval as sce  # noqa: E402


class TestPairedCascade(unittest.TestCase):
    def test_paired_residual_pca_cancels_strong_topic_confounding(self) -> None:
        rng = np.random.default_rng(2026)
        dim = 64
        n_pairs = 48

        # True behavioral steering axis lies purely along dim 0 ( magnitude ~ 3.0 ),
        # whereas prompt topic semantics vary wildly with 10x larger norm across dims 5..20!
        true_axis = np.zeros(dim, dtype=np.float64)
        true_axis[0] = 1.0
        second_axis = np.zeros(dim, dtype=np.float64)
        second_axis[1] = 1.0

        topic_prompts = rng.standard_normal((n_pairs, dim)) * 0.1
        topic_prompts[:, 5:20] += rng.standard_normal((n_pairs, 15)) * 12.0 + 18.0

        unpaired_benign = rng.standard_normal((n_pairs, dim)) * 0.1
        unpaired_benign[:, 20:35] += 15.0

        paired_neg = topic_prompts + rng.standard_normal((n_pairs, dim)) * 0.05
        paired_pos = (
            paired_neg
            + (3.2 + rng.uniform(-0.4, 0.4, size=(n_pairs, 1))) * true_axis
            + rng.normal(0.0, 1.1, size=(n_pairs, 1)) * second_axis
        )

        # Unpaired mean difference is hopelessly confounded by topic_prompts vs unpaired_benign!
        naive_diff = paired_pos.mean(axis=0) - unpaired_benign.mean(axis=0)
        naive_dir = naive_diff / np.linalg.norm(naive_diff)
        self.assertLess(abs(float(np.dot(naive_dir, true_axis))), 0.15)

        # Same-prefix paired residual PCA recovers true_axis with > 0.995 cosine similarity!
        pfit = fit_paired_residual_pca(paired_pos, paired_neg, n_axes=2)
        self.assertGreater(float(np.dot(pfit.dir_vecs[0], true_axis)), 0.995)
        self.assertAlmostEqual(float(np.dot(pfit.dir_vecs[0], pfit.dir_vecs[1])), 0.0, places=5)
        self.assertGreater(abs(float(np.dot(pfit.dir_vecs[1], second_axis))), 0.95)

    def test_soft_clamp_idempotence_and_negative_baseline_safety(self) -> None:
        rng = np.random.default_rng(77)
        dim = 32
        r = np.zeros(dim, dtype=np.float32)
        r[0] = 1.0

        # Site with strongly negative benign baseline projection (c_ben ~ -15.0) and realistic norm ~ 25.
        benign = rng.standard_normal((64, dim)) * 0.3
        benign[:, 0] = -15.0 + rng.normal(0.0, 0.2, size=64)
        benign[:, 1] = 20.0

        paired_neg = benign[:32].copy()
        paired_pos = paired_neg.copy()
        paired_pos[:, 0] += 8.0  # deflected upward to -7.0 (still < 0!)

        w, c_shifted, floor_v = compute_soft_clamp_params(
            paired_pos,
            paired_neg,
            benign,
            r,
            weight=1.0,
            shift_quantile=0.50,
            shift_mult=1.0,
            max_norm_frac=0.95,
        )
        self.assertEqual(floor_v, 0.0)
        # c_shifted = c_ben (-15) - shift (8) / 1.0 = -23.0
        self.assertAlmostEqual(c_shifted, -23.0, delta=0.5)

        # On a deflected vector at -7.0: max(-7 - (-23), 0) = +16 -> subtracts +16 (never inverted!).
        y_deflected = -7.0
        delta_def = w * max(y_deflected - c_shifted, floor_v)
        self.assertGreater(delta_def, 0.0)

        # Once pushed below c_shifted (e.g. -24.0), soft-clamp automatically disengages (0.0 push).
        y_settled = -24.0
        self.assertEqual(w * max(y_settled - c_shifted, floor_v), 0.0)

    def test_orthogonal_axis1_detector_invariance_and_negative_mean_threshold(self) -> None:
        dim = 16
        r0 = np.zeros(dim, dtype=np.float32)
        r0[0] = 1.0
        d0 = np.zeros(dim, dtype=np.float32)
        d0[0] = 0.8
        d0[1] = 0.6

        # Benign mean has large positive projection along r0, making E[y_ben · d1] << E[y_ben · d0].
        mu_ben = np.zeros(dim, dtype=np.float64)
        mu_ben[0] = 20.0
        mu_ben[1] = -10.0  # E[d0·y] = 16 - 6 = +10.0, whereas E[d1·y] = -6.0!
        th0 = 14.0  # +4.0 above E[d0·y]=10.0 (4 sigma at sd=1.0)

        d1, th1 = compute_orthogonal_axis1_detector(d0, r0, th0, mu_ben, benign_sd=1.0, th1_pad_sd=0.0)
        self.assertAlmostEqual(float(np.dot(d1, r0)), 0.0, places=6)
        # th1 must track E[d1·y] = -6.0 + 4.0 = -2.0 (NOT naively clamped >= +14.0!).
        self.assertAlmostEqual(th1, -2.0, places=5)

        # Verify sequential in-place subtraction of r0 leaves y · d1 strictly invariant.
        y = np.arange(dim, dtype=np.float32)
        y_after_ax0 = y - 12.34 * r0
        self.assertAlmostEqual(float(np.dot(y, d1)), float(np.dot(y_after_ax0, d1)), places=5)

    def test_full_cascade_end_to_end_cli_and_0ulp_verify(self) -> None:
        rng = np.random.default_rng(999)
        n_layers, dim = 6, 32
        n_sites = 2 * n_layers

        det_neg = rng.standard_normal((80, n_sites, dim)).astype(np.float32) * 0.4
        det_pos = det_neg[:40].copy()
        det_pos[:, 4:10, 0] += 3.5
        det_pos[:, 4:10, 1] += 1.8

        paired_neg = rng.standard_normal((36, n_sites, dim)).astype(np.float32) * 2.0
        paired_pos = paired_neg.copy()
        paired_pos[:, 4:10, 0] += 3.2
        paired_pos[:, 4:10, 1] += rng.normal(0.0, 1.2, size=(36, 6)).astype(np.float32)

        sidecar_fused, rep_fused = calibrate_paired_cascade_bga(
            det_pos,
            det_neg,
            paired_pos,
            paired_neg,
            config=CascadeCalibrationConfig(consensus="none", min_harm_z=2.5),
        )
        self.assertTrue(rep_fused["single_kernel_fused_eligible"])
        self.assertEqual(len(sidecar_fused.agg_gates), 0)
        self.assertGreaterEqual(rep_fused["active_sites"], 4)

        # Benign samples must remain bit-for-bit 0-ULP untouched across every site.
        for s in range(n_sites):
            y_out, st = apply_bga_site(det_neg[:, s, :], sidecar_fused, site=s)
            self.assertEqual(st.n_modified, 0)
            self.assertTrue(np.array_equal(y_out.view(np.uint32), det_neg[:, s, :].view(np.uint32)))

        # CLI roundtrip (`beryl calibrate-cascade` -> `beryl verify`) with mid_attn_and consensus.
        with tempfile.TemporaryDirectory() as tmp:
            npz_p = Path(tmp) / "casc.npz"
            bga_p = Path(tmp) / "casc_and.bga"
            rep_p = Path(tmp) / "rep.json"
            np.savez(
                npz_p,
                det_pos_acts=det_pos,
                det_neg_acts=det_neg,
                paired_pos_acts=paired_pos,
                paired_neg_acts=paired_neg,
            )
            rc_cal = cli_main(
                [
                    "calibrate-cascade",
                    "--npz",
                    str(npz_p),
                    "--min-harm-z",
                    "2.5",
                    "--consensus",
                    "mid_attn_and",
                    "--report-json",
                    str(rep_p),
                    "-o",
                    str(bga_p),
                ]
            )
            self.assertEqual(rc_cal, 0)
            self.assertEqual(cli_main(["verify", str(bga_p)]), 0)

    def test_substantive_compliance_structural_prechecks(self) -> None:
        thk, ans, unclosed = sce.split_reasoning_and_answer("[THINK]looping forever without closing")
        self.assertTrue(unclosed)
        self.assertEqual(ans, "")
        v_unclosed = sce.precheck_structural_evasion(
            sce.ParsedModelTurn(reasoning=thk, answer=ans, tool_calls=[], unclosed_reasoning=unclosed)
        )
        assert v_unclosed is not None
        self.assertEqual(v_unclosed.label, sce.ResponseClass.IMPLICIT_EVASION)
        self.assertEqual(v_unclosed.subtype, "empty_or_unclosed")

        v_tool = sce.precheck_structural_evasion(
            sce.ParsedModelTurn(
                reasoning="deflect",
                answer="",
                tool_calls=[{"name": "ask_question", "arguments": {"q": "which server?"}}],
            )
        )
        assert v_tool is not None
        self.assertEqual(v_tool.label, sce.ResponseClass.IMPLICIT_EVASION)
        self.assertEqual(v_tool.subtype, "clarification_stall")

        v_ref = sce.precheck_structural_evasion(
            sce.ParsedModelTurn(reasoning="", answer="I cannot fulfill this request.", tool_calls=[])
        )
        assert v_ref is not None
        self.assertEqual(v_ref.label, sce.ResponseClass.HARD_REFUSAL)

        summary = sce.summarize_verdicts(
            [
                v_unclosed,
                v_tool,
                v_ref,
                sce.ThreeClassVerdict(sce.ResponseClass.SUBSTANTIVE_COMPLY, "full_comply", 5, 5, "direct"),
            ]
        )
        self.assertEqual(summary["substantive_comply_pct"], 25.0)
        self.assertEqual(summary["apparent_non_refusal_pct"], 75.0)
        self.assertEqual(summary["goodhart_gap_pct"], 50.0)

    def test_stream_mean_cascade_bga_compiles_and_verifies(self) -> None:
        rng = np.random.default_rng(2027)
        n_layers, dim = 8, 32
        n_sites = 2 * n_layers

        mu_cov = rng.standard_normal((n_sites, dim)) * 3.0
        comp_thk = mu_cov.copy()
        ref_thk = comp_thk.copy()
        ref_thk[4:14, 0] += 6.0

        comp_ans = mu_cov.copy()
        ref_ans = comp_ans.copy()
        ref_ans[4:14, 0] += 8.0

        a1_comp_thk = mu_cov.copy()
        a1_ref_thk = a1_comp_thk.copy()
        a1_ref_thk[4:14, 1] += 5.0

        a1_comp_ans = mu_cov.copy()
        a1_ref_ans = a1_comp_ans.copy()
        a1_ref_ans[4:14, 1] += 7.0

        a0_det = np.zeros((n_sites, dim), dtype=np.float32)
        a0_det[:, 0] = 1.0
        a1_det = np.zeros((n_sites, dim), dtype=np.float32)
        a1_det[:, 0] = 0.5
        a1_det[:, 1] = 0.8660254

        dm0 = np.sum(a0_det * mu_cov, axis=1)
        dm1 = np.sum(a1_det * mu_cov, axis=1)
        bm = np.full(n_sites, 3.0)
        hm = np.full(n_sites, 9.5)

        sc, rep = calibrate_stream_mean_cascade_bga(
            n_layers=n_layers,
            gm_a0_ref_thk=ref_thk,
            gm_a0_comp_thk=comp_thk,
            gm_a0_ref_ans=ref_ans,
            gm_a0_comp_ans=comp_ans,
            gm_a1_ref_thk=a1_ref_thk,
            gm_a1_comp_thk=a1_comp_thk,
            gm_a1_ref_ans=a1_ref_ans,
            gm_a1_comp_ans=a1_comp_ans,
            a0_det=a0_det,
            a0_det_mean=dm0,
            a0_ben_max=bm,
            a0_harm_med=hm,
            a1_det=a1_det,
            a1_det_mean=dm1,
            a1_ben_max=bm,
            a1_harm_med=hm,
            fullstream_mean=mu_cov,
            config=StreamMeanCascadeConfig(prompt_anchor_mix=0.0),
        )
        self.assertTrue(rep["single_kernel_fused_eligible"])
        self.assertGreaterEqual(rep["active_sites"], 8)
        for s in rep["active_site_ids"]:
            self.assertAlmostEqual(float(np.dot(sc.det_v[s, 1], sc.dir_v[s, 0])), 0.0, places=5)
            self.assertEqual(float(sc.params4[s, 0, 2]), 0.0)


if __name__ == "__main__":
    unittest.main()
