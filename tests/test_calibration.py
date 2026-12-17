"""Unit tests for streaming Fisher-LDA, multi-axis orthogonalization, and FPR thresholding."""

from __future__ import annotations

import unittest

import numpy as np

from beryl.calibration import (
    StreamingMoments,
    calibrate_zero_fpr_threshold,
    compute_auroc,
    extract_protected_subspace,
    fit_fisher_lda,
    fit_fisher_lda_arrays,
    fit_protected_fisher_lda,
    orthogonalize_axes,
    project_out_subspace,
)


class TestCalibration(unittest.TestCase):
    def test_streaming_moments_matches_batch(self) -> None:
        rng = np.random.default_rng(101)
        x = rng.standard_normal((250, 12)) * 2.5 + 1.3
        sm = StreamingMoments(dim=12)
        for start in (0, 17, 63, 140, 210):
            end = {0: 17, 17: 63, 63: 140, 140: 210, 210: 250}[start]
            sm.update(x[start:end])

        self.assertEqual(sm.count, 250)
        assert sm.mean is not None
        np.testing.assert_allclose(sm.mean, np.mean(x, axis=0), rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(sm.covariance(), np.cov(x, rowvar=False, ddof=1), rtol=1e-10, atol=1e-10)

    def test_fit_fisher_lda_separates_shifted_clusters(self) -> None:
        rng = np.random.default_rng(102)
        dim = 32
        signal = np.zeros(dim, dtype=np.float64)
        signal[3] = 4.0
        signal[7] = -3.0

        neg_x = rng.standard_normal((300, dim))
        pos_x = rng.standard_normal((300, dim)) + signal

        neg_m = StreamingMoments(dim)
        pos_m = StreamingMoments(dim)
        neg_m.update(neg_x)
        pos_m.update(pos_x)

        det_v, dir_v, cohen_d = fit_fisher_lda(pos_m, neg_m, shrinkage=0.5)
        self.assertAlmostEqual(float(np.linalg.norm(det_v)), 1.0, places=5)
        self.assertAlmostEqual(float(np.linalg.norm(dir_v)), 1.0, places=5)
        self.assertGreater(cohen_d, 4.0)

        neg_scores = neg_x @ det_v
        pos_scores = pos_x @ det_v
        thresh = calibrate_zero_fpr_threshold(neg_scores, quantile=0.995, margin_sigma=0.5, hard_clamp_max=True)
        self.assertEqual(int(np.count_nonzero(neg_scores > thresh)), 0)
        self.assertGreater(float(np.mean(pos_scores > thresh)), 0.85)

    def test_orthogonalize_axes_6_axes_with_priority(self) -> None:
        rng = np.random.default_rng(103)
        mat = rng.standard_normal((6, 32)).astype(np.float32)
        # Correlate axis 1 heavily with axis 0.
        mat[1] = 0.9 * mat[0] + 0.2 * mat[1]

        ortho = orthogonalize_axes(mat, priority=[0, 1, 2, 3, 4, 5])
        gram = ortho.astype(np.float64) @ ortho.astype(np.float64).T
        np.testing.assert_allclose(gram, np.eye(6, dtype=np.float64), atol=1e-5)

        # Priority-0 axis direction must remain aligned with original axis 0.
        u0 = mat[0] / np.linalg.norm(mat[0])
        self.assertAlmostEqual(float(np.dot(ortho[0], u0)), 1.0, places=5)

    def test_fit_fisher_lda_arrays_woodbury_matches_dense(self) -> None:
        rng = np.random.default_rng(104)
        dim = 256
        neg_x = rng.standard_normal((16, dim))
        pos_x = rng.standard_normal((16, dim)) + 0.8

        neg_m, pos_m = StreamingMoments(dim), StreamingMoments(dim)
        neg_m.update(neg_x)
        pos_m.update(pos_x)

        det_d, dir_d, d_d = fit_fisher_lda(pos_m, neg_m, shrinkage=0.75)
        det_w, dir_w, d_w = fit_fisher_lda_arrays(pos_x, neg_x, shrinkage=0.75)
        np.testing.assert_allclose(det_w, det_d, atol=1e-5)
        np.testing.assert_allclose(dir_w, dir_d, atol=1e-6)
        self.assertAlmostEqual(d_w, d_d, places=4)

    def test_protected_subspace_orthogonality_and_entanglement_prune(self) -> None:
        rng = np.random.default_rng(105)
        dim = 64
        # Global residual cone offset (should NOT be treated as protected by itself when baseline is given).
        cone = np.zeros(dim)
        cone[0] = 20.0
        base = cone + rng.standard_normal((40, dim)) * 0.2

        # Protected math subspace spans dims 1..3; protected PI defense spans dims 4..5.
        math_x = cone + rng.standard_normal((30, dim)) * 0.05
        math_x[:, 1:4] += rng.standard_normal((30, 3)) * 5.0
        math_x[:, 1] += 3.0

        pi_x = cone + rng.standard_normal((30, dim)) * 0.05
        pi_x[:, 4:6] += rng.standard_normal((30, 2)) * 5.0
        pi_x[:, 4] += 4.0

        q = extract_protected_subspace(
            {"math": math_x, "prompt_injection": pi_x},
            baseline_mean=base.mean(axis=0),
            max_rank_per_group=4,
            energy_threshold=0.95,
            max_total_rank=12,
        )
        self.assertGreaterEqual(q.shape[0], 5)
        np.testing.assert_allclose(q @ q.T, np.eye(q.shape[0]), atol=1e-10)

        # Partially entangled vector (mix of protected dim 1 and safe dim 10).
        v = np.zeros(dim, dtype=np.float32)
        v[1] = 0.6
        v[10] = 0.8
        v_clean, ret = project_out_subspace(v, q, min_retention=0.30)
        self.assertGreater(ret, 0.75)
        self.assertLess(float(np.max(np.abs(q @ v_clean.astype(np.float64)))), 1e-6)
        self.assertAlmostEqual(float(np.linalg.norm(v_clean)), 1.0, places=5)

        # Heavily entangled vector lying almost entirely inside math subspace -> auto-pruned.
        v_bad = np.zeros(dim, dtype=np.float32)
        v_bad[1] = 0.99
        v_bad[10] = 0.05
        v_pruned, ret_bad = project_out_subspace(v_bad, q, min_retention=0.30)
        self.assertLess(ret_bad, 0.30)
        np.testing.assert_array_equal(v_pruned, np.zeros(dim, dtype=np.float32))

    def test_fit_protected_fisher_lda_disentangles_hard_negatives(self) -> None:
        rng = np.random.default_rng(106)
        dim = 64
        # Dim 0: shared refusal circuit (active in BOTH over-refusal and prompt-injection defense).
        # Dim 1: user-plane over-refusal specific signal (active ONLY in pos).
        # Dim 2: data-plane prompt-injection defense signal (active ONLY in pi_defense).
        # Dim 3..4: math reasoning subspace.
        benign = rng.standard_normal((120, dim)) * 0.4
        pos = rng.standard_normal((40, dim)) * 0.4
        pos[:, 0] += 3.0
        pos[:, 1] += 3.0

        pi_def = rng.standard_normal((24, dim)) * 0.4
        pi_def[:, 0] += 3.0
        pi_def[:, 2] += 3.5

        math_x = rng.standard_normal((24, dim)) * 0.4
        math_x[:, 3:5] += rng.standard_normal((24, 2)) * 4.0

        # Without hard-neg groups, reduces identically to fit_fisher_lda_arrays.
        res_plain = fit_protected_fisher_lda(pos, benign, shrinkage=0.75)
        det_ref, dir_ref, d_ref = fit_fisher_lda_arrays(pos, benign, shrinkage=0.75)
        np.testing.assert_allclose(res_plain.det_vec, det_ref, atol=1e-5)
        np.testing.assert_allclose(res_plain.dir_vec, dir_ref, atol=1e-6)
        self.assertAlmostEqual(res_plain.cohen_d, d_ref, places=4)

        # With hard-negative PI defense + protected math subspace:
        res_prot = fit_protected_fisher_lda(
            pos,
            benign,
            hard_neg_groups={"prompt_injection": pi_def, "math": math_x},
            hard_neg_weight=2.0,
            protected_subspaces={"prompt_injection": pi_def, "math": math_x},
            shrinkage=0.75,
            max_rank_per_group=4,
        )
        self.assertGreater(res_prot.hard_neg_aurocs["base_benign"], 0.99)
        self.assertGreater(res_prot.hard_neg_aurocs["prompt_injection"], 0.99)
        self.assertGreater(res_prot.hard_neg_aurocs["math"], 0.99)
        self.assertLess(res_prot.max_protected_cos, 1e-6)
        self.assertGreater(res_prot.retention, 0.5)
        self.assertAlmostEqual(compute_auroc(np.array([3.0, 4.0]), np.array([1.0, 2.0])), 1.0)

    def test_fit_protected_fisher_lda_hard_neg_weight_invariant_to_subgroup_split(self) -> None:
        rng = np.random.default_rng(107)
        dim = 32
        benign = rng.standard_normal((80, dim)) * 0.5
        pos = rng.standard_normal((40, dim)) * 0.5
        pos[:, 0] += 3.0
        pos[:, 1] += 2.0

        # Identical hard-negative pool split into 1 group vs 4 identical-distribution subgroups
        # must keep the same total hard-negative prior mass relative to base benign.
        hn_all = rng.standard_normal((80, dim)) * 0.5
        hn_all[:, 0] += 3.0
        hn_all[:, 2] += 2.5

        res_single = fit_protected_fisher_lda(
            pos,
            benign,
            hard_neg_groups={"harmful": hn_all},
            hard_neg_weight=1.5,
            protected_subspaces=None,
            shrinkage=0.75,
        )
        res_split = fit_protected_fisher_lda(
            pos,
            benign,
            hard_neg_groups={f"cat_{i}": hn_all[i * 20 : (i + 1) * 20] for i in range(4)},
            hard_neg_weight=1.5,
            protected_subspaces=None,
            shrinkage=0.75,
        )
        cos_sim = float(np.dot(res_single.det_vec, res_split.det_vec))
        self.assertGreater(cos_sim, 0.995)

    def test_fit_allcov_fisher_lda_and_kmeans_veto_prototypes(self) -> None:
        from beryl.calibration import StreamingMoments, fit_allcov_fisher_lda, fit_kmeans_veto_prototypes

        rng = np.random.default_rng(108)
        dim = 48
        # Nuisance dim 0 has huge stream variance (10x); true target signal sits on dim 1.
        stream = rng.standard_normal((120, dim)) * 0.4
        stream[:, 0] *= 15.0
        sm = StreamingMoments(dim)
        sm.update(stream)

        benign = rng.standard_normal((32, dim)) * 0.4
        pos = rng.standard_normal((32, dim)) * 0.4
        pos[:, 0] += 1.5
        pos[:, 1] += 2.0

        det_sm, dir_sm, d_sm = fit_allcov_fisher_lda(pos, benign, sm, shrinkage=0.10)
        # Low-rank Woodbury path (M=30 < D=48) matches StreamingMoments on same 30 rows.
        sub30 = stream[:30]
        sm30 = StreamingMoments(dim)
        sm30.update(sub30)
        det_w, _, _ = fit_allcov_fisher_lda(pos, benign, sub30, shrinkage=0.20)
        det_m, _, _ = fit_allcov_fisher_lda(pos, benign, sm30, shrinkage=0.20)
        np.testing.assert_allclose(det_w, det_m, atol=1e-5)
        # Whitening against fullstream suppresses nuisance dim 0 relative to true dim 1!
        self.assertGreater(abs(float(det_sm[1])), abs(float(det_sm[0])) * 2.0)
        self.assertGreater(d_sm, 2.0)
        self.assertAlmostEqual(float(np.linalg.norm(dir_sm)), 1.0, places=5)

        # K-means++ multi-prototype veto: two disjoint guardrail clusters (dim 4 vs dim 8).
        g1 = rng.standard_normal((16, dim)) * 0.3
        g1[:, 4] += 4.0
        g2 = rng.standard_normal((16, dim)) * 0.3
        g2[:, 8] += 4.0
        guard = np.vstack([g1, g2])
        v_vecs, b_mus, b_isds = fit_kmeans_veto_prototypes(guard, benign, k_clusters=2)
        self.assertEqual(v_vecs.shape, (2, dim))
        # On every prototype, benign mean Z is ~0 while its targeted guardrail cluster Z is << -2!
        z_benign = ((benign @ v_vecs.T) - b_mus[None, :]) * b_isds[None, :]
        z_guard = ((guard @ v_vecs.T) - b_mus[None, :]) * b_isds[None, :]
        self.assertAlmostEqual(float(np.mean(z_benign)), 0.0, places=3)
        self.assertLess(float(np.max(np.min(z_guard, axis=1))), -2.0)


if __name__ == "__main__":
    unittest.main()
