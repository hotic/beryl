"""Unit tests for streaming Fisher-LDA, multi-axis orthogonalization, and FPR thresholding."""

from __future__ import annotations

import unittest

import numpy as np

from beryl.calibration import (
    StreamingMoments,
    calibrate_zero_fpr_threshold,
    fit_fisher_lda,
    fit_fisher_lda_arrays,
    orthogonalize_axes,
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


if __name__ == "__main__":
    unittest.main()
