"""Numerical parity, 0-ULP bypass, spherical norm preservation, and EMA gate tests."""

from __future__ import annotations

import math
import unittest

import numpy as np

from beryl.format import AggGateSpec, AxisMode, BGASidecar, StageMask, TokenGate
from beryl.ops import apply_bga_sequence, apply_bga_site, spherical_coeffs


class TestBGAOps(unittest.TestCase):
    def test_zero_ulp_bitwise_bypass(self) -> None:
        """Unmodified tokens (disabled, gate=0, stage mismatch, below thresh) must be 0-ULP identical."""
        n_embd = 32
        p4 = np.zeros((2, 2, 4), dtype=np.float32)
        dir_v = np.zeros((2, 2, n_embd), dtype=np.float32)
        det_v = np.zeros((2, 2, n_embd), dtype=np.float32)

        dir_v[0, 0, 0] = 1.0
        det_v[0, 0, 1] = 1.0
        p4[0, 0] = [1.0, 0.0, 0.0, 2.0]  # linear, fires if y[1] > 2.0

        dir_v[0, 1, 2] = 1.0
        det_v[0, 1, 3] = 1.0
        p4[0, 1] = [0.5, 0.0, 0.0, 2.0]  # spherical think-only, fires if y[3] > 2.0 and IN_THINK

        sc = BGASidecar(
            version=3,
            n_layers=1,
            n_embd=n_embd,
            params4=p4,
            dir_v=dir_v,
            det_v=det_v,
            axis_modes=[AxisMode.LINEAR, AxisMode.SPHERICAL_THINK_ONLY],
        )

        # Include negative zero and tiny subnormal values to verify no hidden rewrite occurs.
        y = np.random.default_rng(11).standard_normal((5, n_embd)).astype(np.float32)
        y[:, 1] = 0.0
        y[:, 3] = 0.0
        y[0, 0] = np.float32(-0.0)
        y[0, 5] = np.float32(1e-40)
        y[1, 1] = 5.0  # would fire axis 0, but token_gate[1] == 0
        y[2, 3] = 5.0  # would fire axis 1, but not IN_THINK
        y[3, 1] = 1.99  # strictly below threshold 2.0
        y[4, 1] = 4.0  # SHOULD fire axis 0
        y[4, 0] = 3.0

        gates = np.array(
            [
                int(TokenGate.ENABLE),
                int(TokenGate.BYPASS),
                int(TokenGate.ENABLE),
                int(TokenGate.ENABLE),
                int(TokenGate.ENABLE),
            ],
            dtype=np.uint8,
        )
        out, st = apply_bga_site(y, sc, site=0, token_gate=gates)
        self.assertEqual(st.n_modified, 1)
        self.assertEqual(st.per_axis_fires, [1, 0])

        # Tokens 0..3 must match bit-for-bit in uint32 representation.
        np.testing.assert_array_equal(out[:4].view(np.uint32), y[:4].view(np.uint32))
        # Token 4 had axis 0 linear projection removed: y[4, 0] -> 3.0 - 1.0 * 3.0 = 0.0.
        self.assertAlmostEqual(float(out[4, 0]), 0.0, places=6)

    def test_spherical_norm_and_angle_exactness(self) -> None:
        rng = np.random.default_rng(22)
        n_embd = 64
        r = rng.standard_normal(n_embd).astype(np.float32)
        r /= np.linalg.norm(r)

        p4 = np.zeros((2, 1, 4), dtype=np.float32)
        dir_v = np.zeros((2, 1, n_embd), dtype=np.float32)
        det_v = np.zeros((2, 1, n_embd), dtype=np.float32)
        dir_v[0, 0] = r
        det_v[0, 0] = r
        p4[0, 0] = [0.2, 0.0, 0.0, -10.0]

        sc = BGASidecar(
            version=3,
            n_layers=1,
            n_embd=n_embd,
            params4=p4,
            dir_v=dir_v,
            det_v=det_v,
            axis_modes=[AxisMode.SPHERICAL],
        )

        y = rng.standard_normal((16, n_embd)).astype(np.float32)
        # Ensure strictly positive projection onto r so every row rotates with raw_theta > 0.
        for i in range(16):
            d = float(np.dot(y[i], r))
            if d < 0.5:
                y[i] += np.float32(0.5 - d) * r

        out, st = apply_bga_site(y, sc, site=0)
        self.assertEqual(st.n_modified, 16)

        norm_in = np.linalg.norm(y.astype(np.float64), axis=1)
        norm_out = np.linalg.norm(out.astype(np.float64), axis=1)
        rel_err = np.abs(norm_out - norm_in) / norm_in
        self.assertLess(float(np.max(rel_err)), 1e-6)

        # Verify exact geodesic rotation angle inside span(y, r).
        for i in range(16):
            dot_r = float(np.dot(y[i], r))
            expected_theta = min(math.pi / 2, 0.2 * max(dot_r, 0.0))
            cos_ang = float(np.dot(y[i], out[i])) / float(norm_in[i] * norm_out[i])
            measured_theta = math.acos(min(1.0, max(-1.0, cos_ang)))
            self.assertAlmostEqual(measured_theta, expected_theta, places=5)

    def test_spherical_coeffs_pole_guard(self) -> None:
        # Parallel vector should cleanly no-op instead of dividing by zero.
        ok, alpha, gamma = spherical_coeffs(tot_r=2.0, tot_y2=4.0, raw_theta=0.5)
        self.assertFalse(ok)
        self.assertEqual((alpha, gamma), (1.0, 0.0))

    def test_stage_mask_answer_only(self) -> None:
        n_embd = 16
        p4 = np.zeros((2, 1, 4), dtype=np.float32)
        dir_v = np.zeros((2, 1, n_embd), dtype=np.float32)
        dir_v[0, 0, 0] = 1.0
        p4[0, 0] = [1.0, 0.0, 0.0, -10.0]

        sc = BGASidecar(
            version=3,
            n_layers=1,
            n_embd=n_embd,
            params4=p4,
            dir_v=dir_v,
            det_v=None,
            axis_modes=[AxisMode.LINEAR],
            axis_stage_masks=[StageMask.ANSWER],
        )

        y = np.ones((3, n_embd), dtype=np.float32) * 2.0
        gates = np.array(
            [
                int(TokenGate.ENABLE | TokenGate.IN_PREFILL),
                int(TokenGate.ENABLE | TokenGate.IN_THINK),
                int(TokenGate.ENABLE | TokenGate.IN_ANSWER),
            ],
            dtype=np.uint8,
        )
        out, st = apply_bga_site(y, sc, site=0, token_gate=gates)
        self.assertEqual(st.n_modified, 1)
        np.testing.assert_array_equal(out[:2].view(np.uint32), y[:2].view(np.uint32))
        self.assertAlmostEqual(float(out[2, 0]), 0.0, places=6)

    def test_multisite_ema_gate_suppresses_borderline_spike(self) -> None:
        n_layers, n_embd = 3, 16
        n_sites = 2 * n_layers
        p4 = np.zeros((n_sites, 1, 4), dtype=np.float32)
        dir_v = np.zeros((n_sites, 1, n_embd), dtype=np.float32)
        det_v = np.zeros((n_sites, 1, n_embd), dtype=np.float32)
        for s in range(n_sites):
            dir_v[s, 0, 0] = 1.0
            det_v[s, 0, 1] = 1.0
        p4[4, 0] = [0.5, 0.0, 0.0, 2.0]

        agg = AggGateSpec(
            axis_id=0,
            tap_sites=np.array([0, 2, 4], dtype=np.uint32),
            tap_mu=np.zeros(3, dtype=np.float32),
            tap_inv_sd=np.full(3, 1.0 / 3.0, dtype=np.float32),
            ema_alpha=0.5,
            agg_thresh=1.5,
            k_consec=3,
            decay_rate=2,
        )
        sc = BGASidecar(
            version=3,
            n_layers=n_layers,
            n_embd=n_embd,
            params4=p4,
            dir_v=dir_v,
            det_v=det_v,
            axis_modes=[AxisMode.SPHERICAL],
            agg_gates=[agg],
        )

        # Benign stream with a single-site isolated spike at token 5: must NOT trigger.
        acts_benign = {s: np.zeros((16, n_embd), dtype=np.float32) for s in range(n_sites)}
        acts_benign[4][5, 1] = 5.0
        acts_benign[4][5, 0] = 2.0
        out_b, st_b = apply_bga_sequence(acts_benign, sc)
        self.assertEqual(st_b.total_site_modifications, 0)
        np.testing.assert_array_equal(out_b[4].view(np.uint32), acts_benign[4].view(np.uint32))

        # Sustained multi-layer target episode at tokens 6..12: MUST trigger.
        acts_target = {s: np.zeros((16, n_embd), dtype=np.float32) for s in range(n_sites)}
        for s in (0, 2, 4):
            acts_target[s][6:12, 1] = 3.0
            acts_target[s][6:12, 0] = 2.0
            acts_target[s][6:12, 2] = 1.0
        _, st_t = apply_bga_sequence(acts_target, sc)
        self.assertGreater(st_t.site_stats[4].n_modified, 0)


if __name__ == "__main__":
    unittest.main()
