"""Wire-format and validation tests for BGA v1 / v2 / v3 sidecars."""

from __future__ import annotations

from pathlib import Path
import struct
import tempfile
import unittest

import numpy as np

from beryl.format import (
    BGA_FLAG_GATE_RELU,
    BGA_FLAG_HAS_DET,
    BGA_FLAG_HAS_EXT,
    BGA_MAGIC_V1,
    AggGateSpec,
    AxisMode,
    BGASidecar,
    StageMask,
    load_bga,
    pack_axis_modes,
    save_bga,
    unpack_axis_modes,
)


class TestBGAFormat(unittest.TestCase):
    def test_axis_mode_bit_packing_8_axes(self) -> None:
        modes = [
            AxisMode.LINEAR,
            AxisMode.SPHERICAL,
            AxisMode.LINEAR_THINK_ONLY,
            AxisMode.SPHERICAL_THINK_ONLY,
            AxisMode.SPHERICAL,
            AxisMode.LINEAR,
            AxisMode.SPHERICAL_THINK_ONLY,
            AxisMode.LINEAR_THINK_ONLY,
        ]
        packed = pack_axis_modes(modes)
        self.assertEqual(unpack_axis_modes(packed, 8), modes)

    def test_bga1_wire_layout_and_roundtrip(self) -> None:
        rng = np.random.default_rng(1)
        n_layers, n_embd = 2, 16
        p4 = rng.standard_normal((4, 1, 4)).astype(np.float32)
        dir_v = rng.standard_normal((4, 1, n_embd)).astype(np.float32)
        det_v = rng.standard_normal((4, 1, n_embd)).astype(np.float32)

        sc = BGASidecar(version=1, n_layers=n_layers, n_embd=n_embd, params4=p4, dir_v=dir_v, det_v=det_v)
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "v1.bga"
            save_bga(path, sc)
            raw = path.read_bytes()
            hdr = struct.unpack_from("<8I", raw, 0)
            self.assertEqual(hdr[0], BGA_MAGIC_V1)
            self.assertEqual(hdr[1], 1)
            self.assertEqual(hdr[2], n_layers)
            self.assertEqual(hdr[3], n_embd)
            self.assertEqual(hdr[4], BGA_FLAG_HAS_DET | BGA_FLAG_GATE_RELU)
            self.assertEqual(hdr[6], 0)
            self.assertEqual(hdr[7], 0)

            loaded = load_bga(path, expected_layers=n_layers, expected_embd=n_embd)
            self.assertEqual(loaded.version, 1)
            self.assertEqual(loaded.n_axes, 1)
            np.testing.assert_array_equal(loaded.params4, p4)
            np.testing.assert_array_equal(loaded.dir_v, dir_v)
            assert loaded.det_v is not None
            np.testing.assert_array_equal(loaded.det_v, det_v)

    def test_bga2_multi_axis_without_det(self) -> None:
        rng = np.random.default_rng(2)
        p4 = rng.standard_normal((6, 3, 4)).astype(np.float32)
        dir_v = rng.standard_normal((6, 3, 32)).astype(np.float32)

        sc = BGASidecar(version=2, n_layers=3, n_embd=32, params4=p4, dir_v=dir_v, det_v=None, gen=7)
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "v2.bga"
            save_bga(path, sc)
            expected_bytes = 32 + (6 * 3 * 4 + 6 * 3 * 32) * 4
            self.assertEqual(path.stat().st_size, expected_bytes)

            loaded = load_bga(path)
            self.assertEqual(loaded.version, 2)
            self.assertEqual(loaded.n_axes, 3)
            self.assertEqual(loaded.gen, 7)
            self.assertFalse(loaded.has_det)
            self.assertIsNone(loaded.det_v)

    def test_bga3_base_compatible_bytes(self) -> None:
        """BGA3 without extension block must match exact 32-byte header + flat tensor layout."""
        p4 = np.zeros((4, 2, 4), dtype=np.float32)
        dir_v = np.zeros((4, 2, 8), dtype=np.float32)
        det_v = np.zeros((4, 2, 8), dtype=np.float32)
        sc = BGASidecar(
            version=3,
            n_layers=2,
            n_embd=8,
            params4=p4,
            dir_v=dir_v,
            det_v=det_v,
            axis_modes=[AxisMode.LINEAR, AxisMode.SPHERICAL_THINK_ONLY],
        )
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "v3_base.bga"
            save_bga(path, sc)
            raw = path.read_bytes()
            hdr = struct.unpack_from("<8I", raw, 0)
            self.assertEqual(hdr[1], 3)
            self.assertEqual(hdr[4] & BGA_FLAG_HAS_EXT, 0)
            self.assertEqual(hdr[6], 2)
            self.assertEqual(hdr[7], (int(AxisMode.SPHERICAL_THINK_ONLY) << 2) | int(AxisMode.LINEAR))
            self.assertEqual(len(raw), 32 + (4 * 2 * 4 + 2 * 4 * 2 * 8) * 4)

            loaded = load_bga(path)
            self.assertEqual(loaded.axis_modes, [AxisMode.LINEAR, AxisMode.SPHERICAL_THINK_ONLY])
            self.assertFalse(loaded.has_extension)

    def test_bga3_8_axes_and_extension_roundtrip(self) -> None:
        rng = np.random.default_rng(3)
        n_layers, n_embd, n_axes = 4, 24, 8
        p4 = rng.standard_normal((8, n_axes, 4)).astype(np.float32)
        dir_v = rng.standard_normal((8, n_axes, n_embd)).astype(np.float32)
        det_v = rng.standard_normal((8, n_axes, n_embd)).astype(np.float32)
        modes = [AxisMode(i % 4) for i in range(n_axes)]
        masks = [
            StageMask.ALL,
            StageMask.THINK,
            StageMask.ANSWER,
            StageMask.PREFILL | StageMask.THINK,
            StageMask.ALL,
            StageMask.THINK | StageMask.ANSWER,
            StageMask.ANSWER,
            StageMask.PREFILL,
        ]
        agg = AggGateSpec(
            axis_id=5,
            tap_sites=np.array([0, 2, 4], dtype=np.uint32),
            tap_mu=np.array([0.1, -0.2, 0.3], dtype=np.float32),
            tap_inv_sd=np.array([0.5, 0.5, 0.5], dtype=np.float32),
            ema_alpha=0.2,
            agg_thresh=1.75,
            k_consec=4,
            decay_rate=2,
        )
        sc = BGASidecar(
            version=3,
            n_layers=n_layers,
            n_embd=n_embd,
            params4=p4,
            dir_v=dir_v,
            det_v=det_v,
            axis_modes=modes,
            axis_stage_masks=masks,
            agg_gates=[agg],
        )
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "v3_ext.bga"
            save_bga(path, sc)
            loaded = load_bga(path)
            self.assertEqual(loaded.n_axes, 8)
            self.assertTrue(loaded.has_extension)
            self.assertEqual(loaded.axis_modes, modes)
            self.assertEqual(loaded.axis_stage_masks, masks)
            self.assertEqual(len(loaded.agg_gates), 1)
            got = loaded.agg_gates[0]
            self.assertEqual(got.axis_id, 5)
            self.assertAlmostEqual(got.ema_alpha, 0.2, places=6)
            self.assertAlmostEqual(got.agg_thresh, 1.75, places=6)
            self.assertEqual(got.k_consec, 4)
            self.assertEqual(got.decay_rate, 2)
            np.testing.assert_array_equal(got.tap_sites, agg.tap_sites)
            np.testing.assert_allclose(got.tap_mu, agg.tap_mu)
            np.testing.assert_allclose(got.tap_inv_sd, agg.tap_inv_sd)

    def test_validation_rejects_invalid_configs(self) -> None:
        p4 = np.zeros((2, 5, 4), dtype=np.float32)
        v = np.zeros((2, 5, 8), dtype=np.float32)
        with self.assertRaises(ValueError):
            BGASidecar(version=2, n_layers=1, n_embd=8, params4=p4, dir_v=v)

        p4_ok = np.zeros((2, 1, 4), dtype=np.float32)
        v_nan = np.full((2, 1, 8), np.nan, dtype=np.float32)
        with self.assertRaises(ValueError):
            BGASidecar(version=2, n_layers=1, n_embd=8, params4=p4_ok, dir_v=v_nan)


if __name__ == "__main__":
    unittest.main()
