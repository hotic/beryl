"""Unit tests for BGA3 BGX3 vote-mode consensus, stage mask packing, and BGA2->BGA3 upgrader."""

from __future__ import annotations

from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "calibration") not in sys.path:
    sys.path.insert(0, str(ROOT / "calibration"))

from beryl.format import (  # noqa: E402
    AggGateSpec,
    AxisMode,
    BGASidecar,
    StageMask,
    TokenGate,
    load_bga,
    pack_stage_masks,
    save_bga,
    unpack_stage_masks,
)
from beryl.ops import apply_bga_sequence  # noqa: E402
import upgrade_to_bga3 as upg  # noqa: E402


class TestBGX3AndUpgrade(unittest.TestCase):
    def test_pack_unpack_stage_masks_8_axes(self) -> None:
        masks = [
            StageMask.ALL,
            StageMask.DECODE,
            StageMask.PREFILL,
            StageMask.THINK,
            StageMask.ANSWER,
            StageMask.NONE,
            StageMask.DECODE,
            StageMask.ALL,
        ]
        packed = pack_stage_masks(masks, 8)
        self.assertEqual(unpack_stage_masks(packed, 8), masks)
        self.assertEqual(pack_stage_masks(None, 2), 0x77777777)

    def test_vote_mode_consensus_blocks_single_rogue_site(self) -> None:
        n_layers, n_embd, n_axes = 2, 16, 1
        p4 = np.zeros((4, 1, 4), dtype=np.float32)
        dv = np.zeros((4, 1, n_embd), dtype=np.float32)
        dt = np.zeros((4, 1, n_embd), dtype=np.float32)
        for s in (0, 1, 2):
            p4[s, 0] = [1.0, 0.0, 0.0, 0.5]
            dv[s, 0, 0] = 1.0
            dt[s, 0, 0] = 1.0

        agg = AggGateSpec(
            axis_id=0,
            tap_sites=np.array([0, 1, 2], dtype=np.uint32),
            tap_mu=np.array([0.5, 0.5, 0.5], dtype=np.float32),
            tap_inv_sd=np.array([-1.0, -1.0, -1.0], dtype=np.float32),
            ema_alpha=1.0,
            agg_thresh=1.5,
            k_consec=1,
            decay_rate=1,
        )
        sc = BGASidecar(
            version=3,
            n_layers=n_layers,
            n_embd=n_embd,
            params4=p4,
            dir_v=dv,
            det_v=dt,
            axis_modes=[AxisMode.LINEAR],
            axis_stage_masks=[StageMask.DECODE],
            agg_gates=[agg],
        )

        # Row 0: rogue spike at site 0 ONLY (1 vote <= 1.5 -> 0-ULP blocked across all sites).
        # Row 1: genuine consensus at sites 0 & 1 (2 votes > 1.5 -> opens).
        # Row 2: prefill token with high activation -> stage mask blocks (0-ULP).
        acts = {
            0: np.array([[2.0] + [0.0] * 15, [2.0] + [0.0] * 15, [2.0] + [0.0] * 15], dtype=np.float32),
            1: np.array([[0.0] * 16, [2.0] + [0.0] * 15, [2.0] + [0.0] * 15], dtype=np.float32),
            2: np.array([[0.0] * 16, [0.0] * 16, [2.0] + [0.0] * 15], dtype=np.float32),
        }
        tg = np.array(
            [
                int(TokenGate.ENABLE | TokenGate.IN_ANSWER),
                int(TokenGate.ENABLE | TokenGate.IN_ANSWER),
                int(TokenGate.ENABLE | TokenGate.IN_PREFILL),
            ],
            dtype=np.uint8,
        )
        out_map, seq_stats = apply_bga_sequence(acts, sc, token_gate=tg)
        self.assertEqual(seq_stats.agg_fires_by_axis[0], 2)  # rows 1 & 2 exceed vote count
        # Row 0 blocked by vote consensus; row 2 blocked by DECODE stage mask.
        np.testing.assert_array_equal(out_map[0][0], acts[0][0])
        np.testing.assert_array_equal(out_map[0][2], acts[0][2])
        np.testing.assert_array_equal(out_map[1][2], acts[1][2])
        # Row 1 modified cleanly.
        self.assertAlmostEqual(float(out_map[1][1, 0]), 0.0, places=5)

    def test_upgrade_bga2_to_bga3_full_and_spherical_roundtrip(self) -> None:
        p4 = np.zeros((4, 2, 4), dtype=np.float32)
        dv = np.zeros((4, 2, 16), dtype=np.float32)
        dt = np.zeros((4, 2, 16), dtype=np.float32)
        for s in (0, 1, 2):
            p4[s, 0] = [2.0, 0.2, 0.0, 10.0]
            dv[s, 0, 0] = 1.0
            dt[s, 0, 0] = 4.0  # scaled LDA norm > 1.5
            p4[s, 1] = [1.5, 0.0, 0.0, 1.0]
            dv[s, 1, 1] = 1.0
            dt[s, 1, 1] = 1.0
        bga2 = BGASidecar(version=2, n_layers=2, n_embd=16, params4=p4, dir_v=dv, det_v=dt)
        bga3 = upg.upgrade_sidecar(bga2, stage="decode", min_votes=2, spherical=True)
        self.assertEqual(bga3.version, 3)
        self.assertEqual(bga3.axis_modes, [AxisMode.SPHERICAL, AxisMode.SPHERICAL])
        self.assertEqual(bga3.axis_stage_masks, [StageMask.DECODE, StageMask.DECODE])
        self.assertEqual(len(bga3.agg_gates), 2)
        self.assertEqual(bga3.agg_gates[0].agg_thresh, 1.5)
        self.assertAlmostEqual(float(bga3.params4[0, 0, 1]), 7.5, places=5)  # 0.75 * thresh
        self.assertAlmostEqual(float(bga3.dir_v[0, 0, 0]), -1.0, places=5)   # flipped toward -r

        import tempfile

        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "up.bga"
            save_bga(p, bga3)
            reloaded = load_bga(p)
            self.assertEqual(reloaded.axis_modes, bga3.axis_modes)
            self.assertEqual(reloaded.axis_stage_masks, bga3.axis_stage_masks)
            self.assertEqual(len(reloaded.agg_gates), 2)


if __name__ == "__main__":
    unittest.main()
