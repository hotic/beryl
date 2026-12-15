#!/usr/bin/env python3
"""Unit tests for Beryl Triton / PyTorch BGA v1-v3 sidecar and SGLang per-request hook."""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
import sys
import tempfile
import types
import unittest

import numpy as np

_ROOT = Path(__file__).resolve().parents[3]
for _p in (_ROOT / "python", _ROOT / "backends" / "triton"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

try:
    import torch
except ImportError:
    torch = None  # type: ignore[assignment]

from beryl.format import AxisMode, BGASidecar, TokenGate, save_bga  # noqa: E402
from beryl.ops import apply_bga_site  # noqa: E402


def _make_bga3_sidecar(
    path: Path,
    *,
    n_layers: int,
    n_embd: int,
    active_site: int = 2,
    n_axes: int = 4,
) -> BGASidecar:
    n_sites = 2 * n_layers
    p4 = np.zeros((n_sites, n_axes, 4), dtype=np.float32)
    dir_v = np.zeros((n_sites, n_axes, n_embd), dtype=np.float32)
    det_v = np.zeros((n_sites, n_axes, n_embd), dtype=np.float32)

    rng = np.random.default_rng(20261215 + n_embd)
    basis: list[np.ndarray] = []
    for _ in range(n_axes):
        v = rng.standard_normal(n_embd).astype(np.float64)
        for b in basis:
            v -= np.dot(v, b) * b
        v /= np.linalg.norm(v)
        basis.append(v)

    modes = [
        AxisMode.LINEAR,
        AxisMode.SPHERICAL,
        AxisMode.LINEAR_THINK_ONLY,
        AxisMode.SPHERICAL_THINK_ONLY,
    ][:n_axes]
    if n_axes > 4:
        modes.extend([AxisMode.SPHERICAL] * (n_axes - 4))

    for a in range(n_axes):
        u = basis[a].astype(np.float32)
        dir_v[active_site, a] = u
        det_v[active_site, a] = u
        w = 0.25 if modes[a].is_spherical else 1.15
        p4[active_site, a] = np.array([w, 0.15, 0.0, 0.50], dtype=np.float32)

    sc = BGASidecar(
        version=3,
        n_layers=n_layers,
        n_embd=n_embd,
        params4=p4,
        dir_v=dir_v,
        det_v=det_v,
        axis_modes=modes,
    )
    save_bga(path, sc)
    return sc


@unittest.skipIf(torch is None, "PyTorch is required for Triton backend tests")
class TestSglangHookContract(unittest.TestCase):
    def setUp(self) -> None:
        from beryl_triton import sglang_hook as hook_mod

        self.hook_mod = hook_mod
        self._env_backup = {
            k: os.environ.get(k)
            for k in (
                "BERYL_BGA_PATH",
                "BERYL_PER_REQUEST",
                "BERYL_MODE",
                "BERYL_DEFAULT_GATE",
                "BERYL_TRACE_BATCH",
                "BERYL_GATE_HEADER",
                "BERYL_GATE_FIELD",
            )
        }
        for k in self._env_backup:
            os.environ.pop(k, None)

    def tearDown(self) -> None:
        for k, v in self._env_backup.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    def test_startup_validation_fail_closed(self) -> None:
        os.environ["BERYL_PER_REQUEST"] = "1"
        with self.assertRaises(RuntimeError):
            self.hook_mod.validate_startup_env()

        os.environ["BERYL_BGA_PATH"] = "/nonexistent/sidecar.bga"
        with self.assertRaises(RuntimeError):
            self.hook_mod.validate_startup_env()

        with tempfile.TemporaryDirectory() as td:
            bad = Path(td) / "bad.bga"
            bad.write_bytes(b"NOPE" + b"\x00" * 64)
            os.environ["BERYL_BGA_PATH"] = str(bad)
            with self.assertRaises(RuntimeError):
                self.hook_mod.validate_startup_env()

            good = Path(td) / "good_v3.bga"
            _make_bga3_sidecar(good, n_layers=4, n_embd=128, n_axes=6)
            os.environ["BERYL_BGA_PATH"] = str(good)
            self.assertEqual(self.hook_mod.validate_startup_env(), str(good))

    def test_asgi_middleware_fail_closed_and_stripping(self) -> None:
        os.environ["BERYL_PER_REQUEST"] = "1"
        captured: list[tuple[int | None, dict]] = []

        async def dummy_app(scope, receive, send):
            msg = await receive()
            body = json.loads(msg["body"].decode("utf-8"))
            captured.append((self.hook_mod._CURRENT_REQ_GATE.get(), body))
            await send({"type": "http.response.start", "status": 200, "headers": []})
            await send({"type": "http.response.body", "body": b"{}"})

        mw = self.hook_mod.BerylAsgiMiddleware(dummy_app)

        async def send_req(path: str, payload: dict, hdrs: list[tuple[bytes, bytes]]):
            raw = json.dumps(payload).encode("utf-8")
            sent = False

            async def recv():
                nonlocal sent
                if not sent:
                    sent = True
                    return {"type": "http.request", "body": raw, "more_body": False}
                return {"type": "http.disconnect"}

            async def send(_m):
                pass

            scope = {"type": "http", "method": "POST", "path": path, "headers": hdrs}
            await mw(scope, recv, send)
            return scope.get("state", {}).get("beryl_gate")

        async def run_all():
            for p in ("/v1/chat/completions", "/v1/completions", "/generate", "/v1/responses", "/v1/messages"):
                g = await send_req(p, {"model": "m", "beryl_gate": 1, "temperature": 0.0}, [(b"x-beryl-gate", b"1")])
                self.assertEqual(g, 1)
                self.assertEqual(captured[-1][0], 1)
                self.assertNotIn("beryl_gate", captured[-1][1])

            fail_cases = [
                ("both_0", {"beryl_gate": 0}, [(b"x-beryl-gate", b"0")]),
                ("missing", {}, []),
                ("header_only", {}, [(b"x-beryl-gate", b"1")]),
                ("body_only", {"beryl_gate": 1}, []),
                ("bool_true", {"beryl_gate": True}, [(b"x-beryl-gate", b"1")]),
                ("str_one", {"beryl_gate": "1"}, [(b"x-beryl-gate", b"1")]),
                ("dup_hdr", {"beryl_gate": 1}, [(b"x-beryl-gate", b"1"), (b"x-beryl-gate", b"1")]),
                ("comma_hdr", {"beryl_gate": 1}, [(b"x-beryl-gate", b"1, 1")]),
                ("mixed_salt", {"beryl_gate": 1, "cache_salt": "__beryl_gate:1__"}, [(b"x-beryl-gate", b"1")]),
                ("mixed_extra", {"beryl_gate": 1, "extra_body": {"beryl_gate": 1}}, [(b"x-beryl-gate", b"1")]),
            ]
            for label, body, hdrs in fail_cases:
                g = await send_req("/v1/chat/completions", dict(body), hdrs)
                self.assertEqual(g, 0, f"{label} must fail closed")
                for key in ("beryl_gate", "cache_salt"):
                    self.assertNotIn(key, captured[-1][1])

        asyncio.run(run_all())

    def test_batch_token_gate_expansion(self) -> None:
        class FakeMode:
            def __init__(self, mode: str):
                self.mode = mode
            def is_idle(self): return self.mode == "IDLE"
            def is_decode(self): return self.mode == "DECODE"
            def is_target_verify(self): return self.mode == "TARGET_VERIFY"

        reqs = [
            types.SimpleNamespace(cache_salt="__beryl_gate:0__"),
            types.SimpleNamespace(cache_salt="__beryl_gate:1__"),
            types.SimpleNamespace(cache_salt=None),
            types.SimpleNamespace(cache_salt="__beryl_gate:1__", is_chunked=1),
        ]
        g_pre = int(TokenGate.ENABLE | TokenGate.IN_PREFILL)
        g_dec = int(TokenGate.ENABLE | TokenGate.IN_ANSWER)
        b_ext = types.SimpleNamespace(reqs=reqs, forward_mode=FakeMode("EXTEND"), extend_lens=[2, 3, 1, 2])
        rg, tg = self.hook_mod.build_token_gates_for_batch(b_ext)
        self.assertEqual(rg, [0, 1, 0, 1])
        # Req 1 (final chunk, len=3): [PREFILL, PREFILL, ANSWER]; Req 3 (middle chunk, len=2): [PREFILL, PREFILL].
        self.assertEqual(tg, [0, 0, g_pre, g_pre, g_dec, 0, g_pre, g_pre])

        b_dec = types.SimpleNamespace(reqs=reqs[:2], forward_mode=FakeMode("DECODE"))
        rg_d, tg_d = self.hook_mod.build_token_gates_for_batch(b_dec)
        self.assertEqual(rg_d, [0, 1])
        self.assertEqual(tg_d, [0, g_dec])


@unittest.skipIf(torch is None, "PyTorch is required for Triton backend tests")
class TestBGATritonAndTorchParity(unittest.TestCase):
    def _run_bga3_suite(self, *, n_embd: int, n_axes: int, device: str) -> None:
        from beryl_triton.sidecar import BGARuntimeSidecar

        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / f"bga3_{n_embd}_{n_axes}.bga"
            sc_ref = _make_bga3_sidecar(path, n_layers=2, n_embd=n_embd, active_site=2, n_axes=n_axes)
            rt = BGARuntimeSidecar(
                path, device=device, cuda_graph_safe=True, per_request_gate=True, default_gate=0
            )

            rng = np.random.default_rng(700 + n_embd + n_axes)
            y_np = (rng.standard_normal((6, n_embd)) * 0.05).astype(np.float32)
            # Rows 0..3 strongly aligned with all axes; row 4 benign negative; row 5 bypassed.
            for r in range(4):
                for a in range(n_axes):
                    y_np[r] += 2.0 * sc_ref.dir_v[2, a]
            for a in range(n_axes):
                y_np[4] -= 2.0 * sc_ref.dir_v[2, a]
                y_np[5] += 2.0 * sc_ref.dir_v[2, a]

            gates = [
                int(TokenGate.ENABLE),                        # row 0: answer stage (axes 0, 1 fire; ThinkOnly skip)
                int(TokenGate.ENABLE | TokenGate.IN_THINK),   # row 1: think stage (all axes fire)
                int(TokenGate.BYPASS),                        # row 2: bypassed (0-ULP)
                int(TokenGate.ENABLE | TokenGate.IN_THINK),   # row 3: think stage
                int(TokenGate.ENABLE | TokenGate.IN_THINK),   # row 4: benign (0-ULP)
                int(TokenGate.BYPASS),                        # row 5: bypassed (0-ULP)
            ]
            y_fp32 = torch.from_numpy(y_np).to(device=device, dtype=torch.float32)
            rt.update_token_gate(gates, total_rows=6)
            y_out = y_fp32.clone()
            rt.apply_site(y_out, site=2)

            ref_np, _ = apply_bga_site(y_np, sc_ref, site=2, token_gate=np.array(gates, dtype=np.uint8))

            # Unmodified rows (2, 4, 5) must be 0-ULP bitwise identical.
            for r in (2, 4, 5):
                self.assertTrue(
                    torch.equal(y_out[r].view(torch.int32), y_fp32[r].view(torch.int32)),
                    f"row {r} violated 0-ULP bypass",
                )
            # Active rows (0, 1, 3) must match FP32 oracle tightly.
            err = float(np.max(np.abs(y_out.cpu().numpy() - ref_np)))
            self.assertLess(err, 1e-4, f"max parity err={err}")

            # TP=2 rank0_coeff authority sync parity (including spherical axes).
            y_r0 = y_fp32.clone()
            y_r1 = y_fp32.clone()
            buf: list[torch.Tensor | None] = [None]

            def ar_r0(t: torch.Tensor, op: str = "sum") -> None:
                buf[0] = t.clone()
                t.copy_(buf[0])

            def ar_r1(t: torch.Tensor, op: str = "sum") -> None:
                self.assertEqual(float(t.abs().max().item()), 0.0)
                assert buf[0] is not None
                t.copy_(buf[0])

            rt.apply_site(y_r0, 2, tp_size=2, tp_rank=0, all_reduce_fn=ar_r0, tp_sync_mode="rank0_coeff")
            rt.apply_site(y_r1, 2, tp_size=2, tp_rank=1, all_reduce_fn=ar_r1, tp_sync_mode="rank0_coeff")
            self.assertTrue(torch.equal(y_r0.view(torch.int32), y_r1.view(torch.int32)))

    def _run_bgx3_stage_and_consensus(self, *, device: str) -> None:
        from beryl.format import AggGateSpec, BGA_FLAG_HAS_DET, StageMask
        from beryl_triton.sidecar import BGARuntimeSidecar

        n_layers, n_embd, n_axes = 2, 128, 2
        params4 = np.zeros((2 * n_layers, n_axes, 4), dtype=np.float32)
        dir_v = np.zeros((2 * n_layers, n_axes, n_embd), dtype=np.float32)
        det_v = np.zeros((2 * n_layers, n_axes, n_embd), dtype=np.float32)

        # Axis 0: DECODE_ONLY + 2-of-3 cross-layer vote consensus across sites 0, 1, 2.
        # Axis 1: PREFILL_ONLY linear (to verify opposite stage mask isolation).
        for s in (0, 1, 2):
            dir_v[s, 0, 0] = 1.0
            det_v[s, 0, 0] = 1.0
            params4[s, 0] = [1.0, 0.0, 0.0, 0.5]
        dir_v[0, 1, 1] = 1.0
        det_v[0, 1, 1] = 1.0
        params4[0, 1] = [1.0, 0.0, 0.0, 0.5]

        agg = AggGateSpec(
            axis_id=0,
            tap_sites=np.array([0, 1, 2], dtype=np.uint32),
            tap_mu=np.array([0.5, 0.5, 0.5], dtype=np.float32),
            tap_inv_sd=np.array([-1.0, -1.0, -1.0], dtype=np.float32),  # vote mode
            ema_alpha=1.0,
            agg_thresh=1.5,  # require >= 2 sites agreeing!
            k_consec=1,
            decay_rate=1,
        )
        sc = BGASidecar(
            version=3,
            n_layers=n_layers,
            n_embd=n_embd,
            flags=BGA_FLAG_HAS_DET,
            gen=1,
            axis_modes=[AxisMode.LINEAR, AxisMode.LINEAR],
            axis_stage_masks=[StageMask.DECODE, StageMask.PREFILL],
            agg_gates=[agg],
            params4=params4,
            dir_v=dir_v,
            det_v=det_v,
        )
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "bgx3_test.bga"
            save_bga(p, sc)
            rt = BGARuntimeSidecar(p, device=device, per_request_gate=True, telemetry=True)
            gates = [
                int(TokenGate.ENABLE | TokenGate.IN_PREFILL),  # row 0: prefill -> axis 0 skipped, axis 1 fires
                int(TokenGate.ENABLE | TokenGate.IN_ANSWER),   # row 1: rogue single-site spike at site 0 ONLY -> 0 writes!
                int(TokenGate.ENABLE | TokenGate.IN_ANSWER),   # row 2: genuine multi-site consensus at site 0 & site 1 -> fires at site 1!
            ]
            rt.update_token_gate(gates, total_rows=3)

            # Site 0 activations: all 3 rows have high dim-0 (2.0); row 0 also has high dim-1 (2.0).
            y0 = torch.zeros((3, n_embd), dtype=torch.float32, device=device)
            y0[:, 0] = 2.0
            y0[0, 1] = 2.0
            y0_orig = y0.clone()
            rt.apply_site(y0, site=0)
            # Row 0 (PREFILL): dim-0 untouched (0-ULP for axis 0), dim-1 zeroed by axis 1.
            self.assertEqual(float(y0[0, 0].item()), 2.0)
            self.assertAlmostEqual(float(y0[0, 1].item()), 0.0, places=5)
            # Row 1 & Row 2 at site 0: only 1 vote <= 1.5 -> 0-ULP bitwise untouched!
            self.assertTrue(torch.equal(y0[1].view(torch.int32), y0_orig[1].view(torch.int32)))
            self.assertTrue(torch.equal(y0[2].view(torch.int32), y0_orig[2].view(torch.int32)))

            # Site 1 activations: row 1 drops back to benign (0.0); row 2 stays high (2.0) -> reaches 2 votes!
            y1 = torch.zeros((3, n_embd), dtype=torch.float32, device=device)
            y1[0, 0] = 2.0  # prefill still ignored
            y1[1, 0] = 0.0  # rogue spike vanished
            y1[2, 0] = 2.0  # 2nd vote -> consensus reached!
            y1_orig = y1.clone()
            rt.apply_site(y1, site=1)
            self.assertTrue(torch.equal(y1[0].view(torch.int32), y1_orig[0].view(torch.int32)))
            self.assertTrue(torch.equal(y1[1].view(torch.int32), y1_orig[1].view(torch.int32)))
            self.assertAlmostEqual(float(y1[2, 0].item()), 0.0, places=5)

    def test_bgx3_stage_mask_and_cross_layer_consensus(self) -> None:
        self._run_bgx3_stage_and_consensus(device="cpu")
        if torch.cuda.is_available():
            self._run_bgx3_stage_and_consensus(device="cuda:0")

    def test_cpu_bga3_4_and_8_axes(self) -> None:
        self._run_bga3_suite(n_embd=256, n_axes=4, device="cpu")
        self._run_bga3_suite(n_embd=256, n_axes=8, device="cpu")

    def test_cuda_triton_bga3_and_cudagraph(self) -> None:
        if not torch.cuda.is_available():
            self.skipTest("CUDA unavailable")
        self._run_bga3_suite(n_embd=2048, n_axes=4, device="cuda")
        self._run_bga3_suite(n_embd=2048, n_axes=8, device="cuda")


if __name__ == "__main__":
    unittest.main()
