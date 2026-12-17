"""Unit and Apple Silicon Metal GPU parity tests for Beryl MLX backend (mlx-lm & oMLX)."""

from __future__ import annotations

import asyncio
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from beryl.format import (
    AggGateSpec,
    AxisMode,
    BGA_FLAG_GATE_RELU,
    BGA_FLAG_HAS_DET,
    BGA_FLAG_HAS_EXT,
    BGASidecar,
    StageMask,
    TokenGate,
    save_bga,
)
from beryl.ops import apply_bga_site
from beryl_mlx import (
    BerylOMLXMiddleware,
    MLXBgaSidecar,
    attach_mlx_model,
    detach_mlx_model,
    parse_bga_map,
    reset_request_gate,
    reset_request_in_think,
    resolve_sidecar_for_model,
    set_request_gate,
    set_request_in_think,
)
from beryl_mlx.omlx_integration import _wrap_compute_block_hash


def _make_bgx3_sidecar(n_layers: int = 2, hidden: int = 64) -> BGASidecar:
    """Create a 2-axis BGX3 sidecar exercising vote consensus, StageMask, and spherical rotation."""
    n_sites = 2 * n_layers
    n_axes = 2
    params4 = np.zeros((n_sites, n_axes, 4), dtype=np.float32)
    dir_v = np.zeros((n_sites, n_axes, hidden), dtype=np.float32)
    det_v = np.zeros((n_sites, n_axes, hidden), dtype=np.float32)

    # Axis 0: LINEAR, ALL stages, vote consensus 2-of-3 across sites (0, 1, 2) -> steers at site 2.
    params4[2, 0] = [1.0, 0.0, 0.0, 0.5]
    for s in (0, 1, 2):
        dir_v[s, 0, 0] = 1.0
        det_v[s, 0, 0] = 1.0

    # Axis 1: SPHERICAL, THINK stage only, steers at site 3.
    params4[3, 1] = [0.5, 0.0, 0.0, 0.5]
    dir_v[3, 1, 1] = 1.0
    det_v[3, 1, 1] = 1.0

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

    return BGASidecar(
        version=3,
        n_layers=n_layers,
        n_embd=hidden,
        params4=params4,
        dir_v=dir_v,
        det_v=det_v,
        flags=BGA_FLAG_HAS_DET | BGA_FLAG_GATE_RELU | BGA_FLAG_HAS_EXT,
        gen=1,
        axis_modes=[AxisMode.LINEAR, AxisMode.SPHERICAL],
        axis_stage_masks=[StageMask.ALL, StageMask.THINK],
        agg_gates=[agg],
    )


class _DummyAttn(nn.Module):
    def __init__(self, hidden: int):
        super().__init__()
        self.o_proj = nn.Linear(hidden, hidden, bias=False)

    def __call__(self, x, mask=None, cache=None):
        return self.o_proj(x)


class _DummyMLP(nn.Module):
    def __init__(self, hidden: int):
        super().__init__()
        self.down_proj = nn.Linear(hidden, hidden, bias=False)

    def __call__(self, x):
        return self.down_proj(x)


class _DummyBlock(nn.Module):
    def __init__(self, hidden: int):
        super().__init__()
        self.self_attn = _DummyAttn(hidden)
        self.mlp = _DummyMLP(hidden)

    def __call__(self, x, mask=None, cache=None):
        h = x + self.self_attn(x, mask=mask, cache=cache)
        return h + self.mlp(h)


class _DummyInner(nn.Module):
    def __init__(self, n_layers: int, hidden: int):
        super().__init__()
        self.layers = [_DummyBlock(hidden) for _ in range(n_layers)]


class _DummyModel(nn.Module):
    def __init__(self, n_layers: int, hidden: int):
        super().__init__()
        self.args = type("Args", (), {"hidden_size": hidden, "num_hidden_layers": n_layers})()
        self.model = _DummyInner(n_layers, hidden)

    def __call__(self, x):
        for layer in self.model.layers:
            x = layer(x)
        return x


class TestMLXBga3(unittest.TestCase):
    def test_metal_and_pure_parity_against_golden_oracle_f32(self) -> None:
        sc = _make_bgx3_sidecar(n_layers=2, hidden=64)
        for force_pure in (False, True):
            mlx_sc = MLXBgaSidecar(sc, force_pure=force_pure)
            x0 = np.zeros((4, 64), dtype=np.float32)
            x0[:, 2] = 3.0
            x0[:, 3] = -0.0  # negative-zero 0-ULP canary
            x0[0, 0] = 2.0  # row 0: triggers all 3 taps -> fires axis 0 at site 2; stage-masked at site 3
            x0[0, 1] = 1.5
            x0[1, 0] = 0.1  # row 1: misses taps 0 & 1 -> vetoed at site 2; fires spherical axis 1 at site 3
            x0[1, 1] = 1.2
            x0[2, 0] = 0.2  # row 2: benign
            x0[3, 0] = 5.0  # row 3: bypassed

            tg_np = np.array(
                [
                    int(TokenGate.ENABLE | TokenGate.IN_ANSWER),
                    int(TokenGate.ENABLE | TokenGate.IN_THINK),
                    int(TokenGate.ENABLE | TokenGate.IN_ANSWER),
                    0,
                ],
                dtype=np.uint8,
            )
            tg_mx = mx.array(tg_np)

            # Sites 0 & 1 (tap-only)
            y = mx.array(x0)
            y = mlx_sc.apply(y, 0, token_gate=tg_mx)
            y = mlx_sc.apply(y, 1, token_gate=tg_mx)
            mx.eval(y)

            # Inject single-site spike on row 1 at site 2 (only 1/3 votes -> consensus must veto!)
            y_np = np.array(y)
            y_np[1, 0] = 2.0
            row1_before_bits = y_np[1].view(np.uint32).copy()
            y = mx.array(y_np)

            y = mlx_sc.apply(y, 2, token_gate=tg_mx)
            mx.eval(y)
            y_s2 = np.array(y)

            # Compare site 2 steering on row 0 with beryl.ops reference (where site 2 linear fires).
            ref_s2, _ = apply_bga_site(y_np[0:1], sc, site=2, token_gate=tg_np[0:1])
            np.testing.assert_allclose(y_s2[0:1], ref_s2, atol=1e-5, rtol=1e-5)
            # Row 1 consensus veto must be 0-ULP bitwise identical (including -0.0 canary).
            np.testing.assert_array_equal(y_s2[1].view(np.uint32), row1_before_bits)

            # Site 3: axis 1 SPHERICAL + THINK only
            row0_before_s3 = y_s2[0].view(np.uint32).copy()
            y = mlx_sc.apply(y, 3, token_gate=tg_mx)
            mx.eval(y)
            y_s3 = np.array(y)

            # Row 0 (ANSWER) must be 0-ULP untouched at site 3.
            np.testing.assert_array_equal(y_s3[0].view(np.uint32), row0_before_s3)

            # Row 1 (THINK) spherical rotation must match golden oracle & preserve norm < 1e-6.
            ref_s3, _ = apply_bga_site(y_s2[1:2], sc, site=3, token_gate=tg_np[1:2])
            np.testing.assert_allclose(y_s3[1:2], ref_s3, atol=1e-5, rtol=1e-5)
            n_before = float(np.linalg.norm(y_s2[1]))
            n_after = float(np.linalg.norm(y_s3[1]))
            self.assertLess(abs(n_after - n_before) / n_before, 1e-6)

            # Rows 2 & 3 (benign & bypass) must preserve exact -0.0 (0x80000000).
            for r in (2, 3):
                self.assertEqual(int(y_s3[r, 3].view(np.uint32)), 0x80000000)

    def test_bf16_and_f16_zero_ulp_bitwise_canary(self) -> None:
        sc = _make_bgx3_sidecar(n_layers=2, hidden=64)
        mlx_sc = MLXBgaSidecar(sc, force_pure=False)
        for dtype in (mx.bfloat16, mx.float16):
            raw = np.zeros((2, 64), dtype=np.float32)
            raw[:, 2] = 1.5
            raw[:, 3] = -0.0
            raw[0, 0] = 0.2  # benign (below thresh 0.5)
            raw[1, 0] = 4.0  # bypassed
            x = mx.array(raw, dtype=dtype)
            tg = mx.array([int(TokenGate.ENABLE | TokenGate.IN_ANSWER), 0], dtype=mx.uint8)
            mlx_sc.reset_forward()
            y = mlx_sc.apply(x, 0, token_gate=tg)
            y = mlx_sc.apply(y, 1, token_gate=tg)
            y = mlx_sc.apply(y, 2, token_gate=tg)
            mx.eval(y)
            self.assertEqual(x.view(mx.uint16).tolist(), y.view(mx.uint16).tolist())
            self.assertEqual(y.view(mx.uint16)[0, 3].item(), 0x8000)

    def test_dynamic_subclass_attach_preserves_isinstance_and_param_keys(self) -> None:
        sc = _make_bgx3_sidecar(n_layers=2, hidden=32)
        mlx_sc = MLXBgaSidecar(sc)
        model = _DummyModel(n_layers=2, hidden=32)

        # Set linear weights to identity so sublayer outputs are deterministic.
        eye = mx.eye(32, dtype=mx.float32)
        for blk in model.model.layers:
            blk.self_attn.o_proj.weight = eye
            blk.mlp.down_proj.weight = eye

        from mlx.utils import tree_flatten

        keys_before = [k for k, _ in tree_flatten(model.parameters())]
        n_hooked = attach_mlx_model(model, mlx_sc, model_name="test-qwen3")
        self.assertEqual(n_hooked, 4)
        keys_after = [k for k, _ in tree_flatten(model.parameters())]
        self.assertEqual(keys_before, keys_after)
        self.assertIsInstance(model.model.layers[0].self_attn, _DummyAttn)
        self.assertIsInstance(model.model.layers[1].mlp, _DummyMLP)

        # Forward with gate=0 vs gate=1 (per-request toggle).
        mlx_sc.per_request = True
        x = mx.zeros((1, 1, 32), dtype=mx.float32)
        x = mx.concatenate([mx.array([[[2.0]]]), x[:, :, 1:]], axis=-1)

        t0 = set_request_gate(0)
        try:
            y_off = model(x)
            mx.eval(y_off)
        finally:
            reset_request_gate(t0)

        t1 = set_request_gate(1)
        try:
            y_on = model(x)
            mx.eval(y_on)
        finally:
            reset_request_gate(t1)

        # Axis 0 fires at site 2 when gate=1, reducing dim-0 component compared to gate=0.
        self.assertGreater(float(y_off[0, 0, 0].item()), float(y_on[0, 0, 0].item()) + 1.0)

        # Detach restores exact original classes.
        detach_mlx_model(model)
        self.assertIs(type(model.model.layers[0].self_attn), _DummyAttn)
        self.assertIs(type(model.model.layers[0]), _DummyBlock)

    def test_multimodel_map_and_shape_guard(self) -> None:
        sc = _make_bgx3_sidecar(n_layers=2, hidden=32)
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "m2x32.bga"
            save_bga(p, sc)
            m_match = _DummyModel(n_layers=2, hidden=32)
            m_embed = _DummyModel(n_layers=6, hidden=128)  # non-matching embedding model

            # Single BERYL_BGA_PATH matches 2x32 and safely skips 6x128.
            self.assertEqual(resolve_sidecar_for_model(m_match, bga_path=str(p), bga_map={}), p)
            self.assertIsNone(resolve_sidecar_for_model(m_embed, bga_path=str(p), bga_map={}))

            # BERYL_BGA_MAP string and JSON file parsing.
            parsed = parse_bga_map(f"Qwen3={p},Other=/nonexistent.bga")
            self.assertEqual(parsed["Qwen3"], str(p))
            self.assertEqual(
                resolve_sidecar_for_model(m_match, model_name="mlx-community/Qwen3-4B", bga_path="", bga_map=parsed),
                p,
            )

    def test_omlx_prefix_cache_salting_and_fail_closed_middleware(self) -> None:
        sc_a = _make_bgx3_sidecar(n_layers=2, hidden=32)
        sc_b = _make_bgx3_sidecar(n_layers=2, hidden=32)
        sc_b.params4[2, 0, 0] = 0.75  # distinct sidecar weights -> distinct digest

        mlx_a = MLXBgaSidecar(sc_a, per_request=True, default_enabled=True)
        model = _DummyModel(n_layers=2, hidden=32)
        attach_mlx_model(model, mlx_a, model_name="omlx-test-model")

        def dummy_compute_block_hash(parent_hash, token_ids, extra_keys=None, model_name=None):
            h = hashlib.sha256()
            if model_name:
                h.update(model_name.encode())
            h.update(repr(token_ids).encode())
            if extra_keys:
                h.update(repr(extra_keys).encode())
            return h.digest()

        wrapped = _wrap_compute_block_hash(dummy_compute_block_hash)

        t0 = set_request_gate(0)
        try:
            h_g0 = wrapped(None, [1, 2, 3], model_name="omlx-test-model")
        finally:
            reset_request_gate(t0)

        t1 = set_request_gate(1)
        try:
            h_g1_a = wrapped(None, [1, 2, 3], model_name="omlx-test-model")
            h_g1_a2 = wrapped(None, [1, 2, 3], model_name="omlx-test-model")
        finally:
            reset_request_gate(t1)

        self.assertNotEqual(h_g0, h_g1_a)
        self.assertEqual(h_g1_a, h_g1_a2)

        # Different sidecar digest produces a different cache hash under gate=1.
        mlx_b = MLXBgaSidecar(sc_b, per_request=True, default_enabled=True)
        attach_mlx_model(model, mlx_b, model_name="omlx-test-model")
        t1b = set_request_gate(1)
        try:
            h_g1_b = wrapped(None, [1, 2, 3], model_name="omlx-test-model")
        finally:
            reset_request_gate(t1b)
        self.assertNotEqual(h_g1_a, h_g1_b)

        # Test fail-closed ASGI middleware.
        observed: dict[str, object] = {}

        async def downstream(scope, receive, send):
            msg = await receive()
            observed["gate"] = None
            from beryl_mlx import get_request_gate

            observed["gate"] = get_request_gate()
            observed["body"] = json.loads(msg["body"].decode("utf-8"))
            await send({"type": "http.response.start", "status": 200, "headers": []})
            await send({"type": "http.response.body", "body": b"{}"})

        mw = BerylOMLXMiddleware(downstream)

        async def run_req(headers, body_obj):
            sent = []
            raw = json.dumps(body_obj).encode("utf-8")
            done = False

            async def recv():
                nonlocal done
                if not done:
                    done = True
                    return {"type": "http.request", "body": raw, "more_body": False}
                return {"type": "http.disconnect"}

            async def send(msg):
                sent.append(msg)

            scope = {"type": "http", "method": "POST", "path": "/v1/chat/completions", "headers": headers}
            await mw(scope, recv, send)
            return sent[0]["status"]

        # Valid body beryl_gate stripped before Pydantic.
        st = asyncio.run(run_req([], {"model": "m", "messages": [], "beryl_gate": 1}))
        self.assertEqual(st, 200)
        self.assertEqual(observed["gate"], 1)
        self.assertNotIn("beryl_gate", observed["body"])

        # Boolean beryl_gate rejected 400.
        st_bool = asyncio.run(run_req([], {"model": "m", "beryl_gate": True}))
        self.assertEqual(st_bool, 400)

        # Conflicting header & body rejected 400.
        st_conflict = asyncio.run(
            run_req([(b"x-beryl-gate", b"0")], {"model": "m", "beryl_gate": 1})
        )
        self.assertEqual(st_conflict, 400)

        # Duplicate header rejected 400.
        st_dup = asyncio.run(
            run_req([(b"x-beryl-gate", b"0"), (b"x-beryl-gate", b"1")], {"model": "m"})
        )
        self.assertEqual(st_dup, 400)

        # Ensure THINK ContextVar resets cleanly.
        tt = set_request_in_think(True)
        reset_request_in_think(tt)

    def test_continuous_batch_mixed_row_gates(self) -> None:
        from beryl_mlx.sidecar import reset_batch_row_gates, set_batch_row_gates

        sc = _make_bgx3_sidecar(n_layers=2, hidden=32)
        mlx_sc = MLXBgaSidecar(sc, per_request=True, default_enabled=False)
        model = _DummyModel(n_layers=2, hidden=32)
        eye = mx.eye(32, dtype=mx.float32)
        for blk in model.model.layers:
            blk.self_attn.o_proj.weight = eye
            blk.mlp.down_proj.weight = eye
        attach_mlx_model(model, mlx_sc, model_name="batch-mixed")

        # Batch B=2, T=1: identical strong input on both rows, but row 0 gate=0 and row 1 gate=1!
        x = mx.zeros((2, 1, 32), dtype=mx.float32)
        x = mx.concatenate([mx.array([[[2.0]], [[2.0]]]), x[:, :, 1:]], axis=-1)

        t0 = set_request_gate(0)
        y_stock = model(x)
        mx.eval(y_stock)
        reset_request_gate(t0)

        tg = set_request_gate(1)
        tb = set_batch_row_gates((0, 1))
        try:
            y_mix = model(x)
            mx.eval(y_mix)
        finally:
            reset_batch_row_gates(tb)
            reset_request_gate(tg)

        # Row 0 must be 0-ULP identical to stock; Row 1 must be steered.
        np.testing.assert_array_equal(
            np.array(y_mix[0]).view(np.uint32), np.array(y_stock[0]).view(np.uint32)
        )
        self.assertGreater(float(y_stock[1, 0, 0].item()), float(y_mix[1, 0, 0].item()) + 1.0)

    def test_unified_bga_hot_reload_preserves_cache_salt_and_nudges_logits(self) -> None:
        import os
        import time
        from beryl.bundle import save_bundle
        from beryl.lowrank import BRL_OP_LOWRANK_SILU, LowRankAdapter, LowRankWriteBlock
        from beryl.probes import OverthinkConfig, OverthinkProbe, OverthinkProbeSpec

        sc = _make_bgx3_sidecar(n_layers=2, hidden=32)
        vecs = np.zeros((1, 32), dtype=np.float32)
        vecs[0, 4] = 1.0
        bop_v1 = OverthinkProbe(
            n_layers=2,
            n_embd=32,
            specs=[OverthinkProbeSpec(layer=0, half=0, mu=0.0, inv_sd=1.0)],
            vecs=vecs,
            cfg=OverthinkConfig(
                ema_alpha=1.0, thresh=1.0, k_consec=1.0, min_think_toks=1.0,
                bias_init=2.0, bias_step=0.5, max_bias=6.0, decay_rate=1.0,
            ),
        )
        bop_v2 = OverthinkProbe(
            n_layers=2,
            n_embd=32,
            specs=bop_v1.specs,
            vecs=vecs,
            cfg=OverthinkConfig(
                ema_alpha=1.0, thresh=1.0, k_consec=1.0, min_think_toks=1.0,
                bias_init=4.0, bias_step=0.5, max_bias=6.0, decay_rate=1.0,
            ),
        )

        with tempfile.TemporaryDirectory() as td:
            p_super = save_bundle(Path(td) / "qwen-v4.bga", sidecar=sc, bop=bop_v1)
            mlx_sc = MLXBgaSidecar.from_file(p_super)
            self.assertTrue(mlx_sc.has_residual and mlx_sc.has_bop)
            salt_before = mlx_sc.cache_salt(gate=1)

            # Repacking the same `.bga` with updated probe params hot-reloads without changing cache salt!
            save_bundle(p_super, sidecar=sc, bop=bop_v2)
            os.utime(p_super, (time.time() + 2, time.time() + 2))
            self.assertTrue(mlx_sc.maybe_reload())
            self.assertEqual(mlx_sc.cache_salt(gate=1), salt_before)
            assert mlx_sc.bop is not None
            self.assertAlmostEqual(mlx_sc.bop.cfg.bias_init, 4.0, places=5)

            # Probe-only `.bga` runs in 0-ULP probe-only mode and nudges only `</think>` logit.
            p_probe_only = save_bundle(Path(td) / "qwen-probe-only.bga", bop=bop_v2)
            mlx_bop_only = MLXBgaSidecar.from_file(p_probe_only)
            self.assertFalse(mlx_bop_only.has_residual)
            self.assertTrue(mlx_bop_only.has_bop)
            self.assertEqual(mlx_bop_only.cache_salt(gate=1), "__beryl_gate:0__")

            x_np = np.zeros((1, 1, 32), dtype=np.float32)
            x_np[0, 0, 4] = 2.0
            x_np[0, 0, 7] = -0.0
            x_mx = mx.array(x_np)
            y_mx = mlx_bop_only.apply(x_mx, 0)
            mx.eval(y_mx)
            np.testing.assert_array_equal(np.array(y_mx).view(np.uint32), x_np.view(np.uint32))

            assert mlx_bop_only.bop is not None
            proc = mlx_bop_only.bop.make_logits_processor(think_end_id=5, assume_in_think=True)
            logits = mx.zeros((1, 12), dtype=mx.float32)
            nudged = proc([1, 2, 3], logits)
            mx.eval(nudged)
            self.assertAlmostEqual(float(nudged[0, 5].item()), 4.0, places=5)
            self.assertEqual(float(nudged[0, 4].item()), 0.0)

            # Embedded BRL1 low-rank `.bga` fails closed in MLXBgaSidecar until Metal low-rank kernel lands.
            lr = LowRankAdapter(
                n_layers=2,
                n_embd=32,
                blocks=(
                    LowRankWriteBlock(
                        site=3,
                        rank=2,
                        op_kind=BRL_OP_LOWRANK_SILU,
                        B=np.zeros((2, 32), dtype=np.float32),
                        b=np.zeros((2,), dtype=np.float32),
                        U_T=np.zeros((2, 32), dtype=np.float32),
                    ),
                ),
            )
            p_lr = save_bundle(Path(td) / "qwen-lowrank.bga", lowrank=lr)
            with self.assertRaises(NotImplementedError):
                MLXBgaSidecar.from_file(p_lr)

    def test_gate_relu_disabled_parity_with_oracle(self) -> None:
        n_layers, n_embd = 2, 32
        p4 = np.zeros((4, 2, 4), dtype=np.float32)
        dv = np.zeros((4, 2, n_embd), dtype=np.float32)
        dt = np.zeros((4, 2, n_embd), dtype=np.float32)
        dv[0, 0, 0] = dt[0, 0, 0] = 1.0
        p4[0, 0] = [0.5, 2.0, 0.0, 0.5]
        dv[0, 1, 1] = dt[0, 1, 1] = 1.0
        p4[0, 1] = [0.4, 2.0, 0.0, 0.5]
        sc_off = BGASidecar(
            version=3, n_layers=n_layers, n_embd=n_embd, params4=p4, dir_v=dv, det_v=dt,
            flags=BGA_FLAG_HAS_DET, axis_modes=[AxisMode.LINEAR, AxisMode.SPHERICAL],
        )
        y_np = np.zeros((2, n_embd), dtype=np.float32)
        y_np[0, 0] = 1.0
        y_np[0, 1] = 1.0
        y_np[0, 5] = 2.0
        y_np[1, 0] = 0.1
        ref_np, _ = apply_bga_site(y_np, sc_off, site=0)
        for force_pure in (False, True):
            msc = MLXBgaSidecar(sc_off, force_pure=force_pure)
            ym = msc.apply(mx.array(y_np), 0)
            mx.eval(ym)
            np.testing.assert_allclose(np.array(ym), ref_np, atol=1e-5)

    def test_honest_prefill_tail_default_and_explicit_override(self) -> None:
        from beryl_mlx import reset_request_prefill_tail_tokens, set_request_prefill_tail_tokens

        sc = _make_bgx3_sidecar(n_layers=2, hidden=32)
        msc = MLXBgaSidecar(sc)
        pre = int(TokenGate.ENABLE | TokenGate.IN_PREFILL)
        ans = int(TokenGate.ENABLE | TokenGate.IN_ANSWER)

        # Without caller-supplied prompt boundary, MLX must NOT guess template tail from tensor shape.
        tg_default = msc._build_default_token_gate((1, 20, 32))
        mx.eval(tg_default)
        self.assertEqual(tg_default.tolist(), [pre] * 20)

        # When caller explicitly freezes K=9 for an unchunked full-prompt forward, tail 9 become IN_ANSWER.
        tok = set_request_prefill_tail_tokens(9)
        try:
            tg_k9 = msc._build_default_token_gate((1, 20, 32))
            mx.eval(tg_k9)
            self.assertEqual(tg_k9.tolist(), ([pre] * 11) + ([ans] * 9))
        finally:
            reset_request_prefill_tail_tokens(tok)


if __name__ == "__main__":
    unittest.main()
