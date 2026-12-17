"""Unit and Apple Silicon Metal GPU parity tests for Beryl MLX backend (mlx-lm & oMLX)."""

from __future__ import annotations

import asyncio
import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest

import numpy as np

_MLX_DIR = Path(__file__).resolve().parents[1]
_REPO_ROOT = _MLX_DIR.parents[1]
for _p in (str(_MLX_DIR), str(_REPO_ROOT / "python")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

try:
    import mlx.core as mx
    import mlx.nn as nn
except ImportError:
    mx = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]

from beryl.format import (  # noqa: E402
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
from beryl.ops import apply_bga_site  # noqa: E402

if mx is not None:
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
    from beryl_mlx.hooks import get_sidecar_for_cache, patch_mlx_lm_generate, wrap_mlx_lm_api_handler
    from beryl_mlx.omlx_integration import _patch_omlx_scheduler, _wrap_compute_block_hash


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


_BaseModule = nn.Module if nn is not None else object


class _DummyAttn(_BaseModule):  # type: ignore[misc,valid-type]
    def __init__(self, hidden: int):
        super().__init__()
        self.o_proj = nn.Linear(hidden, hidden, bias=False)

    def __call__(self, x, mask=None, cache=None):
        return self.o_proj(x)


class _DummyMLP(_BaseModule):  # type: ignore[misc,valid-type]
    def __init__(self, hidden: int):
        super().__init__()
        self.down_proj = nn.Linear(hidden, hidden, bias=False)

    def __call__(self, x):
        return self.down_proj(x)


class _DummyBlock(_BaseModule):  # type: ignore[misc,valid-type]
    def __init__(self, hidden: int):
        super().__init__()
        self.self_attn = _DummyAttn(hidden)
        self.mlp = _DummyMLP(hidden)

    def __call__(self, x, mask=None, cache=None):
        h = x + self.self_attn(x, mask=mask, cache=cache)
        return h + self.mlp(h)


class _DummyInner(_BaseModule):  # type: ignore[misc,valid-type]
    def __init__(self, n_layers: int, hidden: int):
        super().__init__()
        self.layers = [_DummyBlock(hidden) for _ in range(n_layers)]


class _DummyModel(_BaseModule):  # type: ignore[misc,valid-type]
    def __init__(self, n_layers: int, hidden: int):
        super().__init__()
        self.args = type("Args", (), {"hidden_size": hidden, "num_hidden_layers": n_layers})()
        self.model = _DummyInner(n_layers, hidden)

    def __call__(self, x):
        for layer in self.model.layers:
            x = layer(x)
        return x


@unittest.skipIf(mx is None, "MLX is not installed")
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

    def test_multiaxis_same_site_bf16_continuous_fp32_zero_midloop_quantization(self) -> None:
        hidden = 256
        n_layers, n_axes = 1, 2
        rng = np.random.default_rng(20261218)
        v0 = rng.standard_normal(hidden).astype(np.float64)
        v0 /= np.linalg.norm(v0)
        v1 = rng.standard_normal(hidden).astype(np.float64)
        v1 -= np.dot(v1, v0) * v0
        v1 /= np.linalg.norm(v1)

        p4 = np.zeros((2, n_axes, 4), dtype=np.float32)
        dv = np.zeros((2, n_axes, hidden), dtype=np.float32)
        dt = np.zeros((2, n_axes, hidden), dtype=np.float32)
        dv[0, 0] = dt[0, 0] = v0.astype(np.float32)
        dv[0, 1] = dt[0, 1] = v1.astype(np.float32)
        p4[0, 0] = [0.65, 0.0, 0.0, -1.0]
        p4[0, 1] = [0.40, 0.0, 0.0, -1.0]
        sc = BGASidecar(
            version=3,
            n_layers=n_layers,
            n_embd=hidden,
            params4=p4,
            dir_v=dv,
            det_v=dt,
            flags=BGA_FLAG_HAS_DET | BGA_FLAG_GATE_RELU | BGA_FLAG_HAS_EXT,
            axis_modes=[AxisMode.LINEAR, AxisMode.SPHERICAL],
        )

        x_bf16 = mx.array(rng.standard_normal((2, hidden)).astype(np.float32) + 1.5 * dv[0, 0] + 1.5 * dv[0, 1], dtype=mx.bfloat16)
        x_f32_from_bf16 = x_bf16.astype(mx.float32)
        mx.eval(x_bf16, x_f32_from_bf16)
        ref_f32, _ = apply_bga_site(np.array(x_f32_from_bf16), sc, site=0)
        ref_bf16 = mx.array(ref_f32, dtype=mx.bfloat16)
        mx.eval(ref_bf16)

        for force_pure in (False, True):
            msc = MLXBgaSidecar(sc, force_pure=force_pure)
            out_bf16 = msc.apply(x_bf16, 0)
            mx.eval(out_bf16)
            diff_ulp = np.abs(
                np.array(out_bf16.view(mx.uint16), dtype=np.int32)
                - np.array(ref_bf16.view(mx.uint16), dtype=np.int32)
            )
            self.assertLessEqual(int(diff_ulp.max()), 1)

    def test_omlx_scheduler_chunked_prefill_isolation_and_multimodel_cache_lookup(self) -> None:
        from beryl_mlx.sidecar import _BATCH_ROW_GATES

        sc = _make_bgx3_sidecar(n_layers=2, hidden=32)
        mlx_sc = MLXBgaSidecar(sc, per_request=True, default_enabled=False)
        model = _DummyModel(n_layers=2, hidden=32)
        attach_mlx_model(model, mlx_sc, model_name="omlx-attached")
        try:
            # Unmatched named stock model in multi-model oMLX MUST NOT receive _LAST_SIDECAR!
            self.assertIs(get_sidecar_for_cache("omlx-attached"), mlx_sc)
            self.assertIsNone(get_sidecar_for_cache("omlx-unattached-stock"))

            observed: dict[str, object] = {}

            class FakeScheduler:
                def __init__(self) -> None:
                    self.model = model
                    self._prefill_states = {
                        "p0": types.SimpleNamespace(request=types.SimpleNamespace(_beryl_gate=0))
                    }
                    self.running = [
                        types.SimpleNamespace(_beryl_gate=1),
                        types.SimpleNamespace(_beryl_gate=1),
                    ]

                def step(self):
                    observed["eff_gate"] = mlx_sc.effective_gate()
                    observed["row_gates"] = _BATCH_ROW_GATES.get()
                    return "ok"

            fake_mod = types.SimpleNamespace(Scheduler=FakeScheduler)
            _patch_omlx_scheduler(fake_mod)
            sched = FakeScheduler()
            self.assertEqual(sched.step(), "ok")
            # Chunked prefill runs alone (bsz=1, gate=0); running decode gate=1 MUST NOT leak in!
            self.assertEqual(observed["eff_gate"], 0)
            self.assertIsNone(observed["row_gates"])
        finally:
            detach_mlx_model(model)

    def test_mlx_lm_api_handler_body_gate_and_generate_step_bop_hook(self) -> None:
        from beryl_mlx import get_request_gate, sidecar as sc_mod
        from beryl.probes import OverthinkConfig, OverthinkProbe, OverthinkProbeSpec

        # 1. APIHandler.do_POST unified Header-OR-Body + HTTP 400 conflict.
        captured_post: dict[str, object] = {}

        class FakeHandler:
            def __init__(self, headers: dict[str, str], body: bytes) -> None:
                self.headers = headers
                self.rfile = io.BytesIO(body)
                self.wfile = io.BytesIO()
                self.status = 200

            def send_response(self, code: int) -> None:
                self.status = code

            def send_header(self, _k: str, _v: str) -> None:
                pass

            def end_headers(self) -> None:
                pass

            def do_POST(self):
                n = int(self.headers["Content-Length"])
                captured_post["gate"] = get_request_gate()
                captured_post["body"] = json.loads(self.rfile.read(n).decode("utf-8"))
                return "handled"

        self.assertTrue(wrap_mlx_lm_api_handler(FakeHandler))
        raw_ok = json.dumps({"model": "qwen", "beryl_gate": 1}).encode("utf-8")
        h_ok = FakeHandler({"Content-Length": str(len(raw_ok))}, raw_ok)
        self.assertEqual(h_ok.do_POST(), "handled")
        self.assertEqual(captured_post["gate"], 1)
        self.assertNotIn("beryl_gate", captured_post["body"])  # type: ignore[arg-type]

        raw_bad = json.dumps({"model": "qwen", "beryl_gate": 1}).encode("utf-8")
        h_bad = FakeHandler({"Content-Length": str(len(raw_bad)), "X-Beryl-Gate": "0"}, raw_bad)
        self.assertIsNone(h_bad.do_POST())
        self.assertEqual(h_bad.status, 400)

        # 2. generate_step `<think>` stage tracking + BOP1 logits_processors injection.
        vecs = np.zeros((1, 32), dtype=np.float32)
        vecs[0, 0] = 1.0
        bop = OverthinkProbe(
            n_layers=2,
            n_embd=32,
            specs=[OverthinkProbeSpec(layer=0, half=0, mu=0.0, inv_sd=1.0)],
            vecs=vecs,
            cfg=OverthinkConfig(
                ema_alpha=1.0, thresh=1.0, k_consec=1.0, min_think_toks=1.0,
                bias_init=3.5, bias_step=0.5, max_bias=6.0, decay_rate=1.0,
            ),
        )
        mlx_bop = MLXBgaSidecar(None, bop=bop)

        class FakeTok:
            unk_token_id = 0
            def convert_tokens_to_ids(self, t: str) -> int:
                return {"<think>": 90, "</think>": 91}.get(t, 0)

        mlx_bop.set_tokenizer(FakeTok())
        model = _DummyModel(n_layers=2, hidden=32)
        eye = mx.eye(32, dtype=mx.float32)
        for blk in model.model.layers:
            blk.self_attn.o_proj.weight = eye
            blk.mlp.down_proj.weight = eye
        attach_mlx_model(model, mlx_bop)
        try:
            in_think_trace: list[bool] = []
            nudged_vals: list[float] = []

            def fake_generate_step(prompt, m, **kwargs):
                procs = kwargs.get("logits_processors") or []
                seq = list(prompt)
                for out_tok in (90, 5, 91, 6):
                    in_think_trace.append(sc_mod._REQUEST_IN_THINK.get())
                    x = mx.zeros((1, 1, 32), dtype=mx.float32)
                    x = mx.concatenate([mx.array([[[2.5]]]), x[:, :, 1:]], axis=-1)
                    _ = m(x)
                    logits = mx.zeros((1, 100), dtype=mx.float32)
                    for p in procs:
                        logits = p(seq, logits)
                    mx.eval(logits)
                    nudged_vals.append(float(logits[0, 91].item()))
                    seq.append(out_tok)
                    yield out_tok, logits

            gen_mod = types.SimpleNamespace(__name__="fake_mlx_gen", generate_step=fake_generate_step)
            patch_mlx_lm_generate(gen_mod)
            toks = [t for t, _ in gen_mod.generate_step([1, 2], model)]
            self.assertEqual(toks, [90, 5, 91, 6])
            # Step 0 (before 90): False; Step 1 (after 90): True; Step 2 (still in <think>): True; Step 3 (after 91): False!
            self.assertEqual(in_think_trace, [False, True, True, False])
            self.assertEqual(nudged_vals[0], 0.0)
            self.assertAlmostEqual(nudged_vals[1], 3.5, places=5)
            self.assertEqual(nudged_vals[3], 0.0)
        finally:
            detach_mlx_model(model)

    def test_omlx_mixed_prefill_and_decode_single_step_plus_cache_think_tracking(self) -> None:
        from beryl_mlx import sidecar as sc_mod

        sc = _make_bgx3_sidecar(n_layers=2, hidden=32)
        mlx_sc = MLXBgaSidecar(sc, per_request=True, default_enabled=False)

        class FakeTok:
            unk_token_id = 0

            def convert_tokens_to_ids(self, t: str) -> int:
                return {"<think>": 90, "</think>": 91}.get(t, 0)

        mlx_sc.set_tokenizer(FakeTok())

        class _TokModel(_BaseModule):  # type: ignore[misc,valid-type]
            def __init__(self) -> None:
                super().__init__()
                self.args = type("Args", (), {"hidden_size": 32, "num_hidden_layers": 2})()
                self.model = _DummyInner(2, 32)
                self.trace: list[tuple[int, object, bool, object]] = []

            def __call__(self, inputs, cache=None):
                self.trace.append(
                    (
                        mlx_sc.effective_gate(),
                        sc_mod._BATCH_ROW_GATES.get(),
                        bool(sc_mod._REQUEST_IN_THINK.get()),
                        sc_mod._BATCH_ROW_IN_THINK.get(),
                    )
                )
                bsz, seqlen = int(inputs.shape[0]), int(inputs.shape[1])
                x = mx.zeros((bsz, seqlen, 32), dtype=mx.float32)
                for layer in self.model.layers:
                    x = layer(x)
                if cache is not None and len(cache) > 0 and hasattr(cache[0], "offset"):
                    cache[0].offset += seqlen
                return x

        tok_model = _TokModel()
        eye = mx.eye(32, dtype=mx.float32)
        for blk in tok_model.model.layers:
            blk.self_attn.o_proj.weight = eye
            blk.mlp.down_proj.weight = eye
        attach_mlx_model(tok_model, mlx_sc, model_name="omlx-mixed-step")
        try:
            # 1. Single oMLX Scheduler.step() running BOTH chunked prefill (B=1, T=4, gate=1)
            # AND batch_generator decode (B=2, T=1, gates=(0, 1), in_think=(False, True))!
            class FakeBatchGen:
                def __init__(self, m: object) -> None:
                    self._m = m

                def next(self):
                    return self._m(mx.array([[5], [6]], dtype=mx.int32))

            class MixedStepScheduler:
                def __init__(self) -> None:
                    self.model = tok_model
                    self.batch_generator = FakeBatchGen(tok_model)
                    self._prefill_states = {
                        "pre0": types.SimpleNamespace(
                            request=types.SimpleNamespace(_beryl_gate=1, prompt_token_ids=[1, 2, 3, 4])
                        )
                    }
                    self.running = [
                        types.SimpleNamespace(_beryl_gate=0, prompt_token_ids=[1], output_token_ids=[7]),
                        types.SimpleNamespace(_beryl_gate=1, prompt_token_ids=[1, 90], output_token_ids=[8]),
                    ]

                def step(self):
                    _ = self.model(mx.array([[1, 2, 3, 4]], dtype=mx.int32))
                    _ = self.batch_generator.next()
                    return "done"

            mod = types.SimpleNamespace(Scheduler=MixedStepScheduler)
            _patch_omlx_scheduler(mod)
            sched = MixedStepScheduler()
            self.assertEqual(sched.step(), "done")
            self.assertEqual(len(tok_model.trace), 2)
            # Forward 0 (prefill): eff_gate=1, row_gates=None, in_think=False
            self.assertEqual(tok_model.trace[0], (1, None, False, None))
            # Forward 1 (decode): eff_gate=1, row_gates=(0, 1), row_in_think=(False, True)!
            self.assertEqual(tok_model.trace[1], (1, (0, 1), True, (False, True)))

            # 2. Direct model(inputs, cache=...) causal `<think>` tracking (zero lookahead lag + PromptCache reuse)!
            tok_model.trace.clear()
            fake_cache = [types.SimpleNamespace(offset=0), types.SimpleNamespace(offset=0)]
            tg = set_request_gate(1)
            try:
                # Prefill prompt ending with `<think>` (token 90) -> warms cache at offset=3 in THINK state!
                _ = tok_model(mx.array([[10, 20, 90]], dtype=mx.int32), cache=fake_cache)
                # Next suffix call reusing `fake_cache` (`offset == 3`) without `90` in `inputs` MUST stay in THINK!
                _ = tok_model(mx.array([[42]], dtype=mx.int32), cache=fake_cache)
                # Lookahead step feeding `</think>` (token 91) MUST immediately exit THINK on that exact forward!
                _ = tok_model(mx.array([[91]], dtype=mx.int32), cache=fake_cache)
            finally:
                reset_request_gate(tg)
            self.assertEqual([t[2] for t in tok_model.trace], [True, True, False])
        finally:
            detach_mlx_model(tok_model)


if __name__ == "__main__":
    unittest.main()
