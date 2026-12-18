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

            # Embedded BRL1 low-rank `.bga` loads cleanly and forces tail_k >= 1 in cache_salt.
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
            mlx_lr = MLXBgaSidecar.from_file(p_lr)
            self.assertFalse(mlx_lr.has_residual)
            self.assertFalse(mlx_lr.has_bop)
            self.assertTrue(mlx_lr.has_lowrank)
            self.assertEqual(mlx_lr.digest, lr.residual_digest())
            self.assertIn(":tk1__", mlx_lr.cache_salt(gate=1))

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

    def test_brl1_silu_orthorot_and_autoroute_metal_and_pure_parity(self) -> None:
        from beryl.lowrank import (
            BRL_DTYPE_FP32,
            BRL_OP_LOWRANK_SILU,
            BRL_OP_ORTHO_ROT,
            LowRankAdapter,
            LowRankRouteProbe,
            LowRankWriteBlock,
            apply_lowrank_block,
        )
        from beryl_mlx import MLXLowRankSidecar

        rng = np.random.default_rng(20261217)
        n_layers, hidden, rank = 2, 128, 6
        b_mat = (rng.standard_normal((rank, hidden)) * 0.15).astype(np.float32)
        bias = (rng.standard_normal((rank,)) * 0.2).astype(np.float32)
        u_t = (rng.standard_normal((rank, hidden)) * 0.15).astype(np.float32)

        q_col, _ = np.linalg.qr(rng.standard_normal((hidden, rank)))
        q_t = q_col.T.astype(np.float32)
        skew = rng.standard_normal((rank, rank)) * 0.35
        skew = 0.5 * (skew - skew.T)
        rot = np.linalg.solve(np.eye(rank) + skew, np.eye(rank) - skew)
        m_mat = (rot - np.eye(rank)).astype(np.float32)

        blk_silu = LowRankWriteBlock(
            site=2, rank=rank, op_kind=BRL_OP_LOWRANK_SILU, B=b_mat, b=bias, U_T=u_t
        )
        blk_ortho = LowRankWriteBlock(
            site=3, rank=rank, op_kind=BRL_OP_ORTHO_ROT, Q_T=q_t, M=m_mat
        )
        adapter_plain = LowRankAdapter(
            n_layers=n_layers,
            n_embd=hidden,
            blocks=(blk_silu, blk_ortho),
            dtype_code=BRL_DTYPE_FP32,
        )

        x_base = rng.standard_normal((4, hidden)).astype(np.float32)
        tg = mx.array([1, 0, 1, 1], dtype=mx.uint8)
        for force_pure in (False, True):
            lr_sc = MLXLowRankSidecar(adapter_plain, force_pure=force_pure)
            for dtype, atol in ((mx.float32, 1e-4), (mx.float16, 5e-3), (mx.bfloat16, 2e-2)):
                x_mx = mx.array(x_base, dtype=dtype)
                x_f32 = np.array(x_mx.astype(mx.float32))
                y_silu = lr_sc.apply_site(x_mx, 2, token_gate=tg, explicit_token_gate=True)
                y_ortho = lr_sc.apply_site(x_mx, 3, token_gate=tg, explicit_token_gate=True)
                mx.eval(y_silu, y_ortho)

                ref_silu = apply_lowrank_block(x_f32, blk_silu)
                ref_ortho = apply_lowrank_block(x_f32, blk_ortho)
                for row_i in (0, 2, 3):
                    np.testing.assert_allclose(
                        np.array(y_silu.astype(mx.float32))[row_i], ref_silu[row_i], atol=atol, rtol=atol
                    )
                    np.testing.assert_allclose(
                        np.array(y_ortho.astype(mx.float32))[row_i], ref_ortho[row_i], atol=atol, rtol=atol
                    )
                # OP_ORTHO_ROT preserves vector L2 norm on active rows.
                if dtype == mx.float32:
                    n_before = np.linalg.norm(x_f32[0])
                    n_after = np.linalg.norm(np.array(y_ortho)[0])
                    self.assertLess(abs(n_after - n_before) / n_before, 1e-5)

        # Also test non-power-of-two hidden > 256 (300) and odd ranks (1 and 5) across Metal + Pure MLX.
        d_big = 300
        blk_r1 = LowRankWriteBlock(
            site=0,
            rank=1,
            op_kind=BRL_OP_LOWRANK_SILU,
            B=(rng.standard_normal((1, d_big)) * 0.1).astype(np.float32),
            b=np.array([0.25], dtype=np.float32),
            U_T=(rng.standard_normal((1, d_big)) * 0.1).astype(np.float32),
        )
        q5, _ = np.linalg.qr(rng.standard_normal((d_big, 5)))
        sk5 = rng.standard_normal((5, 5)) * 0.25
        sk5 = 0.5 * (sk5 - sk5.T)
        m5 = (np.linalg.solve(np.eye(5) + sk5, np.eye(5) - sk5) - np.eye(5)).astype(np.float32)
        blk_r5 = LowRankWriteBlock(
            site=1,
            rank=5,
            op_kind=BRL_OP_ORTHO_ROT,
            Q_T=q5.T.astype(np.float32),
            M=m5,
        )
        ad_big = LowRankAdapter(n_layers=1, n_embd=d_big, blocks=(blk_r1, blk_r5), dtype_code=BRL_DTYPE_FP32)
        x_big = rng.standard_normal((2, d_big)).astype(np.float32)
        for force_pure in (False, True):
            sc_big = MLXLowRankSidecar(ad_big, force_pure=force_pure)
            xb_mx = mx.array(x_big)
            y0 = sc_big.apply_site(xb_mx, 0)
            y1 = sc_big.apply_site(xb_mx, 1)
            mx.eval(y0, y1)
            np.testing.assert_allclose(np.array(y0), apply_lowrank_block(x_big, blk_r1), atol=1e-4)
            np.testing.assert_allclose(np.array(y1), apply_lowrank_block(x_big, blk_r5), atol=1e-4)

        # AutoRoute single-stream default boundary behavior: T > 1 latches last row; T == 1 reuses latch.
        r_vec = np.zeros((1, hidden), dtype=np.float32)
        r_vec[0, 0] = 1.0
        route_probe = LowRankRouteProbe(
            sites=(0,),
            boundary_k=1,
            thresh=1.0,
            vecs=r_vec,
            mus=np.array([0.0], dtype=np.float32),
            inv_sds=np.array([1.0], dtype=np.float32),
        )
        adapter_ar = LowRankAdapter(
            n_layers=n_layers,
            n_embd=hidden,
            blocks=(blk_silu, blk_ortho),
            route_probe=route_probe,
            dtype_code=BRL_DTYPE_FP32,
        )
        for force_pure in (False, True):
            lr_ar = MLXLowRankSidecar(adapter_ar, force_pure=force_pure)
            # Positive prompt (T=3): rows 0, 1 prompt body (0-ULP), row 2 boundary has x[0]=2.0 > 1.0 -> latch 1!
            xp = np.zeros((1, 3, hidden), dtype=np.float32)
            xp[:, :, 4] = -0.0
            xp[0, 0, 0] = 5.0
            xp[0, 1, 0] = 5.0
            xp[0, 2, 0] = 2.0
            xp_mx = mx.array(xp)
            y_r = lr_ar.apply_site(xp_mx, 0)
            self.assertIs(y_r, xp_mx)
            y_w = lr_ar.apply_site(xp_mx, 2)
            mx.eval(y_w)
            y_w_np = np.array(y_w)
            # Prompt body rows 0, 1 strictly 0-ULP bitwise untouched (preserving -0.0).
            np.testing.assert_array_equal(y_w_np[0, :2].view(np.uint32), xp[0, :2].view(np.uint32))
            ref_last = apply_lowrank_block(xp[0, 2:3], blk_silu)
            np.testing.assert_allclose(y_w_np[0, 2:3], ref_last, atol=1e-4)

            # Subsequent decode (T=1) with low x[0]=-5.0 MUST still use latched gate=1 without re-probing!
            xd = np.zeros((1, 1, hidden), dtype=np.float32)
            xd[0, 0, 0] = -5.0
            xd[0, 0, 1] = 1.0
            xd_mx = mx.array(xd)
            _ = lr_ar.apply_site(xd_mx, 0)
            yd_w = lr_ar.apply_site(xd_mx, 2)
            mx.eval(yd_w)
            np.testing.assert_allclose(np.array(yd_w)[0], apply_lowrank_block(xd[0], blk_silu), atol=1e-4)

            # Negative prompt (T=3): boundary x[0]=-2.0 <= 1.0 -> latches 0 -> boundary & subsequent decode 0-ULP!
            xn = np.zeros((1, 3, hidden), dtype=np.float32)
            xn[:, :, 4] = -0.0
            xn[0, 2, 0] = -2.0
            xn_mx = mx.array(xn)
            _ = lr_ar.apply_site(xn_mx, 0)
            yn_w = lr_ar.apply_site(xn_mx, 2)
            mx.eval(yn_w)
            np.testing.assert_array_equal(np.array(yn_w).view(np.uint32), xn.view(np.uint32))

            xd2 = np.zeros((1, 1, hidden), dtype=np.float32)
            xd2[0, 0, 0] = 9.0
            xd2[0, 0, 4] = -0.0
            xd2_mx = mx.array(xd2)
            _ = lr_ar.apply_site(xd2_mx, 0)
            yd2_w = lr_ar.apply_site(xd2_mx, 2)
            mx.eval(yd2_w)
            np.testing.assert_array_equal(np.array(yd2_w).view(np.uint32), xd2.view(np.uint32))

    def test_brl1_zero_ulp_negative_zero_canary_gate0_and_zero_delta(self) -> None:
        from beryl.lowrank import (
            BRL_DTYPE_FP32,
            BRL_OP_LOWRANK_SILU,
            BRL_OP_ORTHO_ROT,
            LowRankAdapter,
            LowRankWriteBlock,
        )
        from beryl_mlx import MLXLowRankSidecar

        hidden, rank = 64, 4
        rng = np.random.default_rng(7)
        q_col, _ = np.linalg.qr(rng.standard_normal((hidden, rank)))
        q_t = q_col.T.astype(np.float32)

        # Zero-delta blocks:
        # 1) SILU with non-zero B & b (so z != 0) but U_T == 0 -> delta == 0
        blk_silu_zero_u = LowRankWriteBlock(
            site=0,
            rank=rank,
            op_kind=BRL_OP_LOWRANK_SILU,
            B=rng.standard_normal((rank, hidden)).astype(np.float32),
            b=np.ones((rank,), dtype=np.float32),
            U_T=np.zeros((rank, hidden), dtype=np.float32),
        )
        # 2) SILU with B == 0, b == 0 -> z == 0 early exit
        blk_silu_zero_z = LowRankWriteBlock(
            site=1,
            rank=rank,
            op_kind=BRL_OP_LOWRANK_SILU,
            B=np.zeros((rank, hidden), dtype=np.float32),
            b=np.zeros((rank,), dtype=np.float32),
            U_T=rng.standard_normal((rank, hidden)).astype(np.float32),
        )
        # 3) ORTHO_ROT with M == 0 (identity rotation) -> c == 0 early exit
        blk_ortho_zero_m = LowRankWriteBlock(
            site=2,
            rank=rank,
            op_kind=BRL_OP_ORTHO_ROT,
            Q_T=q_t,
            M=np.zeros((rank, rank), dtype=np.float32),
        )
        # 4) Non-zero SILU block for gate == 0 bypass canary
        blk_silu_nz = LowRankWriteBlock(
            site=3,
            rank=rank,
            op_kind=BRL_OP_LOWRANK_SILU,
            B=rng.standard_normal((rank, hidden)).astype(np.float32),
            b=np.ones((rank,), dtype=np.float32),
            U_T=rng.standard_normal((rank, hidden)).astype(np.float32),
        )
        adapter = LowRankAdapter(
            n_layers=2,
            n_embd=hidden,
            blocks=(blk_silu_zero_u, blk_silu_zero_z, blk_ortho_zero_m, blk_silu_nz),
            dtype_code=BRL_DTYPE_FP32,
        )

        raw = rng.standard_normal((2, hidden)).astype(np.float32)
        raw[:, 3] = -0.0
        raw[:, 17] = -0.0

        for force_pure in (False, True):
            lr_sc = MLXLowRankSidecar(adapter, force_pure=force_pure)
            for dtype in (mx.float32, mx.float16, mx.bfloat16):
                view_dt = mx.uint32 if dtype == mx.float32 else mx.uint16
                canary_bits = 0x80000000 if dtype == mx.float32 else 0x8000
                x_mx = mx.array(raw, dtype=dtype)
                orig_bits = x_mx.view(view_dt).tolist()

                # Zero-delta blocks with gate == 1 MUST preserve every single bit including -0.0!
                tg_on = mx.array([1, 1], dtype=mx.uint8)
                for s in (0, 1, 2):
                    y = lr_sc.apply_site(x_mx, s, token_gate=tg_on, explicit_token_gate=True)
                    mx.eval(y)
                    self.assertEqual(y.view(view_dt).tolist(), orig_bits)
                    self.assertEqual(y.view(view_dt)[0, 3].item(), canary_bits)

                # Non-zero block with gate == 0 MUST preserve every single bit including -0.0!
                tg_off = mx.array([0, 0], dtype=mx.uint8)
                y_off = lr_sc.apply_site(x_mx, 3, token_gate=tg_off, explicit_token_gate=True)
                mx.eval(y_off)
                self.assertEqual(y_off.view(view_dt).tolist(), orig_bits)
                self.assertEqual(y_off.view(view_dt)[1, 17].item(), canary_bits)

    def test_three_in_one_bga_bundle_reload_order_and_cache_salt(self) -> None:
        import os
        import time
        from beryl.bundle import load_bundle, save_bundle
        from beryl.lowrank import BRL_DTYPE_FP32, BRL_OP_LOWRANK_SILU, LowRankAdapter, LowRankWriteBlock
        from beryl.probes import OverthinkConfig, OverthinkProbe, OverthinkProbeSpec

        hidden = 32
        sc = _make_bgx3_sidecar(n_layers=2, hidden=hidden)
        vecs = np.zeros((1, hidden), dtype=np.float32)
        vecs[0, 0] = 1.0
        bop_v1 = OverthinkProbe(
            n_layers=2,
            n_embd=hidden,
            specs=[OverthinkProbeSpec(layer=1, half=0, mu=0.0, inv_sd=1.0)],
            vecs=vecs,
            cfg=OverthinkConfig(
                ema_alpha=1.0, thresh=0.5, k_consec=1.0, min_think_toks=1.0,
                bias_init=2.0, bias_step=0.5, max_bias=5.0, decay_rate=1.0,
            ),
        )
        bop_v2 = OverthinkProbe(
            n_layers=2,
            n_embd=hidden,
            specs=bop_v1.specs,
            vecs=vecs,
            cfg=OverthinkConfig(
                ema_alpha=1.0, thresh=0.5, k_consec=1.0, min_think_toks=1.0,
                bias_init=4.5, bias_step=0.5, max_bias=5.0, decay_rate=1.0,
            ),
        )
        b_lr = np.zeros((2, hidden), dtype=np.float32)
        b_lr[0, 5] = 1.0
        u_lr_v1 = np.zeros((2, hidden), dtype=np.float32)
        u_lr_v1[0, 6] = 1.0
        u_lr_v2 = np.zeros((2, hidden), dtype=np.float32)
        u_lr_v2[0, 6] = 2.0
        lr_v1 = LowRankAdapter(
            n_layers=2,
            n_embd=hidden,
            blocks=(
                LowRankWriteBlock(
                    site=2,
                    rank=2,
                    op_kind=BRL_OP_LOWRANK_SILU,
                    B=b_lr,
                    b=np.zeros((2,), dtype=np.float32),
                    U_T=u_lr_v1,
                ),
            ),
            dtype_code=BRL_DTYPE_FP32,
        )
        lr_v2 = LowRankAdapter(
            n_layers=2,
            n_embd=hidden,
            blocks=(
                LowRankWriteBlock(
                    site=2,
                    rank=2,
                    op_kind=BRL_OP_LOWRANK_SILU,
                    B=b_lr,
                    b=np.zeros((2,), dtype=np.float32),
                    U_T=u_lr_v2,
                ),
            ),
            dtype_code=BRL_DTYPE_FP32,
        )

        with tempfile.TemporaryDirectory() as td:
            p = save_bundle(Path(td) / "triple.bga", sidecar=sc, bop=bop_v1, lowrank=lr_v1)
            bundle = load_bundle(p, require_stateless=True)
            mlx_sc = MLXBgaSidecar.from_file(p)
            self.assertTrue(mlx_sc.has_residual and mlx_sc.has_bop and mlx_sc.has_lowrank)
            self.assertEqual(mlx_sc.digest, bundle.residual_digest)

            salt_v1 = mlx_sc.cache_salt(gate=1)
            self.assertIn(f":{bundle.residual_digest}:tk1__", salt_v1)
            salt_prompt_a = mlx_sc.cache_salt(gate=1, prompt_token_ids=[1, 2, 3])
            salt_prompt_b = mlx_sc.cache_salt(gate=1, prompt_token_ids=[1, 2, 3, 4])
            self.assertNotEqual(salt_prompt_a, salt_prompt_b)
            self.assertIn(":tk1:ph", salt_prompt_a)

            # Verify execution order at shared site 2: BOP1 reads pre-BGA x, then BGA3 steers dim 0, then BRL1 adds dim 6.
            x = np.zeros((1, hidden), dtype=np.float32)
            x[0, 0] = 2.0
            x[0, 5] = 2.0
            tg = mx.array([int(TokenGate.ENABLE | TokenGate.IN_ANSWER)], dtype=mx.uint8)
            mlx_sc.reset_forward()
            y = mx.array(x)
            y = mlx_sc.apply(y, 0, token_gate=tg)
            y = mlx_sc.apply(y, 1, token_gate=tg)
            y = mlx_sc.apply(y, 2, token_gate=tg)
            mx.eval(y)
            assert mlx_sc.bop is not None
            # BOP1 read dim 0 == 2.0 BEFORE BGA3 subtracted it to 0.0!
            self.assertAlmostEqual(float(mlx_sc.bop.last_scores()[0]), 2.0, places=4)
            # BGA3 removed dim 0 (2.0 -> 0.0), and BRL1 added SiLU(2.0) to dim 6!
            self.assertAlmostEqual(float(y[0, 0].item()), 0.0, places=4)
            expected_silu2 = 2.0 / (1.0 + np.exp(-2.0))
            self.assertAlmostEqual(float(y[0, 6].item()), expected_silu2, places=4)

            # Hot-reload BOP1-only change preserves cache_salt!
            save_bundle(p, sidecar=sc, bop=bop_v2, lowrank=lr_v1)
            t1 = time.time() + 2
            os.utime(p, (t1, t1))
            self.assertTrue(mlx_sc.maybe_reload())
            self.assertEqual(mlx_sc.cache_salt(gate=1), salt_v1)
            self.assertAlmostEqual(mlx_sc.bop.cfg.bias_init, 4.5, places=5)

            # Hot-reload BRL1 weight change updates digest and busts cache_salt!
            save_bundle(p, sidecar=sc, bop=bop_v2, lowrank=lr_v2)
            t2 = t1 + 2
            os.utime(p, (t2, t2))
            self.assertTrue(mlx_sc.maybe_reload())
            self.assertNotEqual(mlx_sc.cache_salt(gate=1), salt_v1)
            self.assertEqual(mlx_sc.digest, load_bundle(p, require_stateless=True).residual_digest)

    def test_omlx_continuous_batch_bop1_logit_bias_brl1_routing_and_cleanup(self) -> None:
        from dataclasses import dataclass, field
        from beryl.lowrank import (
            BRL_DTYPE_FP32,
            BRL_OP_LOWRANK_SILU,
            LowRankAdapter,
            LowRankRouteProbe,
            LowRankWriteBlock,
        )
        from beryl.probes import OverthinkConfig, OverthinkProbe, OverthinkProbeSpec
        from beryl_mlx.omlx_integration import _patch_omlx_request

        hidden, vocab = 32, 100
        think_start_id, think_end_id = 90, 91

        # BOP1 reads dim 4 at site 0 (mu=0, inv_sd=1); triggers immediately when z > 1.0 -> bias 3.0.
        bop_vecs = np.zeros((1, hidden), dtype=np.float32)
        bop_vecs[0, 4] = 1.0
        bop = OverthinkProbe(
            n_layers=2,
            n_embd=hidden,
            specs=[OverthinkProbeSpec(layer=0, half=0, mu=0.0, inv_sd=1.0)],
            vecs=bop_vecs,
            cfg=OverthinkConfig(
                ema_alpha=1.0, thresh=1.0, k_consec=1.0, min_think_toks=1.0,
                bias_init=3.0, bias_step=0.5, max_bias=6.0, decay_rate=1.0,
            ),
        )
        # BRL1 AutoRoute probes dim 1 at site 0 (thresh=1.0); writes +SiLU(1.0)*2 to dim 7 at site 2.
        r_vec = np.zeros((1, hidden), dtype=np.float32)
        r_vec[0, 1] = 1.0
        b_lr = np.zeros((2, hidden), dtype=np.float32)
        u_lr = np.zeros((2, hidden), dtype=np.float32)
        u_lr[0, 7] = 2.0
        lr = LowRankAdapter(
            n_layers=2,
            n_embd=hidden,
            blocks=(
                LowRankWriteBlock(
                    site=2,
                    rank=2,
                    op_kind=BRL_OP_LOWRANK_SILU,
                    B=b_lr,
                    b=np.array([1.0, 0.0], dtype=np.float32),
                    U_T=u_lr,
                ),
            ),
            route_probe=LowRankRouteProbe(
                sites=(0,),
                boundary_k=1,
                thresh=1.0,
                vecs=r_vec,
                mus=np.array([0.0], dtype=np.float32),
                inv_sds=np.array([1.0], dtype=np.float32),
            ),
            dtype_code=BRL_DTYPE_FP32,
        )
        mlx_sc = MLXBgaSidecar(None, bop=bop, lowrank=lr, per_request=True, default_enabled=False)

        class FakeTok:
            unk_token_id = 0

            def convert_tokens_to_ids(self, t: str) -> int:
                return {"<think>": think_start_id, "</think>": think_end_id}.get(t, 0)

        mlx_sc.set_tokenizer(FakeTok())

        class _LogitsModel(_BaseModule):  # type: ignore[misc,valid-type]
            def __init__(self) -> None:
                super().__init__()
                self.args = type("Args", (), {"hidden_size": hidden, "num_hidden_layers": 2})()
                self.model = _DummyInner(2, hidden)
                eye = mx.eye(hidden, dtype=mx.float32)
                for blk in self.model.layers:
                    blk.self_attn.o_proj.weight = eye
                    blk.mlp.down_proj.weight = eye
                self.last_hidden: mx.array | None = None
                self.next_signal: np.ndarray | None = None

            def __call__(self, inputs, cache=None):
                bsz, seqlen = int(inputs.shape[0]), int(inputs.shape[1])
                if self.next_signal is not None:
                    x = mx.array(self.next_signal, dtype=mx.float32)
                else:
                    x = mx.zeros((bsz, seqlen, hidden), dtype=mx.float32)
                for layer in self.model.layers:
                    x = layer(x)
                self.last_hidden = x
                if cache is not None and len(cache) > 0 and hasattr(cache[0], "offset"):
                    cache[0].offset += seqlen
                # Return [B, T, V] logits initialized with -0.0 canary on think_end_id.
                base_logits = np.zeros((bsz, seqlen, vocab), dtype=np.float32)
                base_logits[:, :, think_end_id] = -0.0
                return mx.array(base_logits)

        @dataclass
        class FakeRequest:
            request_id: str
            prompt_token_ids: list[int]
            output_token_ids: list[int] = field(default_factory=list)
            model_name: str = "omlx-bop-brl"

            @property
            def vlm_extra_keys_for_cache(self):
                return None

        req_mod = types.SimpleNamespace(Request=FakeRequest)
        _patch_omlx_request(req_mod)

        model = _LogitsModel()
        attach_mlx_model(model, mlx_sc, model_name="omlx-bop-brl")
        try:
            # Verify Request captures stable req_id, gate, and BRL1 cache salt (:tk1:ph...).
            tg1 = set_request_gate(1)
            try:
                req_pos = FakeRequest("req-pos", [1, 2, 3, think_start_id])
                req_neg = FakeRequest("req-neg", [1, 2, 3, think_start_id])
            finally:
                reset_request_gate(tg1)
            tg0 = set_request_gate(0)
            try:
                req_off = FakeRequest("req-off", [1, 2, 3, think_start_id])
            finally:
                reset_request_gate(tg0)

            self.assertEqual(req_pos._beryl_req_id, "req-pos")
            self.assertEqual(req_off._beryl_gate, 0)
            keys_pos = req_pos.vlm_extra_keys_for_cache
            self.assertIsNotNone(keys_pos)
            self.assertIn(":tk1:ph", keys_pos[0])
            self.assertEqual(req_off.vlm_extra_keys_for_cache, ("__beryl_gate:0__",))

            class FakeBatchGen:
                def __init__(self, m: _LogitsModel) -> None:
                    self._m = m
                    self.next_inputs: mx.array | None = None

                def next(self):
                    assert self.next_inputs is not None
                    return self._m(self.next_inputs)

            class FullOMLXScheduler:
                def __init__(self) -> None:
                    self.model = model
                    self.batch_generator = FakeBatchGen(model)
                    self._prefill_states: dict[str, object] = {}
                    self.running: list[FakeRequest] = []
                    self.action = None

                def step(self):
                    assert callable(self.action)
                    return self.action()

            sched_mod = types.SimpleNamespace(Scheduler=FullOMLXScheduler)
            _patch_omlx_scheduler(sched_mod)
            sched = FullOMLXScheduler()

            # Step 1: Intermediate chunked prefill (2 of 4 tokens) for req_pos -> MUST NOT step BOP1 or write BRL1!
            pre_st_pos = types.SimpleNamespace(request=req_pos, processed_tokens=0, total_tokens=4)
            sched._prefill_states = {"req-pos": pre_st_pos}
            sig_mid = np.zeros((1, 2, hidden), dtype=np.float32)
            sig_mid[0, :, 4] = 3.0  # strong BOP1 signal
            sig_mid[0, :, 1] = 3.0  # strong AutoRoute signal
            sig_mid[0, :, 7] = -0.0

            def step1():
                model.next_signal = sig_mid
                out = model(mx.array([[1, 2]], dtype=mx.int32))
                pre_st_pos.processed_tokens = 2
                return out

            sched.action = step1
            logits_mid = sched.step()
            mx.eval(logits_mid, model.last_hidden)
            assert mlx_sc.bop is not None and mlx_sc.lowrank is not None
            self.assertEqual(mlx_sc.bop.active_request_ids(), set())
            self.assertEqual(int(np.array(logits_mid)[0, 1, think_end_id].view(np.uint32)), 0x80000000)
            self.assertEqual(float(model.last_hidden[0, 1, 7].item()), 0.0)

            # Step 2: Final prefill chunk (2..4 of 4) for req_pos -> MUST step BOP1 ONLY on last pos & latch BRL1!
            sig_fin = np.zeros((1, 2, hidden), dtype=np.float32)
            sig_fin[0, :, 4] = 3.0
            sig_fin[0, 1, 1] = 3.0  # boundary row triggers AutoRoute (> 1.0)
            sig_fin[0, 0, 7] = -0.0

            # Compute exact stock baseline for sig_fin and sig_dec under gate=0.
            tg_ref = set_request_gate(0)
            try:
                model.next_signal = sig_fin
                _ = model(mx.array([[3, think_start_id]], dtype=mx.int32))
                mx.eval(model.last_hidden)
                stock_fin_bits = np.array(model.last_hidden).view(np.uint32).copy()
            finally:
                reset_request_gate(tg_ref)

            def step2():
                model.next_signal = sig_fin
                out = model(mx.array([[3, think_start_id]], dtype=mx.int32))
                sched._prefill_states.clear()
                sched.running = [req_pos]
                return out

            sched.action = step2
            logits_fin = sched.step()
            mx.eval(logits_fin, model.last_hidden)
            # Only last position t=1 receives BOP1 bias 3.0; t=0 remains -0.0!
            self.assertEqual(int(np.array(logits_fin)[0, 0, think_end_id].view(np.uint32)), 0x80000000)
            self.assertAlmostEqual(float(logits_fin[0, 1, think_end_id].item()), 3.0, places=5)
            # BRL1 wrote boundary row t=1, left prompt body t=0 0-ULP identical to stock!
            np.testing.assert_array_equal(
                np.array(model.last_hidden)[0, 0].view(np.uint32), stock_fin_bits[0, 0]
            )
            self.assertGreater(float(model.last_hidden[0, 1, 7].item()), 1.0)
            self.assertEqual(mlx_sc.lowrank.get_latched_gate("req-pos"), 1)

            # Step 3: Final prefill for req_neg with negative AutoRoute score -> latches 0!
            pre_st_neg = types.SimpleNamespace(request=req_neg, processed_tokens=0, total_tokens=4)
            sched._prefill_states = {"req-neg": pre_st_neg}
            sig_neg = np.zeros((1, 4, hidden), dtype=np.float32)
            sig_neg[0, 3, 1] = -2.0  # below thresh 1.0 -> latches 0

            def step3():
                model.next_signal = sig_neg
                out = model(mx.array([[1, 2, 3, think_start_id]], dtype=mx.int32))
                sched._prefill_states.clear()
                req_neg.output_token_ids = [think_end_id]  # exited <think>
                sched.running = [req_off, req_pos, req_neg]
                return out

            sched.action = step3
            _ = sched.step()
            self.assertEqual(mlx_sc.lowrank.get_latched_gate("req-neg"), 0)

            # Step 4: Continuous batch decode [req_off(gate=0), req_pos(gate=1, in_think, latched=1), req_neg(gate=1, out_think, latched=0)]!
            sig_dec = np.zeros((3, 1, hidden), dtype=np.float32)
            sig_dec[:, 0, 4] = 3.0  # strong BOP1 signal on all 3 rows
            tg_ref2 = set_request_gate(0)
            try:
                model.next_signal = sig_dec
                _ = model(mx.array([[5], [6], [7]], dtype=mx.int32))
                mx.eval(model.last_hidden)
                stock_dec_bits = np.array(model.last_hidden).view(np.uint32).copy()
            finally:
                reset_request_gate(tg_ref2)

            def step4():
                model.next_signal = sig_dec
                sched.batch_generator.next_inputs = mx.array([[5], [6], [7]], dtype=mx.int32)
                return sched.batch_generator.next()

            sched.action = step4
            logits_dec = sched.step()
            mx.eval(logits_dec, model.last_hidden)
            # Row 0 (gate=0): BOP1 strictly 0-ULP (-0.0), no tracker; BRL1 0-ULP identical to stock!
            self.assertEqual(int(np.array(logits_dec)[0, 0, think_end_id].view(np.uint32)), 0x80000000)
            self.assertNotIn("req-off", mlx_sc.bop.active_request_ids())
            np.testing.assert_array_equal(
                np.array(model.last_hidden)[0].view(np.uint32), stock_dec_bits[0]
            )
            # Row 1 (gate=1, in_think, latched=1): BOP1 stepped a second time (3.0 + 0.5 = 3.5); BRL1 wrote dim 7!
            self.assertAlmostEqual(float(logits_dec[1, 0, think_end_id].item()), 3.5, places=5)
            self.assertGreater(float(model.last_hidden[1, 0, 7].item()), 1.0)
            # Row 2 (gate=1, exited <think>, latched=0): BOP1 strictly 0-ULP (-0.0); BRL1 0-ULP identical to stock!
            self.assertEqual(int(np.array(logits_dec)[2, 0, think_end_id].view(np.uint32)), 0x80000000)
            np.testing.assert_array_equal(
                np.array(model.last_hidden)[2].view(np.uint32), stock_dec_bits[2]
            )

            # Verify Request fallback id (`omlx_{id}`) and `uid = 0` handling.
            from beryl_mlx.omlx_integration import _resolve_omlx_req_id

            req_uid0 = types.SimpleNamespace(uid=0)
            self.assertEqual(_resolve_omlx_req_id(req_uid0), "0")
            req_anon = types.SimpleNamespace()
            self.assertEqual(_resolve_omlx_req_id(req_anon), f"omlx_{id(req_anon)}")

            # Verify 2D [B, V] logits returned after multi-token final prefill ALSO triggers BOP1 bias.
            class _Logits2DModel(_LogitsModel):
                def __call__(self, inputs, cache=None):
                    logits3d = super().__call__(inputs, cache=cache)
                    return logits3d[:, -1, :]

            m2d = _Logits2DModel()
            attach_mlx_model(m2d, mlx_sc, model_name="omlx-bop-2d")
            try:
                req_2d = FakeRequest("req-2d", [1, 2, 3, think_start_id])
                req_2d._beryl_gate = 1
                sched.model = m2d
                sched._prefill_states = {
                    "req-2d": types.SimpleNamespace(request=req_2d, processed_tokens=0, total_tokens=4)
                }
                sig_2d = np.zeros((1, 4, hidden), dtype=np.float32)
                sig_2d[0, 3, 4] = 3.0

                def step_2d():
                    m2d.next_signal = sig_2d
                    out = m2d(mx.array([[1, 2, 3, think_start_id]], dtype=mx.int32))
                    sched._prefill_states.clear()
                    return out

                sched.action = step_2d
                logits_2d = sched.step()
                mx.eval(logits_2d)
                self.assertEqual(logits_2d.ndim, 2)
                self.assertAlmostEqual(float(logits_2d[0, think_end_id].item()), 3.0, places=5)
                # req-2d left both _prefill_states and running -> cleaned up immediately!
                self.assertNotIn("req-2d", mlx_sc.bop.active_request_ids())
            finally:
                detach_mlx_model(m2d)

            # Step 5: Complete req_pos & req_neg -> Scheduler.step() MUST clean up both BOP1 trackers & BRL1 slots!
            sched.model = model
            def step5():
                sched.running = [req_off]
                return None

            sched.action = step5
            sched.step()
            self.assertNotIn("req-pos", mlx_sc.bop.active_request_ids())
            self.assertNotIn("req-neg", mlx_sc.bop.active_request_ids())
            self.assertNotIn("req-pos", mlx_sc.lowrank.active_request_ids())
            self.assertNotIn("req-neg", mlx_sc.lowrank.active_request_ids())
        finally:
            detach_mlx_model(model)

    def test_mlx_lm_and_mlx_vlm_generate_step_no_double_bop_and_brl1_cleanup(self) -> None:
        from beryl.lowrank import (
            BRL_DTYPE_FP32,
            BRL_OP_LOWRANK_SILU,
            LowRankAdapter,
            LowRankRouteProbe,
            LowRankWriteBlock,
        )
        from beryl.probes import OverthinkConfig, OverthinkProbe, OverthinkProbeSpec
        from beryl_mlx.hooks import patch_mlx_vlm_generate
        from beryl_mlx.omlx_integration import _WATCHED_MODULES, _patch_loaded_module

        self.assertIn("mlx_vlm.generate", _WATCHED_MODULES)

        hidden, vocab = 32, 100
        think_start_id, think_end_id = 90, 91
        bop_vecs = np.zeros((1, hidden), dtype=np.float32)
        bop_vecs[0, 0] = 1.0
        bop = OverthinkProbe(
            n_layers=2,
            n_embd=hidden,
            specs=[OverthinkProbeSpec(layer=0, half=0, mu=0.0, inv_sd=1.0)],
            vecs=bop_vecs,
            cfg=OverthinkConfig(
                ema_alpha=1.0, thresh=1.0, k_consec=1.0, min_think_toks=1.0,
                bias_init=2.0, bias_step=1.0, max_bias=10.0, decay_rate=1.0,
            ),
        )
        r_vec = np.zeros((1, hidden), dtype=np.float32)
        r_vec[0, 2] = 1.0
        u_lr = np.zeros((2, hidden), dtype=np.float32)
        u_lr[0, 5] = 2.0
        lr = LowRankAdapter(
            n_layers=2,
            n_embd=hidden,
            blocks=(
                LowRankWriteBlock(
                    site=2,
                    rank=2,
                    op_kind=BRL_OP_LOWRANK_SILU,
                    B=np.zeros((2, hidden), dtype=np.float32),
                    b=np.array([1.0, 0.0], dtype=np.float32),
                    U_T=u_lr,
                ),
            ),
            route_probe=LowRankRouteProbe(
                sites=(0,),
                boundary_k=1,
                thresh=1.0,
                vecs=r_vec,
                mus=np.array([0.0], dtype=np.float32),
                inv_sds=np.array([1.0], dtype=np.float32),
            ),
            dtype_code=BRL_DTYPE_FP32,
        )
        mlx_sc = MLXBgaSidecar(None, bop=bop, lowrank=lr)

        class FakeTok:
            unk_token_id = 0

            def convert_tokens_to_ids(self, t: str) -> int:
                return {"<think>": think_start_id, "</think>": think_end_id}.get(t, 0)

        mlx_sc.set_tokenizer(FakeTok())

        class _VLMOutput:
            def __init__(self, logits: mx.array) -> None:
                self.logits = logits

        class _FakeVLMInnerLM(_BaseModule):  # type: ignore[misc,valid-type]
            def __init__(self) -> None:
                super().__init__()
                self.args = type("Args", (), {"hidden_size": hidden, "num_hidden_layers": 2})()
                self.model = _DummyInner(2, hidden)
                eye = mx.eye(hidden, dtype=mx.float32)
                for blk in self.model.layers:
                    blk.self_attn.o_proj.weight = eye
                    blk.mlp.down_proj.weight = eye
                self.last_hidden: mx.array | None = None

            def __call__(self, inputs, cache=None):
                bsz, seqlen = int(inputs.shape[0]), int(inputs.shape[1])
                x = np.zeros((bsz, seqlen, hidden), dtype=np.float32)
                x[:, :, 0] = 3.0  # strong BOP1 signal
                if seqlen > 1:
                    x[:, -1, 2] = 3.0  # boundary AutoRoute trigger
                x_mx = mx.array(x)
                for layer in self.model.layers:
                    x_mx = layer(x_mx)
                self.last_hidden = x_mx
                if cache is not None and len(cache) > 0 and hasattr(cache[0], "offset"):
                    cache[0].offset += seqlen
                return _VLMOutput(mx.zeros((bsz, seqlen, vocab), dtype=mx.float32))

        class _FakeVLM(_BaseModule):  # type: ignore[misc,valid-type]
            def __init__(self) -> None:
                super().__init__()
                self.language_model = _FakeVLMInnerLM()

            def __call__(self, input_ids, pixel_values=None, mask=None, cache=None):
                return self.language_model(input_ids, cache=cache)

        vlm = _FakeVLM()
        attach_mlx_model(vlm, mlx_sc, model_name="fake-qwen-vl")
        try:
            nudges: list[float] = []
            brl_dim5: list[float] = []

            def fake_vlm_generate_step(input_ids, model, pixel_values, mask, **kwargs):
                procs = kwargs.get("logits_processors") or []
                cache = [types.SimpleNamespace(offset=0), types.SimpleNamespace(offset=0)]
                seq = input_ids.tolist()[0]
                # Prefill via outer `vlm(input_ids, pixel_values, mask, cache=cache)`.
                out0 = model(input_ids, pixel_values, mask, cache=cache)
                mx.eval(out0.logits, model.language_model.last_hidden)
                # Prompt ends with <think> -> logits_processor applies 2.0 (NOT double-stepped to 3.0!).
                logits0 = out0.logits[:, -1, :]
                for p in procs:
                    logits0 = p(seq, logits0)
                mx.eval(logits0)
                nudges.append(float(logits0[0, think_end_id].item()))
                brl_dim5.append(float(model.language_model.last_hidden[0, -1, 5].item()))
                seq.append(12)
                yield 12, logits0

                # Decode via direct `model.language_model(tok, cache=cache)`!
                for nxt in (think_end_id, 15):
                    out_d = model.language_model(mx.array([[seq[-1]]], dtype=mx.int32), cache=cache)
                    mx.eval(out_d.logits, model.language_model.last_hidden)
                    ld = out_d.logits[:, -1, :]
                    for p in procs:
                        ld = p(seq, ld)
                    mx.eval(ld)
                    nudges.append(float(ld[0, think_end_id].item()))
                    brl_dim5.append(float(model.language_model.last_hidden[0, 0, 5].item()))
                    seq.append(nxt)
                    yield nxt, ld

            vlm_gen_mod = types.SimpleNamespace(__name__="mlx_vlm.generate", generate_step=fake_vlm_generate_step)
            patched = _patch_loaded_module("mlx_vlm.generate", vlm_gen_mod)
            self.assertIn("mlx_vlm.generate.generate_step", patched)
            self.assertIs(patch_mlx_vlm_generate, patch_mlx_lm_generate)

            prompt_ids = mx.array([[1, 2, think_start_id]], dtype=mx.int32)
            toks = [t for t, _ in vlm_gen_mod.generate_step(prompt_ids, vlm, None, None)]
            self.assertEqual(toks, [12, think_end_id, 15])
            # Exact single-stepped BOP1 ramp: 2.0 (step 0), 3.0 (step 1), 0.0 (step 2 after </think>)!
            self.assertAlmostEqual(nudges[0], 2.0, places=5)
            self.assertAlmostEqual(nudges[1], 3.0, places=5)
            self.assertEqual(nudges[2], 0.0)
            # BRL1 wrote on prefill boundary AND reused latch on both direct language_model decode steps!
            self.assertTrue(all(v > 1.0 for v in brl_dim5))
            # Generator `finally` cleaned up both BOP1 tracker and BRL1 slot!
            assert mlx_sc.bop is not None and mlx_sc.lowrank is not None
            self.assertEqual(mlx_sc.bop.active_request_ids(), set())
            self.assertEqual(mlx_sc.lowrank.active_request_ids(), set())
        finally:
            detach_mlx_model(vlm)

    def test_wheel_pth_autoloader_zero_overhead_and_env_activation(self) -> None:
        import os
        import shutil
        import subprocess
        import zipfile

        pth_src = _MLX_DIR / "beryl_mlx_autoload.pth"
        self.assertTrue(pth_src.is_file())

        with tempfile.TemporaryDirectory() as td:
            src_copy = Path(td) / "mlx_pkg"
            dist_dir = Path(td) / "dist"
            site_dir = Path(td) / "site_pkgs"
            dist_dir.mkdir()
            site_dir.mkdir()
            shutil.copytree(
                _MLX_DIR,
                src_copy,
                ignore=shutil.ignore_patterns("__pycache__", "*.egg-info", "build"),
            )

            build_code = (
                f"import os, setuptools.build_meta as bm; "
                f"os.chdir({str(src_copy)!r}); "
                f"print(bm.build_wheel({str(dist_dir)!r}))"
            )
            subprocess.run([sys.executable, "-c", build_code], capture_output=True, text=True, check=True)
            whls = list(dist_dir.glob("*.whl"))
            self.assertEqual(len(whls), 1)
            with zipfile.ZipFile(whls[0]) as zf:
                names = zf.namelist()
                self.assertIn("beryl_mlx_autoload.pth", names)
                zf.extractall(site_dir)

            base_env = {k: v for k, v in os.environ.items() if not k.startswith("BERYL_")}
            base_env["PYTHONPATH"] = str(_REPO_ROOT / "python")
            probe_code = (
                f"import site, sys; site.addsitedir({str(site_dir)!r}); "
                "print('mlx=' + str('mlx' in sys.modules), "
                "'beryl_mlx=' + str('beryl_mlx' in sys.modules), "
                "'hook=' + str(any(type(f).__name__ == '_BerylImportHook' for f in sys.meta_path)))"
            )

            # Unconfigured: 0 overhead, neither mlx nor beryl_mlx imported.
            r_off = subprocess.run([sys.executable, "-c", probe_code], env=base_env, capture_output=True, text=True, check=True)
            self.assertEqual(r_off.stderr, "")
            self.assertEqual(r_off.stdout.strip(), "mlx=False beryl_mlx=False hook=False")

            # BERYL_BGA_PATH set: auto-activates lazy import hook.
            env_path = dict(base_env)
            env_path["BERYL_BGA_PATH"] = "/tmp/nonexistent-test.bga"
            r_path = subprocess.run([sys.executable, "-c", probe_code], env=env_path, capture_output=True, text=True, check=True)
            self.assertEqual(r_path.stderr, "")
            self.assertEqual(r_path.stdout.strip(), "mlx=True beryl_mlx=True hook=True")

            # BERYL_BGA_MAP set: auto-activates lazy import hook.
            env_map = dict(base_env)
            env_map["BERYL_BGA_MAP"] = "Qwen=/tmp/nonexistent-test.bga"
            r_map = subprocess.run([sys.executable, "-c", probe_code], env=env_map, capture_output=True, text=True, check=True)
            self.assertEqual(r_map.stderr, "")
            self.assertEqual(r_map.stdout.strip(), "mlx=True beryl_mlx=True hook=True")

            # BERYL_PER_REQUEST=0 & BERYL_MODE=off without PATH/MAP: still 0 overhead, no mlx import.
            env_disabled = dict(base_env)
            env_disabled["BERYL_PER_REQUEST"] = "0"
            env_disabled["BERYL_MODE"] = "off"
            r_dis = subprocess.run([sys.executable, "-c", probe_code], env=env_disabled, capture_output=True, text=True, check=True)
            self.assertEqual(r_dis.stderr, "")
            self.assertEqual(r_dis.stdout.strip(), "mlx=False beryl_mlx=False hook=False")

            # BERYL_PER_REQUEST=1 without PATH/MAP: fail-closed hook blocks mlx_lm / mlx_vlm / omlx imports!
            block_probe = (
                f"import site, sys; site.addsitedir({str(site_dir)!r})\n"
                "for name in ('mlx_lm', 'mlx_vlm', 'omlx'):\n"
                "    try:\n"
                "        __import__(name)\n"
                "    except RuntimeError as exc:\n"
                "        assert 'beryl-mlx fail-closed' in str(exc), str(exc)\n"
                "    else:\n"
                "        raise AssertionError(f'{name} was not blocked')\n"
                "print('BLOCKED_OK')\n"
            )
            env_pr_missing = dict(base_env)
            env_pr_missing["BERYL_PER_REQUEST"] = "1"
            r_pr = subprocess.run([sys.executable, "-c", block_probe], env=env_pr_missing, capture_output=True, text=True, check=True)
            self.assertEqual(r_pr.stderr, "")
            self.assertEqual(r_pr.stdout.strip(), "BLOCKED_OK")

            # BERYL_PER_REQUEST=1 with corrupt .bga file: fail-closed hook blocks target imports!
            bad_bga = Path(td) / "corrupt.bga"
            bad_bga.write_bytes(b"NOT_A_BGA_FILE_00000000000000000000")
            env_bad = dict(base_env)
            env_bad["BERYL_PER_REQUEST"] = "1"
            env_bad["BERYL_BGA_PATH"] = str(bad_bga)
            r_bad = subprocess.run([sys.executable, "-c", block_probe], env=env_bad, capture_output=True, text=True, check=True)
            self.assertEqual(r_bad.stderr, "")
            self.assertEqual(r_bad.stdout.strip(), "BLOCKED_OK")

            # BERYL_MODE=strict without PATH/MAP: fail-closed hook blocks target imports!
            env_mode = dict(base_env)
            env_mode["BERYL_MODE"] = "strict"
            r_mode = subprocess.run([sys.executable, "-c", block_probe], env=env_mode, capture_output=True, text=True, check=True)
            self.assertEqual(r_mode.stderr, "")
            self.assertEqual(r_mode.stdout.strip(), "BLOCKED_OK")

    def test_omlx_batch_uid_generation_batch_reorder_and_fail_closed(self) -> None:
        from beryl.lowrank import BRL_DTYPE_FP32, BRL_OP_LOWRANK_SILU, LowRankAdapter, LowRankWriteBlock
        from beryl.probes import OverthinkConfig, OverthinkProbe, OverthinkProbeSpec

        hidden, vocab = 32, 100
        think_start_id, think_end_id = 90, 91
        bop_vecs = np.zeros((1, hidden), dtype=np.float32)
        bop_vecs[0, 4] = 1.0
        bop = OverthinkProbe(
            n_layers=2,
            n_embd=hidden,
            specs=[OverthinkProbeSpec(layer=0, half=0, mu=0.0, inv_sd=1.0)],
            vecs=bop_vecs,
            cfg=OverthinkConfig(
                ema_alpha=1.0, thresh=1.0, k_consec=1.0, min_think_toks=1.0,
                bias_init=3.0, bias_step=0.5, max_bias=6.0, decay_rate=1.0,
            ),
        )
        u_lr = np.zeros((2, hidden), dtype=np.float32)
        u_lr[0, 7] = 2.0
        lr = LowRankAdapter(
            n_layers=2,
            n_embd=hidden,
            blocks=(
                LowRankWriteBlock(
                    site=2,
                    rank=2,
                    op_kind=BRL_OP_LOWRANK_SILU,
                    B=np.zeros((2, hidden), dtype=np.float32),
                    b=np.array([1.0, 0.0], dtype=np.float32),
                    U_T=u_lr,
                ),
            ),
            dtype_code=BRL_DTYPE_FP32,
        )
        sc = _make_bgx3_sidecar(n_layers=2, hidden=hidden)
        mlx_sc = MLXBgaSidecar(sc, bop=bop, lowrank=lr, per_request=True, default_enabled=True)

        class FakeTok:
            unk_token_id = 0

            def convert_tokens_to_ids(self, t: str) -> int:
                return {"<think>": think_start_id, "</think>": think_end_id}.get(t, 0)

        mlx_sc.set_tokenizer(FakeTok())

        class _BatchModel(_BaseModule):  # type: ignore[misc,valid-type]
            def __init__(self) -> None:
                super().__init__()
                self.args = type("Args", (), {"hidden_size": hidden, "num_hidden_layers": 2})()
                self.model = _DummyInner(2, hidden)
                eye = mx.eye(hidden, dtype=mx.float32)
                for blk in self.model.layers:
                    blk.self_attn.o_proj.weight = eye
                    blk.mlp.down_proj.weight = eye
                self.last_hidden: mx.array | None = None

            def __call__(self, inputs, cache=None):
                bsz, seqlen = int(inputs.shape[0]), int(inputs.shape[1])
                x = np.zeros((bsz, seqlen, hidden), dtype=np.float32)
                x[:, :, 0] = 2.0  # BGA3 trigger
                x[:, :, 4] = 3.0  # BOP1 trigger
                x_mx = mx.array(x)
                for layer in self.model.layers:
                    x_mx = layer(x_mx)
                self.last_hidden = x_mx
                base_logits = np.zeros((bsz, seqlen, vocab), dtype=np.float32)
                base_logits[:, :, think_end_id] = -0.0
                return mx.array(base_logits)

        model = _BatchModel()
        attach_mlx_model(model, mlx_sc, model_name="omlx-uid-test")
        try:
            # Capture stock (gate=0) baseline.
            tg0 = set_request_gate(0)
            try:
                _ = model(mx.array([[5], [6]], dtype=mx.int32))
                mx.eval(model.last_hidden)
                stock_bits = np.array(model.last_hidden).view(np.uint32).copy()
            finally:
                reset_request_gate(tg0)

            # `running` order is [req_a (gate=0, batch_uid=101), req_b (gate=1, batch_uid=202)],
            # while `_generation_batch.uids` is REVERSED [202, 101] AND uses `uid_to_request_id` + `requests`!
            req_a = types.SimpleNamespace(
                request_id="req-A",
                batch_uid=101,
                uid=999,  # stale/distinct uid to verify batch_uid & uid_to_request_id take precedence
                _beryl_gate=0,
                prompt_token_ids=[1, think_start_id],
                output_token_ids=[5],
            )
            req_b = types.SimpleNamespace(
                request_id="req-B",
                batch_uid=202,
                uid=888,
                _beryl_gate=1,
                prompt_token_ids=[1, think_start_id],
                output_token_ids=[6],
            )

            class FakeGenBG:
                def __init__(self, m: _BatchModel) -> None:
                    self._m = m
                    self._generation_batch = types.SimpleNamespace(uids=[202, 101])

                def next(self):
                    return self._m(mx.array([[6], [5]], dtype=mx.int32))

            class ReorderSched:
                def __init__(self) -> None:
                    self.model = model
                    self.batch_generator = FakeGenBG(model)
                    self.running = [req_a, req_b]
                    self.requests = {"req-A": req_a, "req-B": req_b}
                    self.uid_to_request_id = {101: "req-A", 202: "req-B"}

                def step(self):
                    return self.batch_generator.next()

            _patch_omlx_scheduler(types.SimpleNamespace(Scheduler=ReorderSched))
            sched = ReorderSched()

            # 1. Reversed `_generation_batch.uids` [202, 101]: Row 0 MUST get req_b (gate=1), Row 1 MUST get req_a (0-ULP)!
            logits = sched.step()
            mx.eval(logits, model.last_hidden)
            self.assertAlmostEqual(float(logits[0, 0, think_end_id].item()), 3.0, places=5)
            self.assertEqual(int(np.array(logits)[1, 0, think_end_id].view(np.uint32)), 0x80000000)
            self.assertGreater(float(model.last_hidden[0, 0, 7].item()), 1.0)
            np.testing.assert_array_equal(np.array(model.last_hidden)[1].view(np.uint32), stock_bits[1])

            # 2. Unmappable UID in `_generation_batch.uids` [202, 7777]: MUST fail closed (NOT fall back to `running`!),
            # even when `per_request=False, default_enabled=True`!
            mlx_sc.per_request = False
            mlx_sc.default_enabled = True
            sched.batch_generator._generation_batch = types.SimpleNamespace(uids=[202, 7777])
            logits_fc = sched.step()
            mx.eval(logits_fc, model.last_hidden)
            # Both rows strictly 0-ULP (no BOP1 bias, no BGA3, no BRL1)!
            self.assertEqual(int(np.array(logits_fc)[0, 0, think_end_id].view(np.uint32)), 0x80000000)
            self.assertEqual(int(np.array(logits_fc)[1, 0, think_end_id].view(np.uint32)), 0x80000000)
            np.testing.assert_array_equal(np.array(model.last_hidden).view(np.uint32), stock_bits)
        finally:
            detach_mlx_model(model)

    def test_omlx_external_chunked_prefill_last_token_in_batch_generator_boundary(self) -> None:
        from beryl.lowrank import (
            BRL_DTYPE_FP32,
            BRL_OP_LOWRANK_SILU,
            LowRankAdapter,
            LowRankRouteProbe,
            LowRankWriteBlock,
        )

        hidden, vocab = 32, 100
        think_start_id, think_end_id = 90, 91
        r_vec = np.zeros((1, hidden), dtype=np.float32)
        r_vec[0, 1] = 1.0
        u_lr = np.zeros((2, hidden), dtype=np.float32)
        u_lr[0, 7] = 2.0
        lr = LowRankAdapter(
            n_layers=2,
            n_embd=hidden,
            blocks=(
                LowRankWriteBlock(
                    site=2,
                    rank=2,
                    op_kind=BRL_OP_LOWRANK_SILU,
                    B=np.zeros((2, hidden), dtype=np.float32),
                    b=np.array([1.0, 0.0], dtype=np.float32),
                    U_T=u_lr,
                ),
            ),
            route_probe=LowRankRouteProbe(
                sites=(0,),
                boundary_k=1,
                thresh=1.0,
                vecs=r_vec,
                mus=np.array([0.0], dtype=np.float32),
                inv_sds=np.array([1.0], dtype=np.float32),
            ),
            dtype_code=BRL_DTYPE_FP32,
        )
        mlx_sc = MLXBgaSidecar(None, lowrank=lr, per_request=True, default_enabled=True)

        class _SigModel(_BaseModule):  # type: ignore[misc,valid-type]
            def __init__(self) -> None:
                super().__init__()
                self.args = type("Args", (), {"hidden_size": hidden, "num_hidden_layers": 2})()
                self.model = _DummyInner(2, hidden)
                eye = mx.eye(hidden, dtype=mx.float32)
                for blk in self.model.layers:
                    blk.self_attn.o_proj.weight = eye
                    blk.mlp.down_proj.weight = eye
                self.next_signal: np.ndarray | None = None
                self.last_hidden: mx.array | None = None

            def __call__(self, inputs, cache=None):
                assert self.next_signal is not None
                x = mx.array(self.next_signal, dtype=mx.float32)
                for layer in self.model.layers:
                    x = layer(x)
                self.last_hidden = x
                return mx.zeros((int(inputs.shape[0]), int(inputs.shape[1]), vocab), dtype=mx.float32)

        model = _SigModel()
        attach_mlx_model(model, mlx_sc, model_name="omlx-ext-prefill")
        try:
            # `req_old` already completed prefill and latched 0; `req_ext` undergoes external chunked prefill on tokens[:-1].
            req_old = types.SimpleNamespace(
                request_id="req-old",
                batch_uid=10,
                _beryl_gate=1,
                prompt_token_ids=[1, 2],
                output_token_ids=[7, 8],
            )
            req_ext = types.SimpleNamespace(
                request_id="req-ext",
                batch_uid=20,
                _beryl_gate=1,
                prompt_token_ids=[1, 2, 3, 4, think_start_id],  # total len = 5
                output_token_ids=[],
            )

            class FakeBG:
                def __init__(self, m: _SigModel) -> None:
                    self._m = m
                    self._generation_batch = types.SimpleNamespace(uids=[10, 20])
                    self.next_inputs: mx.array | None = None

                def next(self):
                    assert self.next_inputs is not None
                    return self._m(self.next_inputs)

            class ExtPrefillSched:
                def __init__(self) -> None:
                    self.model = model
                    self.batch_generator = FakeBG(model)
                    self._prefill_states: dict[str, object] = {}
                    self.running: list[object] = []
                    self.action = None

                def step(self):
                    assert callable(self.action)
                    return self.action()

            _patch_omlx_scheduler(types.SimpleNamespace(Scheduler=ExtPrefillSched))
            sched = ExtPrefillSched()

            # Step 1 & 2: External chunked prefill runs `tokens[:-1]` (tokens 0..1 and 2..3 of total 5).
            pre_st = types.SimpleNamespace(request=req_ext, processed_tokens=0, total_tokens=5)
            sched._prefill_states = {"req-ext": pre_st}
            sig_chunk = np.zeros((1, 2, hidden), dtype=np.float32)
            sig_chunk[:, :, 1] = 5.0  # strong AutoRoute signal on prefix body MUST be ignored!

            def step_pre1():
                model.next_signal = sig_chunk
                _ = model(mx.array([[1, 2]], dtype=mx.int32))
                pre_st.processed_tokens = 2

            def step_pre2():
                model.next_signal = sig_chunk
                _ = model(mx.array([[3, 4]], dtype=mx.int32))
                pre_st.processed_tokens = 4
                sched._prefill_states.clear()
                sched.running = [req_old, req_ext]

            sched.action = step_pre1
            sched.step()
            mx.eval(model.last_hidden)
            self.assertEqual(float(model.last_hidden[0, 1, 7].item()), 0.0)

            sched.action = step_pre2
            sched.step()
            mx.eval(model.last_hidden)
            self.assertEqual(float(model.last_hidden[0, 1, 7].item()), 0.0)
            self.assertFalse(getattr(req_ext, "_beryl_boundary_seen", False))

            # Step 3: `req_ext`'s `last_token = tokens[-1:]` enters `BatchGenerator` with `req_old`!
            # Row 0 (req_old, already decoding): MUST NOT probe even with signal +5.0 -> stays latched 0!
            # Row 1 (req_ext, first seqlen==1 with output_token_ids==[]): MUST mark is_prompt_boundary=True -> latches 1 & writes!
            sig_bg1 = np.zeros((2, 1, hidden), dtype=np.float32)
            sig_bg1[0, 0, 1] = 5.0
            sig_bg1[1, 0, 1] = 3.0

            def step_bg1():
                model.next_signal = sig_bg1
                sched.batch_generator.next_inputs = mx.array([[8], [think_start_id]], dtype=mx.int32)
                return sched.batch_generator.next()

            sched.action = step_bg1
            sched.step()
            mx.eval(model.last_hidden)
            assert mlx_sc.lowrank is not None
            self.assertEqual(mlx_sc.lowrank.get_latched_gate("req-old"), 0)
            self.assertEqual(mlx_sc.lowrank.get_latched_gate("req-ext"), 1)
            self.assertEqual(float(model.last_hidden[0, 0, 7].item()), 0.0)
            self.assertGreater(float(model.last_hidden[1, 0, 7].item()), 1.0)
            self.assertTrue(getattr(req_ext, "_beryl_boundary_seen", False))

            # Step 4: Subsequent decode step of `req_ext` with negative AutoRoute score (-5.0) MUST keep latched 1!
            req_ext.output_token_ids = [15]
            sig_bg2 = np.zeros((2, 1, hidden), dtype=np.float32)
            sig_bg2[0, 0, 1] = 5.0
            sig_bg2[1, 0, 1] = -5.0

            def step_bg2():
                model.next_signal = sig_bg2
                sched.batch_generator.next_inputs = mx.array([[9], [15]], dtype=mx.int32)
                return sched.batch_generator.next()

            sched.action = step_bg2
            sched.step()
            mx.eval(model.last_hidden)
            self.assertEqual(mlx_sc.lowrank.get_latched_gate("req-ext"), 1)
            self.assertEqual(float(model.last_hidden[0, 0, 7].item()), 0.0)
            self.assertGreater(float(model.last_hidden[1, 0, 7].item()), 1.0)
            self.assertEqual(think_end_id, 91)
        finally:
            detach_mlx_model(model)

    def test_omlx_middleware_replay_receive_delegates_without_fake_disconnect(self) -> None:
        received_events: list[dict[str, object]] = []
        raw_receive_calls = [0]

        async def downstream(scope, receive, send):
            msg1 = await receive()
            received_events.append(msg1)
            # Second receive() simulates Starlette StreamingResponse listening for real client disconnect.
            msg2 = await receive()
            received_events.append(msg2)
            await send({"type": "http.response.start", "status": 200, "headers": []})
            await send({"type": "http.response.body", "body": b"ok"})

        mw = BerylOMLXMiddleware(downstream)

        async def run_stream():
            body = json.dumps({"model": "qwen", "stream": True, "beryl_gate": 1}).encode("utf-8")

            async def orig_receive():
                raw_receive_calls[0] += 1
                if raw_receive_calls[0] == 1:
                    return {"type": "http.request", "body": body, "more_body": False}
                return {"type": "http.custom_wait_sentinel", "seq": raw_receive_calls[0]}

            sent = []

            async def send(msg):
                sent.append(msg)

            scope = {"type": "http", "method": "POST", "path": "/v1/chat/completions", "headers": []}
            await mw(scope, orig_receive, send)
            return sent[0]["status"]

        status = asyncio.run(run_stream())
        self.assertEqual(status, 200)
        self.assertEqual(len(received_events), 2)
        self.assertEqual(received_events[0]["type"], "http.request")
        self.assertNotIn("beryl_gate", json.loads(received_events[0]["body"].decode("utf-8")))  # type: ignore[union-attr]
        # Second receive() MUST delegate to original `receive()`, NEVER fabricate `http.disconnect`!
        self.assertEqual(received_events[1], {"type": "http.custom_wait_sentinel", "seq": 2})

    def test_mlx_vlm_inputs_embeds_vision_expansion_chunked_prefill_boundary(self) -> None:
        from beryl.lowrank import (
            BRL_DTYPE_FP32,
            BRL_OP_LOWRANK_SILU,
            LowRankAdapter,
            LowRankRouteProbe,
            LowRankWriteBlock,
        )
        from beryl_mlx.hooks import patch_mlx_vlm_generate

        hidden, vocab = 32, 64
        r_vec = np.zeros((1, hidden), dtype=np.float32)
        r_vec[0, 2] = 1.0
        u_lr = np.zeros((2, hidden), dtype=np.float32)
        u_lr[0, 5] = 2.0
        lr = LowRankAdapter(
            n_layers=2,
            n_embd=hidden,
            blocks=(
                LowRankWriteBlock(
                    site=2,
                    rank=2,
                    op_kind=BRL_OP_LOWRANK_SILU,
                    B=np.zeros((2, hidden), dtype=np.float32),
                    b=np.array([1.0, 0.0], dtype=np.float32),
                    U_T=u_lr,
                ),
            ),
            route_probe=LowRankRouteProbe(
                sites=(0,),
                boundary_k=1,
                thresh=1.0,
                vecs=r_vec,
                mus=np.array([0.0], dtype=np.float32),
                inv_sds=np.array([1.0], dtype=np.float32),
            ),
            dtype_code=BRL_DTYPE_FP32,
        )

        class _EmbedLM(_BaseModule):  # type: ignore[misc,valid-type]
            def __init__(self) -> None:
                super().__init__()
                self.args = type("Args", (), {"hidden_size": hidden, "num_hidden_layers": 2})()
                self.model = _DummyInner(2, hidden)
                eye = mx.eye(hidden, dtype=mx.float32)
                for blk in self.model.layers:
                    blk.self_attn.o_proj.weight = eye
                    blk.mlp.down_proj.weight = eye
                self.hidden_trace: list[mx.array] = []

            def __call__(self, inputs=None, cache=None, inputs_embeds=None):
                if inputs_embeds is not None:
                    x = inputs_embeds
                else:
                    x = mx.zeros((int(inputs.shape[0]), int(inputs.shape[1]), hidden), dtype=mx.float32)
                seqlen = int(x.shape[1])
                for layer in self.model.layers:
                    x = layer(x)
                self.hidden_trace.append(x)
                if cache is not None and len(cache) > 0 and hasattr(cache[0], "offset"):
                    cache[0].offset += seqlen
                return mx.zeros((int(x.shape[0]), seqlen, vocab), dtype=mx.float32)

        class _ChunkedVLM(_BaseModule):  # type: ignore[misc,valid-type]
            def __init__(self) -> None:
                super().__init__()
                self.language_model = _EmbedLM()

            def get_input_embeddings(self, input_ids, pixel_values=None):
                # Expand 4 text tokens into 100 multimodal embeddings!
                emb = np.zeros((1, 100, hidden), dtype=np.float32)
                # Put negative AutoRoute signal at end of chunk 1 (idx 63) and positive signal at true end (idx 99)!
                emb[0, 63, 2] = -5.0
                emb[0, 99, 2] = 4.0
                return types.SimpleNamespace(inputs_embeds=mx.array(emb))

            def __call__(self, input_ids, pixel_values=None, mask=None, cache=None):
                feats = self.get_input_embeddings(input_ids, pixel_values)
                return self.language_model(None, cache=cache, inputs_embeds=feats.inputs_embeds)

        # Test both Path A (with get_input_embeddings) and Path B (without get_input_embeddings, via prefill_step_size).
        for use_get_emb in (True, False):
            mlx_sc = MLXBgaSidecar(None, lowrank=lr)
            vlm = _ChunkedVLM()
            if not use_get_emb:
                delattr(_ChunkedVLM, "get_input_embeddings")
            try:
                attach_mlx_model(vlm, mlx_sc, model_name=f"vlm-emb-{use_get_emb}")

                def fake_vlm_chunked_step(
                    input_ids,
                    model,
                    pixel_values,
                    mask,
                    prefill_step_size=64,
                    _use_get_emb=use_get_emb,
                    **kwargs,
                ):
                    cache = [types.SimpleNamespace(offset=0), types.SimpleNamespace(offset=0)]
                    if _use_get_emb:
                        emb = model.get_input_embeddings(input_ids, pixel_values).inputs_embeds
                    else:
                        raw_emb = np.zeros((1, 100, hidden), dtype=np.float32)
                        raw_emb[0, 63, 2] = -5.0
                        raw_emb[0, 99, 2] = 4.0
                        emb = mx.array(raw_emb)
                    # Intermediate chunk 1 (64 embeddings > text_len=4!): MUST NOT trigger premature boundary!
                    _ = model.language_model(None, cache=cache, inputs_embeds=emb[:, :64, :])
                    # Final chunk 2 (36 embeddings): MUST trigger boundary at idx 35 (overall 99)!
                    out_fin = model.language_model(None, cache=cache, inputs_embeds=emb[:, 64:100, :])
                    yield 12, out_fin[:, -1, :]
                    # Decode step (1 token): MUST reuse latched gate=1!
                    out_dec = model.language_model(mx.array([[12]], dtype=mx.int32), cache=cache)
                    yield 15, out_dec[:, -1, :]

                gen_mod = types.SimpleNamespace(__name__="mlx_vlm.generate", generate_step=fake_vlm_chunked_step)
                patch_mlx_vlm_generate(gen_mod)
                prompt_4 = mx.array([[1, 2, 3, 4]], dtype=mx.int32)
                toks = [t for t, _ in gen_mod.generate_step(prompt_4, vlm, None, None, prefill_step_size=64)]
                self.assertEqual(toks, [12, 15])
                self.assertEqual(len(vlm.language_model.hidden_trace), 3)
                h_mid, h_fin, h_dec = vlm.language_model.hidden_trace
                mx.eval(h_mid, h_fin, h_dec)
                # Chunk 1 (intermediate): dim 5 untouched across all 64 rows!
                self.assertEqual(float(mx.max(mx.abs(h_mid[:, :, 5])).item()), 0.0)
                # Chunk 2 (final): rows 0..34 untouched, row 35 (overall 99) written!
                self.assertEqual(float(mx.max(mx.abs(h_fin[:, :35, 5])).item()), 0.0)
                self.assertGreater(float(h_fin[0, 35, 5].item()), 1.0)
                # Decode: reused latched gate=1 -> written!
                self.assertGreater(float(h_dec[0, 0, 5].item()), 1.0)
                # Cleaned up on generator exit.
                assert mlx_sc.lowrank is not None
                self.assertEqual(mlx_sc.lowrank.active_request_ids(), set())
            finally:
                detach_mlx_model(vlm)
                if not use_get_emb:
                    # Restore class method for cleanliness.
                    def _restored(self, input_ids, pixel_values=None):
                        emb = np.zeros((1, 100, hidden), dtype=np.float32)
                        emb[0, 63, 2] = -5.0
                        emb[0, 99, 2] = 4.0
                        return types.SimpleNamespace(inputs_embeds=mx.array(emb))

                    _ChunkedVLM.get_input_embeddings = _restored  # type: ignore[method-assign]

    def test_brl1_public_metal_rank_gt_512_safe_and_duplicate_boundary_rejected(self) -> None:
        from beryl.lowrank import BRL_DTYPE_FP32, BRL_OP_LOWRANK_SILU, LowRankAdapter, LowRankWriteBlock
        from beryl_mlx import (
            MLXLowRankSidecar,
            apply_lowrank_silu_metal,
            apply_lowrank_silu_pure,
            apply_ortho_rot_metal,
            apply_ortho_rot_pure,
        )

        # 1. Public `apply_lowrank_silu_metal` and `apply_ortho_rot_metal` safely handle rank > 512 without OOB!
        rng = np.random.default_rng(123)
        hidden, big_rank = 540, 520
        x_np = rng.standard_normal((2, hidden)).astype(np.float32)
        x_np[:, 3] = -0.0
        x_mx = mx.array(x_np)
        gate = mx.array([1, 0], dtype=mx.uint8)
        meta = mx.array(np.array([big_rank, hidden], dtype=np.uint32))

        b_mat = mx.array((rng.standard_normal((big_rank, hidden)) * 0.02).astype(np.float32))
        bias = mx.array(np.zeros((big_rank,), dtype=np.float32))
        u_t = mx.array((rng.standard_normal((big_rank, hidden)) * 0.02).astype(np.float32))
        y_silu_m = apply_lowrank_silu_metal(x_mx, b_mat, bias, u_t, gate, meta)
        y_silu_p = apply_lowrank_silu_pure(x_mx, b_mat, bias, u_t, gate)
        mx.eval(y_silu_m, y_silu_p)
        np.testing.assert_allclose(np.array(y_silu_m)[0], np.array(y_silu_p)[0], atol=1e-5)
        self.assertEqual(y_silu_m.view(mx.uint32)[1].tolist(), x_mx.view(mx.uint32)[1].tolist())
        self.assertEqual(y_silu_m.view(mx.uint32)[1, 3].item(), 0x80000000)

        q_t = mx.array((rng.standard_normal((big_rank, hidden)) * 0.02).astype(np.float32))
        m_mat = mx.array((rng.standard_normal((big_rank, big_rank)) * 0.01).astype(np.float32))
        y_ortho_m = apply_ortho_rot_metal(x_mx, q_t, m_mat, gate, meta)
        y_ortho_p = apply_ortho_rot_pure(x_mx, q_t, m_mat, gate)
        mx.eval(y_ortho_m, y_ortho_p)
        np.testing.assert_allclose(np.array(y_ortho_m)[0], np.array(y_ortho_p)[0], atol=1e-5)
        self.assertEqual(y_ortho_m.view(mx.uint32)[1].tolist(), x_mx.view(mx.uint32)[1].tolist())
        self.assertEqual(y_ortho_m.view(mx.uint32)[1, 3].item(), 0x80000000)

        # 2. `configure_batch()` rejects duplicate `is_prompt_boundary=True` for the same slot in one batch.
        lr = LowRankAdapter(
            n_layers=1,
            n_embd=32,
            blocks=(
                LowRankWriteBlock(
                    site=0,
                    rank=2,
                    op_kind=BRL_OP_LOWRANK_SILU,
                    B=np.zeros((2, 32), dtype=np.float32),
                    b=np.zeros((2,), dtype=np.float32),
                    U_T=np.zeros((2, 32), dtype=np.float32),
                ),
            ),
            dtype_code=BRL_DTYPE_FP32,
        )
        sc_lr = MLXLowRankSidecar(lr)
        with self.assertRaises(ValueError):
            sc_lr.configure_batch(["req-dup", "req-dup"], [True, True])
        # Same req_id with only one boundary row (or two non-boundary rows) is allowed.
        sc_lr.configure_batch(["req-ok", "req-ok"], [False, True])
        sc_lr.finish_request("req-ok")

    def test_attach_mlx_nn_module_preserves_acyclic_parameter_tree(self) -> None:
        import mlx.nn as nn
        from mlx.utils import tree_flatten, tree_reduce

        hidden = 16

        class _Sub(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.proj = nn.Linear(hidden, hidden, bias=False)

            def __call__(self, x):
                return self.proj(x)

        class _Layer(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.self_attn = _Sub()
                self.mlp = _Sub()

            def __call__(self, x):
                return x + self.mlp(x + self.self_attn(x))

        class _Root(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.args = types.SimpleNamespace(hidden_size=hidden)
                self.layers = [_Layer(), _Layer()]

            def __call__(self, x):
                for lyr in self.layers:
                    x = lyr(x)
                return x

        model = _Root()
        before_keys = [k for k, _ in tree_flatten(model.parameters())]
        before_bytes = tree_reduce(lambda acc, x: acc + x.nbytes, model.parameters(), 0)

        sc_ref = _make_bgx3_sidecar(n_layers=2, hidden=hidden)
        with tempfile.TemporaryDirectory() as td:
            bga_path = Path(td) / "tree.bga"
            save_bga(bga_path, sc_ref)
            mlx_sc = MLXBgaSidecar.from_file(bga_path)
            n_hooked = attach_mlx_model(model, mlx_sc, model_name="tree-test")
            try:
                self.assertGreater(n_hooked, 0)
                # Must not introduce cyclic dict entries into mlx.nn.Module parameter trees
                # (regression for mlx_lm.generate wired_limit tree_reduce RecursionError).
                after_keys = [k for k, _ in tree_flatten(model.parameters())]
                after_bytes = tree_reduce(lambda acc, x: acc + x.nbytes, model.parameters(), 0)
                self.assertEqual(after_keys, before_keys)
                self.assertEqual(after_bytes, before_bytes)
            finally:
                detach_mlx_model(model)
            self.assertEqual([k for k, _ in tree_flatten(model.parameters())], before_keys)


if __name__ == "__main__":
    unittest.main()
