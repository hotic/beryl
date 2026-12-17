"""Unit tests for the zero-fork vLLM BGA3 plugin (custom_op, layer discovery, stage masks, 0-ULP)."""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

_VLLM_DIR = Path(__file__).resolve().parents[1]
_REPO_ROOT = _VLLM_DIR.parents[1]
for _p in (str(_VLLM_DIR), str(_REPO_ROOT / "python"), str(_REPO_ROOT / "backends/triton")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

try:
    import torch
    import torch.nn as nn
except ImportError:
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]

from beryl.format import AggGateSpec, AxisMode, BGASidecar, StageMask, TokenGate, save_bga  # noqa: E402


if torch is not None:
    from beryl_triton.sidecar import BGARuntimeSidecar  # noqa: E402
    from beryl_vllm.plugin import (  # noqa: E402
        attach_beryl_to_model,
        build_vllm_token_gates,
        discover_decoder_layers,
    )

    class _FakeAttn(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x.clone()

    class _FakeMLP(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x.clone()

    class _FakeLayer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.self_attn = _FakeAttn()
            self.mlp = _FakeMLP()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.self_attn(x)
            return self.mlp(h)

    class _FakeInnerModel(nn.Module):
        def __init__(self, n_layers: int) -> None:
            super().__init__()
            self.layers = nn.ModuleList([_FakeLayer() for _ in range(n_layers)])

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            for layer in self.layers:
                x = layer(x)
            return x

    class _FakeVLLMModel(nn.Module):
        def __init__(self, n_layers: int) -> None:
            super().__init__()
            self.model = _FakeInnerModel(n_layers)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.model(x)


@unittest.skipIf(torch is None, "PyTorch not installed")
class TestVLLMPlugin(unittest.TestCase):
    def test_build_vllm_token_gates_prefill_chunk_and_decode(self) -> None:
        # Req A: 5 prompt tokens, chunk 1 (0..2) -> all PREFILL;
        # Req B: 4 prompt tokens, chunk 2 (2..3) -> pos 2 PREFILL, pos 3 ANSWER;
        # Req C: decode step (pos 10 >= prompt 10) -> ANSWER;
        # Req D: gate=0 disabled -> all 0.
        # Default K=0 (unconfirmed provenance): all prompt tokens < num_prompt stay PREFILL; decode >= num_prompt is ANSWER.
        gates_k0 = build_vllm_token_gates(
            req_ids=["rA", "rB", "rC", "rD"],
            num_scheduled_tokens={"rA": 3, "rB": 2, "rC": 1, "rD": 2},
            num_prompt_tokens=[5, 4, 10, 4],
            num_computed_tokens=[0, 2, 10, 0],
            req_gates={"rA": 1, "rB": 1, "rC": 1, "rD": 0},
        )
        pre = int(TokenGate.ENABLE | TokenGate.IN_PREFILL)
        ans = int(TokenGate.ENABLE | TokenGate.IN_ANSWER)
        self.assertEqual(gates_k0, [pre, pre, pre, pre, pre, ans, 0, 0])

        # Explicit frozen prefill_tail_tokens=1: Req B's final prompt token (pos 3 of 4) becomes ANSWER.
        gates_k1 = build_vllm_token_gates(
            req_ids=["rA", "rB", "rC", "rD"],
            num_scheduled_tokens={"rA": 3, "rB": 2, "rC": 1, "rD": 2},
            num_prompt_tokens=[5, 4, 10, 4],
            num_computed_tokens=[0, 2, 10, 0],
            req_gates={"rA": 1, "rB": 1, "rC": 1, "rD": 0},
            prefill_tail_tokens=1,
        )
        self.assertEqual(gates_k1, [pre, pre, pre, pre, ans, ans, 0, 0])

    def test_attach_hooks_bgx3_consensus_stage_and_zero_ulp(self) -> None:
        n_layers, n_embd = 2, 16
        p4 = np.zeros((2 * n_layers, 1, 4), dtype=np.float32)
        dv = np.zeros((2 * n_layers, 1, n_embd), dtype=np.float32)
        dt = np.zeros((2 * n_layers, 1, n_embd), dtype=np.float32)
        # Active at sites 0, 1, 2 with 2-of-3 consensus and DECODE-only stage mask.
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
        sc_spec = BGASidecar(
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

        with tempfile.TemporaryDirectory() as td:
            bga_path = Path(td) / "vllm_test.bga"
            save_bga(bga_path, sc_spec)

            model = _FakeVLLMModel(n_layers)
            self.assertEqual(len(discover_decoder_layers(model)), n_layers)

            sidecar = BGARuntimeSidecar(bga_path, device="cpu", per_request_gate=True)
            handles = attach_beryl_to_model(model, sidecar, use_custom_op=True)
            self.assertEqual(len(handles), 3)  # sites 0, 1, 2 active; site 3 skipped

            # Row 0: gate=0 -> 0-ULP unchanged.
            # Row 1: gate=1 IN_PREFILL -> DECODE stage mask blocks -> 0-ULP unchanged.
            # Row 2: gate=1 IN_ANSWER, below thresh (0.2 < 0.5) -> 0-ULP unchanged.
            # Row 3: gate=1 IN_ANSWER, above thresh (3.0 > 0.5) -> 2-of-3 consensus triggers -> erased!
            x = torch.zeros((4, n_embd), dtype=torch.float32)
            x[0, 0] = 3.0
            x[1, 0] = 3.0
            x[2, 0] = 0.2
            x[3, 0] = 3.0
            x_ref = x.clone()

            gates = [
                0,
                int(TokenGate.ENABLE | TokenGate.IN_PREFILL),
                int(TokenGate.ENABLE | TokenGate.IN_ANSWER),
                int(TokenGate.ENABLE | TokenGate.IN_ANSWER),
            ]
            sidecar.update_token_gate(gates, total_rows=4)
            out = model(x)

            # Bitwise 0-ULP on rows 0, 1, 2.
            self.assertTrue(torch.equal(out[0], x_ref[0]))
            self.assertTrue(torch.equal(out[1], x_ref[1]))
            self.assertTrue(torch.equal(out[2], x_ref[2]))
            # Row 3: site 0 votes (1/2, stays 3.0), site 1 votes (2/2 -> opens and erases 3.0 -> 0.0!).
            self.assertAlmostEqual(float(out[3, 0]), 0.0, places=5)

    def test_vllm_http_middleware_content_salt_and_bop_logits(self) -> None:
        import asyncio
        import json
        from beryl.bundle import save_bundle
        from beryl.probes import OverthinkConfig, OverthinkProbe, OverthinkProbeSpec
        from beryl_vllm.plugin import (
            BerylVLLMAsgiMiddleware,
            _CURRENT_REQ_GATE,
            apply_bop_to_logits,
            make_cache_salt,
        )

        # 1. Test unified ASGI middleware (Header OR Body -> 200; conflict/bool -> 400).
        observed: dict[str, object] = {}

        async def downstream(scope, receive, send):
            msg = await receive()
            observed["gate"] = _CURRENT_REQ_GATE.get()
            observed["body"] = json.loads(msg["body"].decode("utf-8"))
            await send({"type": "http.response.start", "status": 200, "headers": []})
            await send({"type": "http.response.body", "body": b"{}"})

        mw = BerylVLLMAsgiMiddleware(downstream)

        async def call(hdrs, body):
            sent = []
            raw = json.dumps(body).encode("utf-8")
            done = False

            async def recv():
                nonlocal done
                if not done:
                    done = True
                    return {"type": "http.request", "body": raw, "more_body": False}
                return {"type": "http.disconnect"}

            async def send(m):
                sent.append(m)

            await mw({"type": "http", "method": "POST", "path": "/v1/chat/completions", "headers": hdrs}, recv, send)
            return sent[0]["status"]

        self.assertEqual(asyncio.run(call([(b"x-beryl-gate", b"1")], {"model": "m"})), 200)
        self.assertEqual(observed["gate"], 1)
        self.assertEqual(asyncio.run(call([], {"model": "m", "beryl_gate": 1})), 200)
        self.assertNotIn("beryl_gate", observed["body"])
        self.assertEqual(asyncio.run(call([(b"x-beryl-gate", b"0")], {"model": "m", "beryl_gate": 1})), 400)

        # 2. Test super `.bga` with embedded BOP1 inside vLLM model hook + logit bias.
        n_layers, n_embd = 2, 16
        bop = OverthinkProbe(
            n_layers=n_layers,
            n_embd=n_embd,
            specs=[OverthinkProbeSpec(layer=0, half=0, mu=0.0, inv_sd=1.0)],
            vecs=np.eye(1, n_embd, dtype=np.float32),
            cfg=OverthinkConfig(
                ema_alpha=1.0, thresh=1.0, k_consec=1.0, min_think_toks=1.0,
                bias_init=3.0, bias_step=0.5, max_bias=6.0, decay_rate=1.0,
            ),
        )
        with tempfile.TemporaryDirectory() as td:
            p = save_bundle(Path(td) / "vllm_probe_only.bga", bop=bop)
            model = _FakeVLLMModel(n_layers)
            sc = BGARuntimeSidecar(p, device="cpu")
            handles = attach_beryl_to_model(model, sc, use_custom_op=False)
            self.assertEqual(len(handles), 1)
            self.assertEqual(make_cache_salt(1, digest="aabbccddeeff"), "__beryl_gate:1:aabbccddeeff__")

            x = torch.zeros((2, n_embd), dtype=torch.float32)
            x[0, 0] = 2.5
            x[1, 0] = 0.1
            x_ref = x.clone()
            out = model(x)
            self.assertTrue(torch.equal(out.view(torch.int32), x_ref.view(torch.int32)))

            logits = torch.zeros((2, 10), dtype=torch.float32)
            # Omitting in_think_flags or mismatched row count must fail closed (0-ULP no-op).
            apply_bop_to_logits(sc, logits, ["r0", "r1"], think_end_id=4)
            self.assertEqual(float(logits[0, 4].item()), 0.0)
            apply_bop_to_logits(sc, logits, ["r0"], think_end_id=4, in_think_flags=[True])
            self.assertEqual(float(logits[0, 4].item()), 0.0)

            apply_bop_to_logits(sc, logits, ["r0", "r1"], think_end_id=4, in_think_flags=[True, True])
            self.assertAlmostEqual(float(logits[0, 4].item()), 3.0, places=5)
            self.assertEqual(float(logits[1, 4].item()), 0.0)

    def test_cuda_triton_and_vllm_register_idempotent(self) -> None:
        if not torch.cuda.is_available():
            self.skipTest("CUDA device not available")
        n_layers, n_embd = 2, 128
        p4 = np.zeros((2 * n_layers, 1, 4), dtype=np.float32)
        dv = np.zeros((2 * n_layers, 1, n_embd), dtype=np.float32)
        dt = np.zeros((2 * n_layers, 1, n_embd), dtype=np.float32)
        for s in (0, 1):
            p4[s, 0] = [1.0, 0.0, 0.0, 0.5]
            dv[s, 0, 0] = 1.0
            dt[s, 0, 0] = 1.0
        sc_spec = BGASidecar(
            version=3,
            n_layers=n_layers,
            n_embd=n_embd,
            params4=p4,
            dir_v=dv,
            det_v=dt,
            axis_modes=[AxisMode.LINEAR],
            axis_stage_masks=[StageMask.ANSWER],
        )
        with tempfile.TemporaryDirectory() as td:
            bga_path = Path(td) / "vllm_cuda.bga"
            save_bga(bga_path, sc_spec)
            model = _FakeVLLMModel(n_layers).to("cuda")
            sidecar = BGARuntimeSidecar(bga_path, device="cuda", per_request_gate=True)
            attach_beryl_to_model(model, sidecar, use_custom_op=True)

            x = torch.zeros((3, n_embd), dtype=torch.bfloat16, device="cuda")
            x[:, 0] = 4.0
            x_ref = x.clone()
            sidecar.update_token_gate(
                [0, int(TokenGate.ENABLE | TokenGate.IN_PREFILL), int(TokenGate.ENABLE | TokenGate.IN_ANSWER)],
                total_rows=3,
            )
            # Run under torch.compile(fullgraph=True) to verify zero graph break.
            compiled = torch.compile(model, fullgraph=True)
            out = compiled(x)
            self.assertTrue(torch.equal(out[0], x_ref[0]))
            self.assertTrue(torch.equal(out[1], x_ref[1]))
            self.assertLess(abs(float(out[2, 0])), 0.05)


if __name__ == "__main__":
    unittest.main()
