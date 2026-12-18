"""Unit tests for the zero-fork vLLM BGA3 plugin (custom_op, layer discovery, stage masks, 0-ULP)."""

from __future__ import annotations

import os
from pathlib import Path
import sys
import tempfile
import types
from typing import Any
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


class TestVLLMProtocolHelpers(unittest.TestCase):
    def test_vllm_bga_map_and_spec_think_truncation_protocol(self) -> None:
        from beryl_triton.sglang_protocol import (
            resolve_bga_path_for_model,
            truncate_spec_tokens_at_think_close,
        )

        old_map = os.environ.get("BERYL_BGA_MAP")
        old_path = os.environ.get("BERYL_BGA_PATH")
        try:
            os.environ.pop("BERYL_BGA_PATH", None)
            with tempfile.TemporaryDirectory() as td:
                p_a = Path(td) / "model_a.bga"
                p_b = Path(td) / "model_b.bga"
                sc_a = BGASidecar(
                    version=3,
                    n_layers=2,
                    n_embd=16,
                    params4=np.zeros((4, 1, 4), dtype=np.float32),
                    dir_v=np.zeros((4, 1, 16), dtype=np.float32),
                    axis_modes=[AxisMode.LINEAR],
                )
                save_bga(p_a, sc_a)
                save_bga(p_b, sc_a)
                os.environ["BERYL_BGA_MAP"] = f"Qwen3-8B={p_a},*={p_b}"
                self.assertEqual(resolve_bga_path_for_model("Qwen/Qwen3-8B"), str(p_a))
                self.assertEqual(resolve_bga_path_for_model("Llama-3-8B"), str(p_b))

            # Single-token and multi-token KMP truncation past </think> with persistent matched state.
            self.assertEqual(truncate_spec_tokens_at_think_close([5, 99, 6, 7], True, 99), ([5, 99], 0, True))
            self.assertEqual(
                truncate_spec_tokens_at_think_close([5, 99, 6, 7], False, 99), ([5, 99, 6, 7], 0, False)
            )
            self.assertEqual(
                truncate_spec_tokens_at_think_close([3, 3, 4, 8, 9], True, None, think_close_seq=[3, 4]),
                ([3, 3, 4], 0, True),
            )
            t1, m1, h1 = truncate_spec_tokens_at_think_close([10, 3], True, None, think_close_seq=[3, 4], prev_matched=0)
            self.assertEqual((t1, m1, h1), ([10, 3], 1, False))
            t2, m2, h2 = truncate_spec_tokens_at_think_close([4, 20], True, None, think_close_seq=[3, 4], prev_matched=m1)
            self.assertEqual((t2, m2, h2), ([4], 0, True))
        finally:
            if old_map is None:
                os.environ.pop("BERYL_BGA_MAP", None)
            else:
                os.environ["BERYL_BGA_MAP"] = old_map
            if old_path is None:
                os.environ.pop("BERYL_BGA_PATH", None)
            else:
                os.environ["BERYL_BGA_PATH"] = old_path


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

        # Decode tokens inside `<think>` receive ENABLE | IN_THINK while prompt tail stays IN_ANSWER.
        think = int(TokenGate.ENABLE | TokenGate.IN_THINK)
        gates_think = build_vllm_token_gates(
            req_ids=["rB", "rC"],
            num_scheduled_tokens={"rB": 2, "rC": 1},
            num_prompt_tokens=[4, 10],
            num_computed_tokens=[2, 10],
            req_gates={"rB": 1, "rC": 1},
            prefill_tail_tokens=1,
            in_think_flags={"rB": True, "rC": True},
        )
        self.assertEqual(gates_think, [pre, ans, think])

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

        # Verify `_replay_receive()` delegates subsequent calls to original `receive()` (never fakes http.disconnect).
        second_ev: list[dict] = []

        async def streaming_downstream(scope, receive, send):
            _ = await receive()
            second_ev.append(await receive())
            await send({"type": "http.response.start", "status": 200, "headers": []})
            await send({"type": "http.response.body", "body": b"{}"})

        mw_stream = BerylVLLMAsgiMiddleware(streaming_downstream)

        async def call_stream():
            n = 0

            async def orig_recv():
                nonlocal n
                n += 1
                if n == 1:
                    return {"type": "http.request", "body": b'{"model":"m","beryl_gate":1}', "more_body": False}
                return {"type": "http.stream_keepalive", "seq": 2}

            async def send(_m):
                pass

            await mw_stream(
                {"type": "http", "method": "POST", "path": "/v1/chat/completions", "headers": []},
                orig_recv,
                send,
            )

        asyncio.run(call_stream())
        self.assertEqual(second_ev, [{"type": "http.stream_keepalive", "seq": 2}])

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

            # Mixed prefill+decode continuous batch: r_pre occupies rows 0..2 (score at row 2 = 0.1),
            # r_dec occupies row 3 (score at row 3 = 2.5), while r_off has gate=0 (0-ULP bypass).
            x_mix = torch.zeros((5, n_embd), dtype=torch.float32)
            x_mix[0, 0] = 9.0  # non-final prompt token of r_pre MUST NOT trigger BOP1!
            x_mix[2, 0] = 0.1  # final prompt token of r_pre -> benign
            x_mix[3, 0] = 2.5  # decode token of r_dec -> triggers!
            x_mix[4, 0] = 9.0  # decode token of r_off (gate=0) -> 0-ULP bypass!
            _ = model(x_mix)
            logits_mix = torch.zeros((3, 10), dtype=torch.float32)
            apply_bop_to_logits(
                sc,
                logits_mix,
                ["r_pre", "r_dec", "r_off"],
                think_end_id=4,
                in_think_flags=[True, True, True],
                req_gates={"r_pre": 1, "r_dec": 1, "r_off": 0},
                score_row_indices=[2, 3, 4],
            )
            self.assertEqual(float(logits_mix[0, 4].item()), 0.0)
            self.assertAlmostEqual(float(logits_mix[1, 4].item()), 3.0, places=5)
            self.assertEqual(float(logits_mix[2, 4].item()), 0.0)

        # 3. Test build_vllm_lowrank_rows + Gemma sandwich post-norm & layer mismatch fail-closed.
        from beryl_vllm.plugin import build_vllm_lowrank_rows

        rids_lr, bnds_lr = build_vllm_lowrank_rows(
            req_ids=["r_pre", "r_dec", "r_off"],
            num_scheduled_tokens={"r_pre": 3, "r_dec": 1, "r_off": 2},
            num_prompt_tokens=[3, 5, 2],
            num_computed_tokens=[0, 5, 0],
            req_gates={"r_pre": 1, "r_dec": 1, "r_off": 0},
        )
        self.assertEqual(rids_lr, [None, None, "r_pre", "r_dec", None, None])
        self.assertEqual(bnds_lr, [False, False, True, False, False, False])

        with tempfile.TemporaryDirectory() as td:
            p_mm = save_bundle(Path(td) / "mm.bga", bop=bop)
            sc_mm = BGARuntimeSidecar(p_mm, device="cpu")
            wrong_layers_model = _FakeVLLMModel(n_layers + 1)
            with self.assertRaises(RuntimeError):
                attach_beryl_to_model(wrong_layers_model, sc_mm, use_custom_op=False)

            # 4. Intermediate chunked-prefill steps (`sample_valid_flags=[False, True]`) MUST NOT advance
            # BOP1 streak/token counters on unfinished prompt chunks!
            model_ok = _FakeVLLMModel(n_layers)
            attach_beryl_to_model(model_ok, sc_mm, use_custom_op=False)
            x_chunk = torch.zeros((2, n_embd), dtype=torch.float32)
            x_chunk[:, 0] = 2.5
            _ = model_ok(x_chunk)
            logits_chunk = torch.zeros((2, 10), dtype=torch.float32)
            apply_bop_to_logits(
                sc_mm,
                logits_chunk,
                ["r_mid_chunk", "r_decode_ready"],
                think_end_id=4,
                in_think_flags=[True, True],
                sample_valid_flags=[False, True],
            )
            self.assertEqual(float(logits_chunk[0, 4].item()), 0.0)
            self.assertAlmostEqual(float(logits_chunk[1, 4].item()), 3.0, places=5)
            assert sc_mm.bop is not None
            self.assertNotIn("r_mid_chunk", sc_mm.bop._trackers)
            self.assertIn("r_decode_ready", sc_mm.bop._trackers)

            # 5. 0-token finish batch (`sync_vllm_request_lifecycle`) cleans up trackers & gate dicts!
            from beryl_vllm.plugin import _STATE, _assert_vllm_supported_parallelism, sync_vllm_request_lifecycle

            _STATE["req_gate_by_id"]["r_decode_ready"] = 1
            _STATE["req_tail_k_by_id"]["r_decode_ready"] = 4
            zero_tok_sched_out = types.SimpleNamespace(
                scheduled_new_reqs=[],
                finished_req_ids=["r_decode_ready"],
                num_scheduled_tokens={},
                total_num_scheduled_tokens=0,
            )
            sync_vllm_request_lifecycle(zero_tok_sched_out, sc_mm)
            self.assertNotIn("r_decode_ready", _STATE["req_gate_by_id"])
            self.assertNotIn("r_decode_ready", _STATE["req_tail_k_by_id"])
            self.assertNotIn("r_decode_ready", sc_mm.bop._trackers)

            # 6. Multi-token speculative verification updates `<think>` causally per position!
            verify_gates = build_vllm_token_gates(
                req_ids=["r_spec"],
                num_scheduled_tokens={"r_spec": 3},
                num_prompt_tokens=[2],
                num_computed_tokens=[2],
                in_think_flags=[True],
                req_token_ids=[[10, 90, 5, 91, 6]],  # pos 2: tok 5 (THINK), pos 3: tok 91 (ANSWER), pos 4: tok 6 (ANSWER)
                think_start_id=90,
                think_end_id=91,
            )
            self.assertEqual(
                verify_gates,
                [
                    int(TokenGate.ENABLE | TokenGate.IN_THINK),
                    int(TokenGate.ENABLE | TokenGate.IN_ANSWER),
                    int(TokenGate.ENABLE | TokenGate.IN_ANSWER),
                ],
            )

            # 7. PassConfig.enable_sp and async_scheduling (with BOP1) fail closed!
            fake_runner_sp = types.SimpleNamespace(
                vllm_config=types.SimpleNamespace(
                    compilation_config=types.SimpleNamespace(
                        pass_config=types.SimpleNamespace(enable_sp=True)
                    )
                )
            )
            with self.assertRaisesRegex(RuntimeError, "enable_sp"):
                _assert_vllm_supported_parallelism(fake_runner_sp)

            old_bga_env = os.environ.get("BERYL_BGA_PATH")
            os.environ["BERYL_BGA_PATH"] = str(p_mm)
            try:
                fake_runner_async = types.SimpleNamespace(
                    vllm_config=types.SimpleNamespace(
                        scheduler_config=types.SimpleNamespace(async_scheduling=True)
                    )
                )
                with self.assertRaisesRegex(RuntimeError, "async_scheduling"):
                    _assert_vllm_supported_parallelism(fake_runner_async)
            finally:
                if old_bga_env is None:
                    os.environ.pop("BERYL_BGA_PATH", None)
                else:
                    os.environ["BERYL_BGA_PATH"] = old_bga_env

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

    def test_vllm_sampler_fallback_spec_truncation_hot_reload_and_bga_map(self) -> None:
        from beryl.bundle import save_bundle
        from beryl.probes import OverthinkConfig, OverthinkProbe, OverthinkProbeSpec
        from beryl_vllm import plugin as vplug

        # 1. Direct truncate_vllm_spec_output checks: 2D tensor + nested list + spec_token_ids +
        # cross-step persistent KMP + hybrid `num_accepted_tokens_cpu` sync!
        ib_hybrid = types.SimpleNamespace(
            req_id_to_index={"r0": 0, "r1": 1},
            num_accepted_tokens_cpu=np.array([4, 4], dtype=np.int32),
        )
        tok_2d = torch.tensor([[10, 99, 20, 21], [10, 99, 20, 21]], dtype=torch.int64)
        spec_out = types.SimpleNamespace(
            sampled_token_ids=tok_2d,
            spec_token_ids=[[1, 1, 2, 70, 71], [1, 1, 2, 70, 71]],
        )
        vplug.truncate_vllm_spec_output(
            spec_out,
            req_in_think=[True, False],
            think_end_id=99,
            think_close_seq=(1, 1, 2),
            stage_or_bop_active=True,
            req_ids=["r0", "r1"],
            input_batch=ib_hybrid,
        )
        self.assertEqual(spec_out.sampled_token_ids[0].tolist(), [10, 99, -1, -1])
        self.assertEqual(spec_out.sampled_token_ids[1].tolist(), [10, 99, 20, 21])
        self.assertEqual(spec_out.spec_token_ids[0], [1, 1, 2])
        self.assertEqual(spec_out.spec_token_ids[1], [1, 1, 2, 70, 71])
        # Hybrid `num_accepted_tokens_cpu` synchronized for truncated row 0 (4 -> 2), row 1 unchanged (4).
        self.assertEqual(ib_hybrid.num_accepted_tokens_cpu.tolist(), [2, 4])

        # Cross-step KMP persistence without single `think_end_id` (pure multi-token close seq).
        kmp_vllm: dict[str, int] = {}
        step1_out = types.SimpleNamespace(sampled_token_ids=torch.tensor([[10, 1, -1, -1]], dtype=torch.int64))
        vplug.truncate_vllm_spec_output(
            step1_out,
            req_in_think=[True],
            think_end_id=None,
            think_close_seq=(1, 1, 2),
            stage_or_bop_active=True,
            req_ids=["r_kmp"],
            kmp_state=kmp_vllm,
        )
        self.assertEqual(kmp_vllm["r_kmp"], 1)
        ib_kmp = types.SimpleNamespace(req_id_to_index={"r_kmp": 0}, num_accepted_tokens_cpu=np.array([4], dtype=np.int32))
        step2_out = types.SimpleNamespace(sampled_token_ids=torch.tensor([[1, 2, 80, 81]], dtype=torch.int64))
        vplug.truncate_vllm_spec_output(
            step2_out,
            req_in_think=[True],
            think_end_id=None,
            think_close_seq=(1, 1, 2),
            stage_or_bop_active=True,
            req_ids=["r_kmp"],
            kmp_state=kmp_vllm,
            input_batch=ib_kmp,
        )
        self.assertEqual(kmp_vllm["r_kmp"], 0)
        self.assertEqual(step2_out.sampled_token_ids[0].tolist(), [1, 2, -1, -1])
        self.assertEqual(int(ib_kmp.num_accepted_tokens_cpu[0]), 2)

        # 2. Refactored GPUModelRunner WITHOUT `_sample` (fallback to `sample_tokens` + `sampler.forward`),
        # combined with `BERYL_BGA_MAP` selection and `BERYL_BGA_HOT_RELOAD=1` in `_prepare_inputs`.
        n_layers, n_embd = 2, 16
        tok_start, tok_end = 8, 9

        def _make_bga_and_bop(w0: float, bias_init: float):
            p4 = np.zeros((2 * n_layers, 1, 4), dtype=np.float32)
            dv = np.zeros((2 * n_layers, 1, n_embd), dtype=np.float32)
            dt = np.zeros((2 * n_layers, 1, n_embd), dtype=np.float32)
            p4[0, 0] = [w0, 0.0, 0.0, 0.5]
            dv[0, 0, 0] = dt[0, 0, 0] = 1.0
            sc = BGASidecar(
                version=3,
                n_layers=n_layers,
                n_embd=n_embd,
                params4=p4,
                dir_v=dv,
                det_v=dt,
                axis_modes=[AxisMode.LINEAR_THINK_ONLY],
                axis_stage_masks=[StageMask.THINK],
            )
            bop = OverthinkProbe(
                n_layers=n_layers,
                n_embd=n_embd,
                specs=[OverthinkProbeSpec(layer=0, half=0, mu=0.0, inv_sd=1.0)],
                vecs=np.eye(1, n_embd, dtype=np.float32),
                cfg=OverthinkConfig(
                    ema_alpha=1.0, thresh=1.0, k_consec=1.0, min_think_toks=1.0,
                    bias_init=bias_init, bias_step=0.5, max_bias=10.0, decay_rate=1.0,
                ),
            )
            return sc, bop

        class _FakeTok:
            unk_token_id = 0

            def convert_tokens_to_ids(self, s: str) -> int:
                return {"<think>": tok_start, "</think>": tok_end}.get(s, -1)

        class _FakeSampler(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.seen_logits: list[torch.Tensor] = []

            def forward(self, logits: torch.Tensor, sampling_metadata=None):
                self.seen_logits.append(logits.detach().clone())
                return types.SimpleNamespace(
                    sampled_token_ids=torch.tensor([[11, tok_end, 12, 13], [11, tok_end, 12, 13]], dtype=torch.int64)
                )

        class _RefactoredGPUModelRunner:
            # Intentionally omits `_sample` to exercise `sample_tokens` + `sampler.forward` fallback.
            def __init__(self) -> None:
                self.device = torch.device("cpu")
                self.model = None
                self.model_config = types.SimpleNamespace(model="Qwen/Qwen3-Refactored")
                self.tokenizer = _FakeTok()
                self.sampler = _FakeSampler()
                self.input_batch = types.SimpleNamespace(
                    req_ids=["r0", "r1"],
                    req_id_to_index={"r0": 0, "r1": 1},
                    num_prompt_tokens=[2, 2],
                    num_computed_tokens_cpu=[2, 2],
                    num_tokens_no_spec=[2, 2],
                    token_ids_cpu=np.array([[1, tok_start, 0], [1, 2, 0]], dtype=np.int64),
                )

            def load_model(self) -> None:
                self.model = _FakeVLLMModel(n_layers)

            def _prepare_inputs(self, scheduler_output):
                return scheduler_output

            def sample_tokens(self, logits: torch.Tensor):
                return self.sampler.forward(logits)

        fake_vllm = types.ModuleType("vllm")
        fake_v1 = types.ModuleType("vllm.v1")
        fake_worker = types.ModuleType("vllm.v1.worker")
        fake_runner_mod = types.ModuleType("vllm.v1.worker.gpu_model_runner")
        fake_runner_mod.GPUModelRunner = _RefactoredGPUModelRunner  # type: ignore[attr-defined]

        saved_mods = {
            k: sys.modules.get(k)
            for k in ("vllm", "vllm.v1", "vllm.v1.worker", "vllm.v1.worker.gpu_model_runner")
        }
        saved_env = {
            k: os.environ.get(k)
            for k in ("BERYL_BGA_PATH", "BERYL_BGA_MAP", "BERYL_BGA_HOT_RELOAD", "BERYL_PER_REQUEST")
        }
        saved_state = {
            k: (dict(v) if isinstance(v, dict) else (list(v) if isinstance(v, list) else v))
            for k, v in vplug._STATE.items()
        }

        try:
            sys.modules["vllm"] = fake_vllm
            sys.modules["vllm.v1"] = fake_v1
            sys.modules["vllm.v1.worker"] = fake_worker
            sys.modules["vllm.v1.worker.gpu_model_runner"] = fake_runner_mod

            vplug._STATE["patched_runner"] = False
            vplug._STATE["sidecars"].clear()
            vplug._STATE["digest_by_path"].clear()
            vplug._STATE["meta_by_path"].clear()
            vplug._STATE["req_gate_by_id"].clear()
            vplug._STATE["kmp_matched_by_req"].clear()
            vplug._STATE["model_name"] = None
            vplug._STATE["bound_bga_path"] = None
            vplug._STATE["resolved_think_ids"] = None
            vplug._STATE["engine_tokenizer"] = None

            with tempfile.TemporaryDirectory() as td:
                p_qwen = Path(td) / "qwen_refactored.bga"
                sc1, bop1 = _make_bga_and_bop(w0=0.5, bias_init=3.0)
                save_bundle(p_qwen, sidecar=sc1, bop=bop1)

                os.environ.pop("BERYL_BGA_PATH", None)
                os.environ["BERYL_BGA_MAP"] = f"Qwen3-Refactored={p_qwen}"
                os.environ["BERYL_BGA_HOT_RELOAD"] = "1"
                os.environ.pop("BERYL_PER_REQUEST", None)

                self.assertTrue(vplug._patch_gpu_model_runner())
                runner = _RefactoredGPUModelRunner()
                runner.load_model()

                sc = vplug._STATE["sidecars"].get("cpu")
                self.assertIsNotNone(sc)
                assert sc is not None and sc.table is not None and sc.bop is not None
                self.assertEqual(sc.path, str(p_qwen))
                self.assertTrue(sc.hot_reload)
                p4_ptr_before = sc.table.params4.data_ptr()

                # Prepare inputs, run model forward, then sample via refactored `sample_tokens`.
                sched_out = types.SimpleNamespace(
                    scheduled_new_reqs=[],
                    finished_req_ids=[],
                    num_scheduled_tokens={"r0": 1, "r1": 1},
                    total_num_scheduled_tokens=2,
                )
                runner._prepare_inputs(sched_out)
                x = torch.zeros((2, n_embd), dtype=torch.float32)
                x[0, 0] = 3.0  # in_think -> BOP1 fires (3.0 > 1.0)
                x[1, 0] = 3.0  # not in_think -> BOP1 skipped
                assert runner.model is not None
                _ = runner.model(x)

                logits = torch.zeros((2, 16), dtype=torch.float32)
                out = runner.sample_tokens(logits)
                # BOP1 applied ONCE (3.0, not double-applied 6.0!) to row 0 </think> only.
                self.assertAlmostEqual(float(runner.sampler.seen_logits[-1][0, tok_end].item()), 3.0, places=5)
                self.assertEqual(float(runner.sampler.seen_logits[-1][1, tok_end].item()), 0.0)
                # Speculative multi-token output truncated after </think> for row 0, intact for row 1.
                self.assertEqual(out.sampled_token_ids[0].tolist(), [11, tok_end, -1, -1])
                self.assertEqual(out.sampled_token_ids[1].tolist(), [11, tok_end, 12, 13])

                # Hot-reload drain boundary in `_prepare_inputs`:
                # 1) Pure BOP1 tuning (same residual_digest) reloads IMMEDIATELY even while requests are in flight!
                _, bop_tuned = _make_bga_and_bop(w0=0.5, bias_init=6.0)
                save_bundle(p_qwen, sidecar=sc1, bop=bop_tuned)
                st_b = os.stat(p_qwen)
                os.utime(p_qwen, ns=(st_b.st_atime_ns, st_b.st_mtime_ns + 5_000_000_000))
                runner._prepare_inputs(sched_out)
                self.assertEqual(sc.table.params4.data_ptr(), p4_ptr_before)
                self.assertAlmostEqual(sc.bop.cfg.bias_init, 6.0, places=5)

                # 2) Residual weight change is DEFERRED while `input_batch.req_ids` is non-empty,
                #    then commits immediately once in-flight requests drain!
                sc2, bop2 = _make_bga_and_bop(w0=1.0, bias_init=7.0)
                save_bundle(p_qwen, sidecar=sc2, bop=bop2)
                st_r = os.stat(p_qwen)
                os.utime(p_qwen, ns=(st_r.st_atime_ns, st_r.st_mtime_ns + 10_000_000_000))
                runner._prepare_inputs(sched_out)
                self.assertAlmostEqual(float(sc.table.params4[0, 0, 0].item()), 0.5, places=5)  # deferred!

                # Drain batch and clear active reqs -> residual change now reloads atomically!
                runner.input_batch.req_ids = []
                drained_sched = types.SimpleNamespace(
                    scheduled_new_reqs=[],
                    finished_req_ids=["r0", "r1"],
                    num_scheduled_tokens={},
                    total_num_scheduled_tokens=0,
                )
                runner._prepare_inputs(drained_sched)
                self.assertEqual(sc.table.params4.data_ptr(), p4_ptr_before)
                self.assertAlmostEqual(float(sc.table.params4[0, 0, 0].item()), 1.0, places=5)
                self.assertAlmostEqual(sc.bop.cfg.bias_init, 7.0, places=5)

                # 3) Unmatched model in BERYL_BGA_MAP must NEVER fall back to cached `p_qwen`!
                self.assertIsNone(vplug._active_bga_path(model_name="UnmatchedModel-X", strict_map=True))
                os.environ["BERYL_PER_REQUEST"] = "1"
                with self.assertRaisesRegex(RuntimeError, "did not match"):
                    vplug._active_bga_path(model_name="UnmatchedModel-X", strict_map=True)

                # 4) Encoder-decoder & vision-encoder-only layouts fail closed in discover_decoder_layers.
                class _EncDecVLLM(nn.Module):
                    def __init__(self) -> None:
                        super().__init__()
                        self.config = types.SimpleNamespace(is_encoder_decoder=True)
                        self.encoder = nn.Module()
                        self.decoder = nn.Module()

                class _VisionOnlyVLLM(nn.Module):
                    def __init__(self) -> None:
                        super().__init__()
                        self.vision_tower = nn.Module()
                        self.vision_tower.encoder = nn.Module()
                        self.vision_tower.encoder.layers = nn.ModuleList([_FakeLayer(), _FakeLayer()])

                with self.assertRaisesRegex(ValueError, "Encoder-decoder"):
                    discover_decoder_layers(_EncDecVLLM())
                self.assertEqual(discover_decoder_layers(_VisionOnlyVLLM()), [])
        finally:
            for k, v in saved_mods.items():
                if v is None:
                    sys.modules.pop(k, None)
                else:
                    sys.modules[k] = v
            for k, v in saved_env.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
            vplug._STATE.clear()
            vplug._STATE.update(saved_state)

    def test_gpu_model_runner_v2_compile_hash_and_extra_args_propagation(self) -> None:
        import types

        import numpy as np

        import beryl_vllm.plugin as vplug
        from beryl.bundle import save_bundle
        from beryl.probes import OverthinkConfig, OverthinkProbe, OverthinkProbeSpec

        saved_state = {
            k: (dict(v) if isinstance(v, dict) else list(v) if isinstance(v, list) else v)
            for k, v in vplug._STATE.items()
        }
        saved_env = {
            k: os.environ.get(k)
            for k in (
                "BERYL_BGA_PATH",
                "BERYL_BGA_MAP",
                "BERYL_PER_REQUEST",
                "BERYL_MODE",
                "BERYL_DEFAULT_GATE",
                "BERYL_BGA_HOT_RELOAD",
            )
        }
        mod_names = (
            "vllm",
            "vllm.config",
            "vllm.v1",
            "vllm.v1.engine",
            "vllm.v1.engine.input_processor",
            "vllm.v1.worker",
            "vllm.v1.worker.gpu",
            "vllm.v1.worker.gpu.model_runner",
            "vllm.v1.worker.gpu.sample",
            "vllm.v1.worker.gpu.sample.sampler",
        )
        saved_mods = {m: sys.modules.get(m) for m in mod_names}

        try:
            vplug._STATE["registered"] = False
            vplug._STATE["sidecars"] = {}
            vplug._STATE["model_name"] = None
            vplug._STATE["bound_bga_path"] = None
            vplug._STATE["digest_by_path"] = {}
            vplug._STATE["meta_by_path"] = {}
            vplug._STATE["sites_sig_by_path"] = {}
            vplug._STATE["req_gate_by_id"] = {}
            vplug._STATE["req_tail_k_by_id"] = {}
            vplug._STATE["kmp_matched_by_req"] = {}
            vplug._STATE["v2_req_tokens"] = {}
            vplug._STATE["active_v2_runner"] = None
            vplug._STATE["patched_runner_v2"] = False
            vplug._STATE["patched_compile_hash"] = False
            vplug._STATE["patched_processor"] = False
            vplug._STATE["resolved_think_ids"] = None
            vplug._STATE["resolved_think_close_seq"] = None

            n_embd = 16
            tok_start, tok_end = 10, 11

            class _FakeVllmConfig:
                def __init__(self, model_name: str) -> None:
                    self.model_config = types.SimpleNamespace(model=model_name, served_model_name=model_name)

                def compute_hash(self) -> str:
                    return "abcdef0123"

            class _FakeSamplerV2:
                def __init__(self) -> None:
                    self.seen_logits: list[torch.Tensor] = []

                def __call__(self, logits: torch.Tensor, input_batch: Any) -> Any:
                    self.seen_logits.append(logits.clone())
                    return types.SimpleNamespace(
                        sampled_token_ids=torch.tensor([[12], [13]], dtype=torch.int64)
                    )

            class _FakeSub(nn.Module):
                def forward(self, x: torch.Tensor) -> torch.Tensor:
                    return x.clone()

            class _FakeLayer(nn.Module):
                def __init__(self) -> None:
                    super().__init__()
                    self.self_attn = _FakeSub()
                    self.mlp = _FakeSub()

                def forward(self, x: torch.Tensor) -> torch.Tensor:
                    return self.mlp(self.self_attn(x))

            class _FakeV2Model(nn.Module):
                def __init__(self) -> None:
                    super().__init__()
                    self.model = types.SimpleNamespace(layers=nn.ModuleList([_FakeLayer(), _FakeLayer()]))

                def forward(self, x: torch.Tensor) -> torch.Tensor:
                    for lyr in self.model.layers:
                        x = lyr(x)
                    return x

                def compute_logits(self, h: torch.Tensor) -> torch.Tensor:
                    return torch.zeros((h.shape[0], 16), dtype=torch.float32)

            class _FakeReqStatesV2:
                def __init__(self) -> None:
                    self.req_id_to_index: dict[str, int] = {}
                    self.prompt_len = types.SimpleNamespace(np=np.zeros(8, dtype=np.int32))
                    self.prefill_len = types.SimpleNamespace(np=np.zeros(8, dtype=np.int32))
                    self.num_computed_tokens_np = np.zeros(8, dtype=np.int32)

            class _FakeGPUModelRunnerV2:
                def __init__(self) -> None:
                    self.device = torch.device("cpu")
                    self.model_config = types.SimpleNamespace(model="Qwen3-V2", served_model_name="Qwen3-V2")
                    self.tokenizer = types.SimpleNamespace(
                        convert_tokens_to_ids=lambda s: tok_start if s == "<think>" else (tok_end if s == "</think>" else -1),
                        unk_token_id=-1,
                    )
                    self.req_states = _FakeReqStatesV2()
                    self.sampler = _FakeSamplerV2()
                    self.model: nn.Module | None = None

                def load_model(self) -> None:
                    self.model = _FakeV2Model()

                def add_requests(self, sched_out: Any) -> None:
                    for idx, req in enumerate(sched_out.scheduled_new_reqs):
                        self.req_states.req_id_to_index[req.req_id] = idx
                        self.req_states.prompt_len.np[idx] = len(req.prompt_token_ids)
                        self.req_states.prefill_len.np[idx] = len(req.prefill_token_ids)
                        self.req_states.num_computed_tokens_np[idx] = req.num_computed_tokens

                def finish_requests(self, sched_out: Any) -> None:
                    for rid in getattr(sched_out, "finished_req_ids", []):
                        self.req_states.req_id_to_index.pop(rid, None)

                def prepare_inputs(self, sched_out: Any, batch_desc: Any) -> Any:
                    rids = list(sched_out.num_scheduled_tokens.keys())
                    n_sched = np.array([sched_out.num_scheduled_tokens[r] for r in rids], dtype=np.int32)
                    idx_map = np.array([self.req_states.req_id_to_index[r] for r in rids], dtype=np.int32)
                    q_loc = np.concatenate([[0], np.cumsum(n_sched)])
                    return types.SimpleNamespace(
                        req_ids=rids,
                        idx_mapping_np=idx_map,
                        num_scheduled_tokens=n_sched,
                        query_start_loc_np=q_loc,
                        num_tokens_after_padding=int(q_loc[-1]),
                        logits_indices=torch.tensor([int(q_loc[i + 1]) - 1 for i in range(len(rids))]),
                    )

                def sample(self, hidden_states: torch.Tensor, input_batch: Any, grammar_output: Any):
                    logits = self.model.compute_logits(hidden_states[input_batch.logits_indices])  # type: ignore[union-attr]
                    so = self.sampler(logits, input_batch)
                    return so, torch.ones(len(input_batch.req_ids), dtype=torch.int32), torch.zeros(len(input_batch.req_ids), dtype=torch.int32)

                def sample_tokens(self, grammar_output: Any) -> Any:
                    return types.SimpleNamespace(req_ids=["r0", "r1"], sampled_token_ids=[[tok_end], [13]])

            class _FakeInputProcessor:
                def __init__(self) -> None:
                    self.model_config = types.SimpleNamespace(model="Qwen3-V2", served_model_name="Qwen3-V2")
                    self.tokenizer = None

                def process_inputs(self, request_id, prompt, params, *args, **kwargs):
                    sp = types.SimpleNamespace(extra_args=dict(getattr(params, "extra_args", None) or {}))
                    return types.SimpleNamespace(
                        request_id=request_id,
                        prompt_token_ids=[1, 2, tok_start],
                        cache_salt=None,
                        sampling_params=sp,
                    )

            for name in mod_names:
                sys.modules[name] = types.ModuleType(name)
            sys.modules["vllm.config"].VllmConfig = _FakeVllmConfig  # type: ignore[attr-defined]
            sys.modules["vllm.v1.engine.input_processor"].InputProcessor = _FakeInputProcessor  # type: ignore[attr-defined]
            sys.modules["vllm.v1.worker.gpu.model_runner"].GPUModelRunner = _FakeGPUModelRunnerV2  # type: ignore[attr-defined]
            sys.modules["vllm.v1.worker.gpu.sample.sampler"].Sampler = _FakeSamplerV2  # type: ignore[attr-defined]

            with tempfile.TemporaryDirectory() as td:
                bga_path = Path(td) / "v2_test.bga"
                p4 = np.zeros((4, 1, 4), dtype=np.float32)
                dv = np.zeros((4, 1, n_embd), dtype=np.float32)
                dt = np.zeros((4, 1, n_embd), dtype=np.float32)
                p4[0, 0] = [0.5, 0.0, 0.0, 0.5]
                dv[0, 0, 0] = dt[0, 0, 0] = 1.0
                sc_bga = BGASidecar(
                    version=3,
                    n_layers=2,
                    n_embd=n_embd,
                    params4=p4,
                    dir_v=dv,
                    det_v=dt,
                    axis_modes=[AxisMode.LINEAR_THINK_ONLY],
                    axis_stage_masks=[StageMask.THINK],
                )
                bop = OverthinkProbe(
                    n_layers=2,
                    n_embd=n_embd,
                    specs=[OverthinkProbeSpec(layer=0, half=0, mu=0.0, inv_sd=1.0)],
                    vecs=np.eye(1, n_embd, dtype=np.float32),
                    cfg=OverthinkConfig(
                        ema_alpha=1.0,
                        thresh=1.0,
                        k_consec=1.0,
                        min_think_toks=1.0,
                        bias_init=4.0,
                        bias_step=0.5,
                        max_bias=10.0,
                        decay_rate=1.0,
                    ),
                )
                save_bundle(bga_path, sidecar=sc_bga, bop=bop)

                os.environ["BERYL_BGA_PATH"] = str(bga_path)
                os.environ["BERYL_PER_REQUEST"] = "1"
                os.environ["BERYL_MODE"] = "opt_in"
                os.environ.pop("BERYL_BGA_MAP", None)
                os.environ.pop("BERYL_DEFAULT_GATE", None)

                # 1. VllmConfig.compute_hash must be salted when Beryl is active so compile cache never collides with stock.
                self.assertTrue(vplug._patch_vllm_compile_cache_hash())
                cfg = _FakeVllmConfig("Qwen3-V2")
                salted_hash = cfg.compute_hash()
                self.assertEqual(len(salted_hash), 10)
                self.assertNotEqual(salted_hash, "abcdef0123")

                # 2. InputProcessor propagates gate + tail_k into sampling_params.extra_args for NewRequestData IPC.
                self.assertTrue(vplug._patch_prefix_cache_salt())
                proc = _FakeInputProcessor()
                tok_g1 = vplug._CURRENT_REQ_GATE.set(1)
                try:
                    ec_req_1 = proc.process_inputs("r0", {"prompt_token_ids": [1, 2, tok_start]}, types.SimpleNamespace(extra_args=None))
                finally:
                    vplug._CURRENT_REQ_GATE.reset(tok_g1)
                self.assertEqual(ec_req_1.sampling_params.extra_args["beryl_gate"], 1)
                self.assertIn("__beryl_gate:1:", ec_req_1.cache_salt)

                tok_g0 = vplug._CURRENT_REQ_GATE.set(0)
                try:
                    ec_req_0 = proc.process_inputs("r1", {"prompt_token_ids": [1, 2, tok_start]}, types.SimpleNamespace(extra_args=None))
                finally:
                    vplug._CURRENT_REQ_GATE.reset(tok_g0)
                self.assertEqual(ec_req_0.sampling_params.extra_args["beryl_gate"], 0)

                # 3. GPUModelRunnerV2 attaches hooks, tracks per-request gates from NewRequestData.sampling_params,
                #    and applies BOP1 strictly to gate=1 row r0 (0-ULP on gate=0 row r1).
                self.assertTrue(vplug._patch_gpu_model_runner_v2())
                runner = _FakeGPUModelRunnerV2()
                runner.load_model()

                # NewRequestData intentionally omits `cache_salt` (matching real vLLM v1 >= 0.22)!
                new_r0 = types.SimpleNamespace(
                    req_id="r0",
                    prompt_token_ids=[1, 2, tok_start],
                    prefill_token_ids=[1, 2, tok_start],
                    num_computed_tokens=0,
                    sampling_params=ec_req_1.sampling_params,
                )
                new_r1 = types.SimpleNamespace(
                    req_id="r1",
                    prompt_token_ids=[1, 2, tok_start],
                    prefill_token_ids=[1, 2, tok_start],
                    num_computed_tokens=0,
                    sampling_params=ec_req_0.sampling_params,
                )
                sched_out = types.SimpleNamespace(
                    scheduled_new_reqs=[new_r0, new_r1],
                    finished_req_ids=[],
                    num_scheduled_tokens={"r0": 3, "r1": 3},
                    total_num_scheduled_tokens=6,
                )
                runner.add_requests(sched_out)
                ib = runner.prepare_inputs(sched_out, types.SimpleNamespace(num_tokens=6))
                x = torch.zeros((6, n_embd), dtype=torch.float32)
                x[2, 0] = 3.0  # r0 boundary in <think> (gate=1)
                x[5, 0] = 3.0  # r1 boundary in <think> (gate=0 -> must remain 0-ULP!)
                assert runner.model is not None
                h = runner.model(x)
                runner.sample(h, ib, None)
                seen = runner.sampler.seen_logits[-1]
                self.assertAlmostEqual(float(seen[0, tok_end].item()), 4.0, places=5)
                self.assertEqual(float(seen[1, tok_end].item()), 0.0)

                # sample_tokens updates v2_req_tokens mirror and finish_requests cleans up state.
                runner.sample_tokens(None)
                self.assertEqual(vplug._STATE["v2_req_tokens"]["r0"][-1], tok_end)
                runner.finish_requests(types.SimpleNamespace(finished_req_ids=["r0", "r1"]))
                self.assertNotIn("r0", vplug._STATE["v2_req_tokens"])
                self.assertNotIn("r0", vplug._STATE["req_gate_by_id"])
        finally:
            for k, v in saved_mods.items():
                if v is None:
                    sys.modules.pop(k, None)
                else:
                    sys.modules[k] = v
            for k, v in saved_env.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
            vplug._STATE.clear()
            vplug._STATE.update(saved_state)


if __name__ == "__main__":
    unittest.main()
