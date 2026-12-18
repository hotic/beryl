"""Unit tests for the zero-fork TensorRT-LLM (PyTorch backend) Beryl integration."""

from __future__ import annotations

import asyncio
import importlib
import json
import os
from pathlib import Path
import sys
import tempfile
import time
import types
from typing import Any
import unittest

import numpy as np

_TRTLLM_DIR = Path(__file__).resolve().parents[1]
_REPO_ROOT = _TRTLLM_DIR.parents[1]
for _p in (str(_TRTLLM_DIR), str(_REPO_ROOT / "python"), str(_REPO_ROOT / "backends/triton")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

try:
    import torch
    import torch.nn as nn
except ImportError:
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]

from beryl.bundle import save_bundle  # noqa: E402
from beryl.format import AggGateSpec, AxisMode, BGASidecar, StageMask, TokenGate, save_bga  # noqa: E402
from beryl.lowrank import (  # noqa: E402
    BRL_DTYPE_FP16,
    BRL_OP_LOWRANK_SILU,
    LowRankAdapter,
    LowRankRouteProbe,
    LowRankWriteBlock,
    make_model_fingerprint,
)
from beryl.probes import OverthinkConfig, OverthinkProbe, OverthinkProbeSpec  # noqa: E402
import beryl_trtllm.plugin as trt_plugin  # noqa: E402
from beryl_trtllm.plugin import (  # noqa: E402
    PROVENANCE_CHAT_TEMPLATE,
    BerylTRTLLMAsgiMiddleware,
    _CURRENT_REQ_GATE,
    _STATE,
    _assert_trtllm_supported_parallelism,
    _patch_model_engine,
    _patch_openai_server,
    _patch_py_executor,
    build_trtllm_lowrank_rows,
    build_trtllm_token_gates,
    cache_salt_to_int,
    current_residual_digest,
    finish_trtllm_request,
    get_trtllm_hook_diagnostics,
    install_trtllm_hooks,
    install_trtllm_hooks_from_pth,
    parse_bga_map,
    resolve_bga_path_for_model,
    stamp_trtllm_cache_salt,
    sync_trtllm_request_lifecycle,
)


def _reset_plugin_state() -> None:
    _STATE["installed"] = False
    _STATE["startup_error"] = None
    _STATE["active_bga_path"] = None
    _STATE["sidecars"].clear()
    _STATE["file_sig_by_sidecar"].clear()
    _STATE["digest_by_path"].clear()
    _STATE["meta_by_path"].clear()
    _STATE["req_gate_by_id"].clear()
    _STATE["req_tail_k_by_id"].clear()
    _STATE["engine_tokenizer"] = None
    _STATE["resolved_think_ids"] = None
    _STATE["patched_mods"].clear()
    _STATE["hooked_targets"].clear()
    _STATE["drift_warnings"].clear()
    sys.meta_path[:] = [
        f
        for f in sys.meta_path
        if not isinstance(
            f, (trt_plugin._BerylTRTLLMFinder, trt_plugin._BerylTRTLLMFailClosedFinder)
        )
    ]


def _make_bga_sidecar(n_layers: int = 2, n_embd: int = 16, weight: float = 1.0) -> BGASidecar:
    p4 = np.zeros((2 * n_layers, 1, 4), dtype=np.float32)
    dv = np.zeros((2 * n_layers, 1, n_embd), dtype=np.float32)
    dt = np.zeros((2 * n_layers, 1, n_embd), dtype=np.float32)
    for s in (0, 1, 2):
        p4[s, 0] = [weight, 0.0, 0.0, 0.5]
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
    return BGASidecar(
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


def _make_bop_probe(n_layers: int = 2, n_embd: int = 16) -> OverthinkProbe:
    return OverthinkProbe(
        n_layers=n_layers,
        n_embd=n_embd,
        specs=[OverthinkProbeSpec(layer=0, half=0, mu=0.0, inv_sd=1.0)],
        vecs=np.eye(1, n_embd, dtype=np.float32),
        cfg=OverthinkConfig(
            ema_alpha=1.0,
            thresh=1.0,
            k_consec=1.0,
            min_think_toks=1.0,
            bias_init=3.0,
            bias_step=0.5,
            max_bias=6.0,
            decay_rate=1.0,
        ),
    )


def _make_lowrank_adapter(n_layers: int = 2, n_embd: int = 16) -> LowRankAdapter:
    rank = 2
    b_mat = np.zeros((rank, n_embd), dtype=np.float32)
    b_mat[0, 1] = 1.0
    u_t = np.zeros((rank, n_embd), dtype=np.float32)
    u_t[0, 2] = 1.0
    blk = LowRankWriteBlock(
        site=3,
        rank=rank,
        op_kind=BRL_OP_LOWRANK_SILU,
        B=b_mat,
        b=np.zeros((rank,), dtype=np.float32),
        U_T=u_t,
    )
    rp_vec = np.zeros((1, n_embd), dtype=np.float32)
    rp_vec[0, 0] = 1.0
    rp = LowRankRouteProbe(
        sites=(0,),
        boundary_k=1,
        thresh=1.0,
        vecs=rp_vec,
        mus=np.array([0.0], dtype=np.float32),
        inv_sds=np.array([1.0], dtype=np.float32),
    )
    return LowRankAdapter(
        n_layers=n_layers,
        n_embd=n_embd,
        blocks=(blk,),
        route_probe=rp,
        dtype_code=BRL_DTYPE_FP16,
        model_fingerprint=make_model_fingerprint("trtllm-test", n_layers, n_embd),
    )


class TestTRTLLMPluginPurePython(unittest.TestCase):
    """Pure-Python tests covering HTTP middleware, gating, BRL1 rows, BGA_MAP, and PatchContract."""

    def setUp(self) -> None:
        self._saved_env = {
            k: os.environ.get(k)
            for k in (
                "BERYL_BGA_PATH",
                "BERYL_BGA_MAP",
                "BERYL_PER_REQUEST",
                "BERYL_MODE",
                "BERYL_DEFAULT_GATE",
                "BERYL_PREFILL_TAIL_TOKENS",
                "BERYL_THINK_START_ID",
                "BERYL_THINK_END_ID",
            )
        }
        for k in self._saved_env:
            os.environ.pop(k, None)
        _reset_plugin_state()

    def tearDown(self) -> None:
        _reset_plugin_state()
        for k, v in self._saved_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    def test_pth_autoload_zero_overhead_and_fail_closed_blocker(self) -> None:
        pth_path = _TRTLLM_DIR / "beryl_trtllm_autoload.pth"
        self.assertTrue(pth_path.is_file())
        lines = [ln.strip() for ln in pth_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        self.assertEqual(len(lines), 1)
        self.assertTrue(lines[0].startswith("import "))
        compile(lines[0], str(pth_path), "exec")

        # Unconfigured: zero overhead, no finder registered.
        self.assertFalse(install_trtllm_hooks())
        self.assertFalse(any(isinstance(f, trt_plugin._BerylTRTLLMFinder) for f in sys.meta_path))

        # BERYL_PER_REQUEST=1 with missing BGA path/map: .pth arms fail-closed blocker on tensorrt_llm.*
        os.environ["BERYL_PER_REQUEST"] = "1"
        self.assertFalse(install_trtllm_hooks_from_pth())
        diag = get_trtllm_hook_diagnostics()
        self.assertIsNotNone(diag["startup_error"])
        self.assertTrue(any(isinstance(f, trt_plugin._BerylTRTLLMFailClosedFinder) for f in sys.meta_path))

        saved_mod = sys.modules.pop("tensorrt_llm", None)
        try:
            with self.assertRaisesRegex(RuntimeError, "Fail-closed startup block"):
                importlib.import_module("tensorrt_llm")
        finally:
            if saved_mod is not None:
                sys.modules["tensorrt_llm"] = saved_mod

        # Corrupt .bga file under .pth also arms fail-closed blocker.
        _reset_plugin_state()
        os.environ.pop("BERYL_PER_REQUEST", None)
        with tempfile.TemporaryDirectory() as td:
            bad = Path(td) / "corrupt.bga"
            bad.write_bytes(b"NOT_A_BGA")
            os.environ["BERYL_BGA_PATH"] = str(bad)
            self.assertFalse(install_trtllm_hooks_from_pth())
            with self.assertRaisesRegex(RuntimeError, "Fail-closed startup block"):
                importlib.import_module("tensorrt_llm.serve.openai_server")

    def test_build_trtllm_token_gates_and_lowrank_rows(self) -> None:
        pre = int(TokenGate.ENABLE | TokenGate.IN_PREFILL)
        ans = int(TokenGate.ENABLE | TokenGate.IN_ANSWER)
        think = int(TokenGate.ENABLE | TokenGate.IN_THINK)

        gates_k0 = build_trtllm_token_gates(
            req_ids=["rA", "rB", "rC", "rD"],
            num_scheduled_tokens={"rA": 3, "rB": 2, "rC": 1, "rD": 2},
            num_prompt_tokens=[5, 4, 10, 4],
            num_computed_tokens=[0, 2, 10, 0],
            req_gates={"rA": 1, "rB": 1, "rC": 1, "rD": 0},
        )
        self.assertEqual(gates_k0, [pre, pre, pre, pre, pre, ans, 0, 0])

        gates_k1 = build_trtllm_token_gates(
            req_ids=["rA", "rB", "rC", "rD"],
            num_scheduled_tokens={"rA": 3, "rB": 2, "rC": 1, "rD": 2},
            num_prompt_tokens=[5, 4, 10, 4],
            num_computed_tokens=[0, 2, 10, 0],
            req_gates={"rA": 1, "rB": 1, "rC": 1, "rD": 0},
            prefill_tail_tokens=1,
        )
        self.assertEqual(gates_k1, [pre, pre, pre, pre, ans, ans, 0, 0])

        verify_gates = build_trtllm_token_gates(
            req_ids=["r_spec"],
            num_scheduled_tokens=[3],
            num_prompt_tokens=[2],
            num_computed_tokens=[2],
            in_think_flags=[True],
            req_token_ids=[[10, 90, 5, 91, 6]],
            think_start_id=90,
            think_end_id=91,
        )
        self.assertEqual(verify_gates, [think, ans, ans])

        rids_lr, bnds_lr = build_trtllm_lowrank_rows(
            req_ids=["r_pre", "r_dec", "r_off"],
            num_scheduled_tokens={"r_pre": 3, "r_dec": 1, "r_off": 2},
            num_prompt_tokens=[3, 5, 2],
            num_computed_tokens=[0, 5, 0],
            req_gates={"r_pre": 1, "r_dec": 1, "r_off": 0},
        )
        self.assertEqual(rids_lr, [None, None, "r_pre", "r_dec", None, None])
        self.assertEqual(bnds_lr, [False, False, True, False, False, False])

    def test_stamp_trtllm_cache_salt_parity(self) -> None:
        params = types.SimpleNamespace(cache_salt=None, cache_salt_id=None)
        salt0, k0, sid0 = stamp_trtllm_cache_salt(
            params, gate=0, digest="aabbccddeeff", stage_sensitive=True, has_lowrank=False
        )
        self.assertEqual((salt0, k0), ("__beryl_gate:0__", 0))
        self.assertEqual(params.cache_salt, salt0)
        self.assertEqual(params.cache_salt_id, sid0)
        self.assertEqual(sid0, cache_salt_to_int(salt0))
        self.assertGreater(sid0, 0)

        salt_all, k_all, sid_all = stamp_trtllm_cache_salt(
            gate=1, digest="aabbccddeeff", stage_sensitive=False, has_lowrank=False
        )
        self.assertEqual(salt_all, "__beryl_gate:1:aabbccddeeff:tk0__")
        self.assertEqual(k_all, 0)
        self.assertNotEqual(sid_all, sid0)

        salt_lr, k_lr, sid_lr = stamp_trtllm_cache_salt(
            gate=1,
            digest="aabbccddeeff",
            stage_sensitive=True,
            has_lowrank=True,
            prompt_token_ids=[1, 2, 3, 4],
            provenance=PROVENANCE_CHAT_TEMPLATE,
        )
        self.assertEqual(k_lr, 1)
        self.assertIn(":tk1:ph", salt_lr)
        self.assertNotEqual(sid_lr, sid_all)

        salt_probe, k_probe, _ = stamp_trtllm_cache_salt(
            gate=1, digest=None, stage_sensitive=False, has_lowrank=False
        )
        self.assertEqual((salt_probe, k_probe), ("__beryl_gate:1__", 0))

    def test_asgi_middleware_200_400_stripping_and_streaming_receive_delegation(self) -> None:
        observed: dict[str, object] = {}

        async def downstream(scope, receive, send):
            msg = await receive()
            observed["gate"] = _CURRENT_REQ_GATE.get()
            observed["state_gate"] = scope.get("state", {}).get("beryl_gate")
            observed["body"] = json.loads(msg["body"].decode("utf-8")) if msg.get("body") else None
            # Second receive() simulates SSE disconnect listener; MUST delegate to original receive().
            if scope.get("check_stream_receive"):
                observed["second_msg"] = await receive()
            await send({"type": "http.response.start", "status": 200, "headers": []})
            await send({"type": "http.response.body", "body": b"{}"})

        mw = BerylTRTLLMAsgiMiddleware(downstream)

        async def call(
            hdrs,
            body,
            *,
            method="POST",
            path="/v1/chat/completions",
            check_stream_receive=False,
        ):
            sent = []
            raw = json.dumps(body).encode("utf-8") if body is not None else b""
            calls = 0

            async def recv():
                nonlocal calls
                calls += 1
                if calls == 1:
                    return {"type": "http.request", "body": raw, "more_body": False}
                return {"type": "http.keepalive_probe", "seq": calls}

            async def send(m):
                sent.append(m)

            await mw(
                {
                    "type": "http",
                    "method": method,
                    "path": path,
                    "headers": hdrs,
                    "check_stream_receive": check_stream_receive,
                },
                recv,
                send,
            )
            return sent[0]["status"]

        self.assertEqual(
            asyncio.run(call([(b"x-beryl-gate", b"1")], {"model": "m"}, check_stream_receive=True)),
            200,
        )
        self.assertEqual(observed["gate"], 1)
        self.assertEqual(observed["state_gate"], 1)
        # Must NOT receive a synthetic http.disconnect on the second receive() call.
        self.assertEqual(observed["second_msg"], {"type": "http.keepalive_probe", "seq": 2})

        self.assertEqual(asyncio.run(call([], {"model": "m", "beryl_gate": 1})), 200)
        self.assertEqual(observed["gate"], 1)
        self.assertNotIn("beryl_gate", observed["body"])  # type: ignore[operator]

        self.assertEqual(asyncio.run(call([(b"x-beryl-gate", b"0")], {"model": "m", "beryl_gate": 1})), 400)
        self.assertEqual(asyncio.run(call([], {"model": "m", "beryl_gate": True})), 400)
        self.assertEqual(asyncio.run(call([(b"x-beryl-gate", b"2")], {"model": "m"})), 400)
        self.assertEqual(asyncio.run(call([], {"model": "m", "cache_salt": "spoof"})), 400)
        self.assertEqual(asyncio.run(call([], {"model": "m", "extra_body": {"beryl_gate": 1}})), 400)
        self.assertEqual(asyncio.run(call([], None, method="GET", path="/health")), 200)

    def test_bga_map_parsing_resolution_salt_digest_and_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            sc_small = _make_bga_sidecar(n_layers=2, n_embd=16)
            p_small = save_bga(root / "qwen_2l.bga", sc_small)
            p_large = save_bga(root / "llama_4l.bga", _make_bga_sidecar(n_layers=4, n_embd=32))

            m_kv = parse_bga_map(f"Qwen3={p_small},Llama={p_large}")
            self.assertEqual(m_kv, {"Qwen3": str(p_small), "Llama": str(p_large)})

            m_js = parse_bga_map(json.dumps({"Qwen3": str(p_small)}))
            self.assertEqual(m_js["Qwen3"], str(p_small))
            map_file = root / "map.json"
            map_file.write_text(json.dumps({"Llama": str(p_large)}), encoding="utf-8")
            self.assertEqual(parse_bga_map(str(map_file))["Llama"], str(p_large))

            fake_4l = types.SimpleNamespace(
                config=types.SimpleNamespace(num_hidden_layers=4, hidden_size=32)
            )
            m_bare = parse_bga_map(f"{p_small},{p_large}")
            self.assertEqual(resolve_bga_path_for_model(fake_4l, bga_map=m_bare), str(p_large))
            self.assertEqual(
                resolve_bga_path_for_model(None, model_name="meta-llama/Llama-3", bga_map=m_kv),
                str(p_large),
            )
            with self.assertRaises(FileNotFoundError):
                resolve_bga_path_for_model(
                    None, model_name="Qwen3-8B", bga_map={"Qwen3": str(root / "missing.bga")}
                )

            # Unmatched BERYL_BGA_MAP with BERYL_PER_REQUEST=1 and no BERYL_BGA_PATH MUST fail closed.
            os.environ["BERYL_PER_REQUEST"] = "1"
            os.environ["BERYL_BGA_MAP"] = f"Qwen3={p_small}"
            with self.assertRaisesRegex(RuntimeError, "BERYL_BGA_MAP matched no artifact"):
                resolve_bga_path_for_model(None, model_name="UnrelatedModel-7B")

            # BERYL_BGA_MAP-only deployment preserves residual_digest and tail_k for cache_salt.
            expected_digest = sc_small.residual_digest()
            self.assertEqual(current_residual_digest(), expected_digest)
            salt_map, tk_map, _ = stamp_trtllm_cache_salt(
                gate=1, prompt_token_ids=[1, 2, 3], spec=1
            )
            self.assertIn(f"__beryl_gate:1:{expected_digest}:tk1:ph", salt_map)
            self.assertEqual(tk_map, 1)

            # Active bound path takes precedence when multiple entries exist in BERYL_BGA_MAP.
            os.environ["BERYL_BGA_MAP"] = f"Qwen3={p_small},Llama={p_large}"
            _STATE["active_bga_path"] = str(p_small)
            self.assertEqual(current_residual_digest(), expected_digest)

            self.assertTrue(install_trtllm_hooks())
            self.assertTrue(any(isinstance(f, trt_plugin._BerylTRTLLMFinder) for f in sys.meta_path))

    def test_patch_contract_drift_diagnostics_and_fail_closed(self) -> None:
        drifted_engine_mod = types.SimpleNamespace(PyTorchModelEngine=type("PyTorchModelEngine", (), {}))
        _patch_model_engine(drifted_engine_mod)
        diag = get_trtllm_hook_diagnostics()
        self.assertEqual(len(diag["drift_warnings"]), 1)
        self.assertEqual(diag["drift_warnings"][0]["key"], "model_engine")
        self.assertIn("PyTorchModelEngine.forward", diag["drift_warnings"][0]["missing_required"])
        self.assertNotIn("model_engine", diag["patched_modules"])

        os.environ["BERYL_PER_REQUEST"] = "1"
        drifted_srv_mod = types.SimpleNamespace()
        with self.assertRaisesRegex(RuntimeError, "fail-closed core contract drift"):
            _patch_openai_server(drifted_srv_mod)

    def test_parallelism_fail_closed_checks(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "Pipeline Parallelism"):
            _assert_trtllm_supported_parallelism(
                types.SimpleNamespace(mapping=types.SimpleNamespace(pp_size=2, tp_size=1))
            )
        with self.assertRaisesRegex(RuntimeError, "Sequence Parallelism"):
            _assert_trtllm_supported_parallelism(
                types.SimpleNamespace(mapping=types.SimpleNamespace(enable_sequence_parallelism=True))
            )
        with self.assertRaisesRegex(RuntimeError, "Context / Sequence Parallelism"):
            _assert_trtllm_supported_parallelism(
                types.SimpleNamespace(mapping=types.SimpleNamespace(cp_size=2))
            )
        with self.assertRaisesRegex(RuntimeError, "Attention Data Parallelism"):
            _assert_trtllm_supported_parallelism(
                types.SimpleNamespace(mapping=types.SimpleNamespace(enable_attention_dp=True))
            )

    def test_openai_server_generator_llm_top_level_cache_salt_and_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            sc_spec = _make_bga_sidecar()
            p = save_bga(Path(td) / "srv.bga", sc_spec)
            os.environ["BERYL_BGA_PATH"] = str(p)
            os.environ["BERYL_PER_REQUEST"] = "1"

            # 1. Modern TRT-LLM (`self.generator`) passes top-level cache_salt and reports patched.
            middlewares: list[Any] = []
            received_salts: list[Any] = []

            class _FakeApp:
                def add_middleware(self, mw_cls: Any) -> None:
                    middlewares.append(mw_cls)

            class _FakeGenerator:
                tokenizer = None

                def generate_async(self, inputs, sampling_params=None, cache_salt=None):
                    received_salts.append(cache_salt)
                    return types.SimpleNamespace(request_id="req_gen_1")

            class _ModernOpenAIServer:
                def __init__(self) -> None:
                    self.app = _FakeApp()
                    self.generator = _FakeGenerator()

            mod_modern = types.SimpleNamespace(OpenAIServer=_ModernOpenAIServer)
            _patch_openai_server(mod_modern)
            # Not reported as patched until an instance actually hooks app + generator/llm.
            self.assertNotIn("openai_server", get_trtllm_hook_diagnostics()["patched_modules"])
            srv = mod_modern.OpenAIServer()
            self.assertEqual(middlewares, [BerylTRTLLMAsgiMiddleware])
            self.assertIn("openai_server", get_trtllm_hook_diagnostics()["patched_modules"])

            sp = types.SimpleNamespace(cache_salt=None, cache_salt_id=None)
            tok = _CURRENT_REQ_GATE.set(1)
            try:
                srv.generator.generate_async([10, 20, 30], sampling_params=sp, cache_salt="tenant_a")
            finally:
                _CURRENT_REQ_GATE.reset(tok)
            self.assertEqual(len(received_salts), 1)
            self.assertTrue(str(received_salts[0]).startswith("tenant_a|__beryl_gate:1:"))
            self.assertIn(sc_spec.residual_digest(), str(received_salts[0]))

            # 2. Legacy v0.21 (`self.llm`) lacking top-level cache_salt fails closed under KV isolation!
            _reset_plugin_state()

            class _NoSaltLLM:
                tokenizer = None

                def generate_async(self, inputs, sampling_params=None):
                    return {"ok": True}

            class _LegacyOpenAIServer:
                def __init__(self) -> None:
                    self.app = _FakeApp()
                    self.llm = _NoSaltLLM()

            mod_legacy = types.SimpleNamespace(OpenAIServer=_LegacyOpenAIServer)
            _patch_openai_server(mod_legacy)
            srv_legacy = mod_legacy.OpenAIServer()
            self.assertIn("openai_server", get_trtllm_hook_diagnostics()["patched_modules"])
            with self.assertRaisesRegex(RuntimeError, "does not accept a top-level 'cache_salt'"):
                srv_legacy.llm.generate_async([1, 2], sampling_params=types.SimpleNamespace())

            # 3. OpenAIServer with neither generator nor llm does NOT report patched and fails closed.
            _reset_plugin_state()

            class _BrokenOpenAIServer:
                def __init__(self) -> None:
                    self.app = _FakeApp()

            mod_broken = types.SimpleNamespace(OpenAIServer=_BrokenOpenAIServer)
            os.environ["BERYL_PER_REQUEST"] = "0"
            _patch_openai_server(mod_broken)
            _ = mod_broken.OpenAIServer()
            diag = get_trtllm_hook_diagnostics()
            self.assertNotIn("openai_server", diag["patched_modules"])
            self.assertEqual(len(diag["drift_warnings"]), 1)

            os.environ["BERYL_PER_REQUEST"] = "1"
            with self.assertRaisesRegex(RuntimeError, "fail-closed core contract drift"):
                mod_broken.OpenAIServer()

    def test_generate_async_lifecycle_cleanup_on_complete_cancel_and_py_executor(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = save_bga(Path(td) / "life.bga", _make_bga_sidecar())
            os.environ["BERYL_BGA_PATH"] = str(p)
            os.environ["BERYL_PER_REQUEST"] = "1"

            class _FakeStreamOutput:
                def __init__(self, req_id: str) -> None:
                    self.request_id = req_id
                    self.aborted = False

                def abort(self) -> None:
                    self.aborted = True

                def __aiter__(self):
                    async def _chunks():
                        yield types.SimpleNamespace(request_id=self.request_id, text="a")
                        yield types.SimpleNamespace(request_id=self.request_id, text="b")

                    return _chunks()

            class _FakeAwaitableOutput:
                def __init__(self, req_id: str, fail: bool = False) -> None:
                    self.request_id = req_id
                    self._fail = fail

                def __await__(self):
                    async def _done():
                        if self._fail:
                            raise ValueError("boom")
                        return types.SimpleNamespace(request_id=self.request_id, text="done")

                    return _done().__await__()

            class _FakeGen:
                tokenizer = None

                def generate_async(self, inputs, sampling_params=None, cache_salt=None):
                    mode = inputs["mode"]
                    rid = inputs["rid"]
                    if mode == "stream":
                        return _FakeStreamOutput(rid)
                    return _FakeAwaitableOutput(rid, fail=(mode == "fail"))

            class _Srv:
                def __init__(self) -> None:
                    self.app = types.SimpleNamespace(add_middleware=lambda _mw: None)
                    self.generator = _FakeGen()

            mod = types.SimpleNamespace(OpenAIServer=_Srv)
            _patch_openai_server(mod)
            srv = mod.OpenAIServer()

            async def _exercise() -> None:
                # Stream normal completion cleans up in finally.
                tok = _CURRENT_REQ_GATE.set(1)
                try:
                    stream = srv.generator.generate_async({"mode": "stream", "rid": "r_stream"})
                finally:
                    _CURRENT_REQ_GATE.reset(tok)
                self.assertEqual(_STATE["req_gate_by_id"].get("r_stream"), 1)
                chunks = []
                async for c in stream:
                    chunks.append(c.text)
                    self.assertIn("r_stream", _STATE["req_gate_by_id"])
                self.assertEqual(chunks, ["a", "b"])
                self.assertNotIn("r_stream", _STATE["req_gate_by_id"])

                # Stream aborted / cancelled early cleans up in finally.
                tok2 = _CURRENT_REQ_GATE.set(1)
                try:
                    stream2 = srv.generator.generate_async({"mode": "stream", "rid": "r_cancel"})
                finally:
                    _CURRENT_REQ_GATE.reset(tok2)
                self.assertIn("r_cancel", _STATE["req_gate_by_id"])
                ait = aiter(stream2)
                first = await anext(ait)
                self.assertEqual(first.text, "a")
                self.assertIn("r_cancel", _STATE["req_gate_by_id"])
                await ait.aclose()
                self.assertNotIn("r_cancel", _STATE["req_gate_by_id"])

                # Awaitable completion and exception both clean up in finally.
                tok3 = _CURRENT_REQ_GATE.set(1)
                try:
                    fut_ok = srv.generator.generate_async({"mode": "ok", "rid": "r_ok"})
                    fut_fail = srv.generator.generate_async({"mode": "fail", "rid": "r_fail"})
                finally:
                    _CURRENT_REQ_GATE.reset(tok3)
                self.assertIn("r_ok", _STATE["req_gate_by_id"])
                res_ok = await fut_ok
                self.assertEqual(res_ok.text, "done")
                self.assertNotIn("r_ok", _STATE["req_gate_by_id"])

                self.assertIn("r_fail", _STATE["req_gate_by_id"])
                with self.assertRaises(ValueError):
                    await fut_fail
                self.assertNotIn("r_fail", _STATE["req_gate_by_id"])

            asyncio.run(_exercise())

            # Optional PyExecutor patch cleans confirmed finished requests without evicting active ones.
            class _FakePyExecutor:
                def _handle_responses(self, responses):
                    return responses

            py_exec_mod = types.SimpleNamespace(PyExecutor=_FakePyExecutor)
            _patch_py_executor(py_exec_mod)
            self.assertIn("py_executor", get_trtllm_hook_diagnostics()["patched_modules"])
            _STATE["req_gate_by_id"]["r_done"] = 1
            _STATE["req_gate_by_id"]["r_suspended"] = 1
            ex = py_exec_mod.PyExecutor()
            ex._handle_responses([
                types.SimpleNamespace(request_id="r_done", is_finished=True),
                types.SimpleNamespace(request_id="r_suspended", is_finished=False),
            ])
            self.assertNotIn("r_done", _STATE["req_gate_by_id"])
            self.assertIn("r_suspended", _STATE["req_gate_by_id"])


if torch is not None:
    from beryl_triton.sidecar import BGARuntimeSidecar  # noqa: E402
    from beryl_trtllm.plugin import (  # noqa: E402
        apply_bop_to_trtllm_logits,
        attach_beryl_to_trtllm_model,
        discover_trtllm_decoder_layers,
        maybe_reload_sidecar,
    )

    class _FakeSublayer(nn.Module):
        def __init__(self, *, reduce_results: bool = True) -> None:
            super().__init__()
            self.reduce_results = reduce_results

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x.clone()

    class _FakeStandardLayer(nn.Module):
        def __init__(self, *, reduce_results: bool = True, moe: bool = False) -> None:
            super().__init__()
            self.self_attn = _FakeSublayer(reduce_results=reduce_results)
            if moe:
                self.block_sparse_moe = _FakeSublayer(reduce_results=reduce_results)
            else:
                self.mlp = _FakeSublayer(reduce_results=reduce_results)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.self_attn(x)
            ffn = self.block_sparse_moe if hasattr(self, "block_sparse_moe") else self.mlp
            return ffn(h)

    class _FakeGemmaSandwichLayer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.self_attn = _FakeSublayer()
            self.post_attention_layernorm = _FakeSublayer()
            self.pre_feedforward_layernorm = _FakeSublayer()
            self.mlp = _FakeSublayer()
            self.post_feedforward_layernorm = _FakeSublayer()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.post_attention_layernorm(self.self_attn(x))
            h = self.pre_feedforward_layernorm(h)
            return self.post_feedforward_layernorm(self.mlp(h))

    class _FakeTRTLLMModel(nn.Module):
        def __init__(
            self,
            n_layers: int,
            *,
            sandwich: bool = False,
            moe: bool = False,
            reduce_results: bool = True,
        ) -> None:
            super().__init__()
            layer_list = []
            for _ in range(n_layers):
                if sandwich:
                    layer_list.append(_FakeGemmaSandwichLayer())
                else:
                    layer_list.append(_FakeStandardLayer(reduce_results=reduce_results, moe=moe))
            inner = nn.Module()
            inner.layers = nn.ModuleList(layer_list)
            self.model = inner

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            for layer in self.model.layers:
                x = layer(x)
            return x


@unittest.skipIf(torch is None, "PyTorch not installed")
class TestTRTLLMPluginTorch(unittest.TestCase):
    """PyTorch tests for layer discovery, BGX3, BOP1, BRL1, TP checks, hot-reload, and isolation."""

    def setUp(self) -> None:
        self._saved_env = {
            k: os.environ.get(k)
            for k in (
                "BERYL_BGA_PATH",
                "BERYL_BGA_MAP",
                "BERYL_BGA_HOT_RELOAD",
                "BERYL_PER_REQUEST",
                "BERYL_DEFAULT_GATE",
                "BERYL_THINK_START_ID",
                "BERYL_THINK_END_ID",
            )
        }
        for k in self._saved_env:
            os.environ.pop(k, None)
        _reset_plugin_state()

    def tearDown(self) -> None:
        _reset_plugin_state()
        for k, v in self._saved_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    def test_layer_discovery_gemma_sandwich_moe_and_tp_fail_closed(self) -> None:
        n_layers, n_embd = 2, 16
        sc_spec = _make_bga_sidecar(n_layers=n_layers, n_embd=n_embd)
        with tempfile.TemporaryDirectory() as td:
            p = save_bga(Path(td) / "gemma.bga", sc_spec)
            sidecar = BGARuntimeSidecar(p, device="cpu", per_request_gate=True)

            gemma = _FakeTRTLLMModel(n_layers, sandwich=True)
            layers = discover_trtllm_decoder_layers(gemma)
            self.assertEqual(len(layers), n_layers)
            handles = attach_beryl_to_trtllm_model(gemma, sidecar, use_custom_op=False)
            self.assertEqual(len(handles), 3)
            self.assertGreater(len(layers[0].post_attention_layernorm._forward_hooks), 0)
            self.assertGreater(len(layers[0].post_feedforward_layernorm._forward_hooks), 0)
            self.assertEqual(len(layers[0].self_attn._forward_hooks), 0)
            self.assertEqual(len(layers[0].mlp._forward_hooks), 0)

            moe_model = _FakeTRTLLMModel(n_layers, moe=True)
            moe_handles = attach_beryl_to_trtllm_model(moe_model, sidecar, use_custom_op=False)
            self.assertEqual(len(moe_handles), 3)

            wrong_model = _FakeTRTLLMModel(n_layers + 1)
            with self.assertRaisesRegex(RuntimeError, "Layer count mismatch"):
                attach_beryl_to_trtllm_model(wrong_model, sidecar, use_custom_op=False)

            unreduced = _FakeTRTLLMModel(n_layers, reduce_results=False)
            tp_map = types.SimpleNamespace(tp_size=2, tp_rank=0, pp_size=1)
            with self.assertRaisesRegex(RuntimeError, "reduce_results=False"):
                attach_beryl_to_trtllm_model(unreduced, sidecar, use_custom_op=False, mapping=tp_map)

    def test_bgx3_consensus_stage_mask_custom_op_and_vllm_namespace_isolation(self) -> None:
        n_layers, n_embd = 2, 16
        with tempfile.TemporaryDirectory() as td:
            p_trt = save_bga(Path(td) / "trt_half.bga", _make_bga_sidecar(n_layers=n_layers, n_embd=n_embd, weight=0.5))
            p_vllm = save_bga(Path(td) / "vllm_full.bga", _make_bga_sidecar(n_layers=n_layers, n_embd=n_embd, weight=1.0))

            vllm_dir = str(_REPO_ROOT / "backends" / "vllm")
            if vllm_dir not in sys.path:
                sys.path.insert(0, vllm_dir)
            import beryl_vllm.plugin as vllm_plugin

            # Attach vLLM model (weight=1.0 via beryl::apply_site) and TRT-LLM model
            # (weight=0.5 via beryl_trtllm::apply_site) on the SAME device ("cpu") in one process!
            vllm_model = _FakeTRTLLMModel(n_layers)
            vllm_sc = BGARuntimeSidecar(p_vllm, device="cpu", per_request_gate=True)
            vllm_plugin.attach_beryl_to_model(vllm_model, vllm_sc, use_custom_op=True)

            trt_model = _FakeTRTLLMModel(n_layers)
            trt_sc = BGARuntimeSidecar(p_trt, device="cpu", per_request_gate=True)
            handles = attach_beryl_to_trtllm_model(trt_model, trt_sc, use_custom_op=True)
            self.assertEqual(len(handles), 3)
            self.assertTrue(hasattr(torch.ops.beryl_trtllm, "apply_site"))
            # Idempotent re-attach returns existing handles.
            self.assertEqual(len(attach_beryl_to_trtllm_model(trt_model, trt_sc, use_custom_op=True)), 3)
            # vLLM's registry MUST NOT be overwritten by beryl_trtllm!
            self.assertIs(vllm_plugin._STATE["sidecars"]["cpu"], vllm_sc)
            self.assertIs(_STATE["sidecars"]["cpu"], trt_sc)

            x = torch.zeros((4, n_embd), dtype=torch.float32)
            x[0, 0] = 3.0  # gate=0 -> 0-ULP unchanged
            x[1, 0] = 3.0  # IN_PREFILL -> blocked by StageMask.DECODE -> 0-ULP unchanged
            x[2, 0] = 0.2  # IN_ANSWER below threshold -> 0-ULP unchanged
            x[3, 0] = 3.0  # IN_ANSWER above threshold -> 2-of-3 consensus triggers
            x_ref = x.clone()

            gates = [
                0,
                int(TokenGate.ENABLE | TokenGate.IN_PREFILL),
                int(TokenGate.ENABLE | TokenGate.IN_ANSWER),
                int(TokenGate.ENABLE | TokenGate.IN_ANSWER),
            ]
            vllm_sc.update_token_gate(gates, total_rows=4)
            trt_sc.update_token_gate(gates, total_rows=4)

            out_vllm = vllm_model(x.clone())
            out_trt = trt_model(x.clone())

            for out in (out_vllm, out_trt):
                self.assertTrue(torch.equal(out[0], x_ref[0]))
                self.assertTrue(torch.equal(out[1], x_ref[1]))
                self.assertTrue(torch.equal(out[2], x_ref[2]))

            # vLLM erases 3.0 -> 0.0 (weight=1.0), while TRT-LLM independently steers 3.0 -> 1.5 -> 0.75 (weight=0.5).
            self.assertAlmostEqual(float(out_vllm[3, 0]), 0.0, places=5)
            self.assertAlmostEqual(float(out_trt[3, 0]), 0.75, places=5)

    def test_bop1_mixed_batch_chunked_prefill_skip_and_lifecycle_cleanup(self) -> None:
        n_layers, n_embd = 2, 16
        bop = _make_bop_probe(n_layers=n_layers, n_embd=n_embd)
        with tempfile.TemporaryDirectory() as td:
            p = save_bundle(Path(td) / "bop_only.bga", bop=bop)
            model = _FakeTRTLLMModel(n_layers)
            sc = BGARuntimeSidecar(p, device="cpu", per_request_gate=True)
            handles = attach_beryl_to_trtllm_model(model, sc, use_custom_op=False)
            self.assertEqual(len(handles), 1)

            x_mix = torch.zeros((5, n_embd), dtype=torch.float32)
            x_mix[0, 0] = 9.0
            x_mix[2, 0] = 0.1
            x_mix[3, 0] = 2.5
            x_mix[4, 0] = 9.0
            x_ref = x_mix.clone()
            out = model(x_mix)
            self.assertTrue(torch.equal(out.view(torch.int32), x_ref.view(torch.int32)))

            logits = torch.zeros((3, 10), dtype=torch.float32)
            apply_bop_to_trtllm_logits(sc, logits, ["r_pre", "r_dec", "r_off"], think_end_id=4)
            self.assertEqual(float(logits.abs().max().item()), 0.0)

            apply_bop_to_trtllm_logits(
                sc,
                logits,
                ["r_pre", "r_dec", "r_off"],
                think_end_id=4,
                in_think_flags=[True, True, True],
                req_gates={"r_pre": 1, "r_dec": 1, "r_off": 0},
                score_row_indices=[2, 3, 4],
            )
            self.assertEqual(float(logits[0, 4].item()), 0.0)
            self.assertAlmostEqual(float(logits[1, 4].item()), 3.0, places=5)
            self.assertEqual(float(logits[2, 4].item()), 0.0)

            x_chunk = torch.zeros((2, n_embd), dtype=torch.float32)
            x_chunk[:, 0] = 2.5
            _ = model(x_chunk)
            logits_chunk = torch.zeros((2, 10), dtype=torch.float32)
            apply_bop_to_trtllm_logits(
                sc,
                logits_chunk,
                ["r_mid_chunk", "r_ready"],
                think_end_id=4,
                in_think_flags=[True, True],
                sample_valid_flags=[False, True],
            )
            self.assertEqual(float(logits_chunk[0, 4].item()), 0.0)
            self.assertAlmostEqual(float(logits_chunk[1, 4].item()), 3.0, places=5)
            assert sc.bop is not None
            self.assertNotIn("r_mid_chunk", sc.bop._trackers)
            self.assertIn("r_ready", sc.bop._trackers)

            _STATE["req_gate_by_id"]["r_ready"] = 1
            _STATE["req_tail_k_by_id"]["r_ready"] = 2
            finish_trtllm_request("r_ready", sc)
            self.assertNotIn("r_ready", _STATE["req_gate_by_id"])
            self.assertNotIn("r_ready", _STATE["req_tail_k_by_id"])
            self.assertNotIn("r_ready", sc.bop._trackers)

            _STATE["req_gate_by_id"]["r_dec"] = 1
            sync_trtllm_request_lifecycle(types.SimpleNamespace(finished_req_ids=["r_dec"]), sc)
            self.assertNotIn("r_dec", _STATE["req_gate_by_id"])
            self.assertNotIn("r_dec", sc.bop._trackers)

    def test_brl1_continuous_batching_end_to_end(self) -> None:
        n_layers, n_embd = 2, 16
        lr = _make_lowrank_adapter(n_layers=n_layers, n_embd=n_embd)
        with tempfile.TemporaryDirectory() as td:
            p = save_bundle(Path(td) / "brl_only.bga", lowrank=lr)
            model = _FakeTRTLLMModel(n_layers)
            sc = BGARuntimeSidecar(p, device="cpu", per_request_gate=True)
            attach_beryl_to_trtllm_model(model, sc, use_custom_op=False)

            rids_p, bnds_p = build_trtllm_lowrank_rows(
                req_ids=["r_pos", "r_neg", "r_off"],
                num_scheduled_tokens=[2, 2, 1],
                num_prompt_tokens=[2, 2, 1],
                num_computed_tokens=[0, 0, 0],
                req_gates={"r_pos": 1, "r_neg": 1, "r_off": 0},
            )
            sc.update_token_gate([int(TokenGate.ENABLE)] * 4 + [0], total_rows=5)
            sc.configure_lowrank_batch(rids_p, bnds_p, total_rows=5)
            x_pre = torch.zeros((5, n_embd), dtype=torch.float32)
            x_pre[1, 0] = 2.0
            x_pre[3, 0] = -2.0
            x_pre[4, 0] = 5.0
            _ = model(x_pre)

            rids_d, bnds_d = build_trtllm_lowrank_rows(
                req_ids=["r_pos", "r_neg", "r_off"],
                num_scheduled_tokens=[1, 1, 1],
                num_prompt_tokens=[2, 2, 1],
                num_computed_tokens=[2, 2, 1],
                req_gates={"r_pos": 1, "r_neg": 1, "r_off": 0},
            )
            sc.update_token_gate(
                [int(TokenGate.ENABLE | TokenGate.IN_ANSWER), int(TokenGate.ENABLE | TokenGate.IN_ANSWER), 0],
                total_rows=3,
            )
            sc.configure_lowrank_batch(rids_d, bnds_d, total_rows=3)
            x_dec = torch.zeros((3, n_embd), dtype=torch.float32)
            x_dec[:, 1] = 2.0
            x_dec_ref = x_dec.clone()
            out_dec = model(x_dec)

            self.assertGreater(abs(float(out_dec[0, 2].item())), 0.5)
            self.assertTrue(torch.equal(out_dec[1], x_dec_ref[1]))
            self.assertTrue(torch.equal(out_dec[2], x_dec_ref[2]))

            finish_trtllm_request("r_pos", sc)
            finish_trtllm_request("r_neg", sc)

            # Verify generate_async stream completion and cancellation release live BOP1 & BRL1 state.
            p_combo = save_bundle(
                Path(td) / "combo.bga",
                bop=_make_bop_probe(n_layers=n_layers, n_embd=n_embd),
                lowrank=lr,
            )
            os.environ["BERYL_BGA_PATH"] = str(p_combo)
            os.environ["BERYL_PER_REQUEST"] = "1"
            sc_combo = BGARuntimeSidecar(p_combo, device="cpu", per_request_gate=True)
            _STATE["sidecars"]["cpu"] = sc_combo
            _STATE["active_bga_path"] = str(p_combo)
            assert sc_combo.bop is not None and sc_combo.lowrank is not None

            class _FakeStream:
                def __init__(self, rid: str) -> None:
                    self.request_id = rid

                def __aiter__(self):
                    async def _gen():
                        yield types.SimpleNamespace(request_id=self.request_id)
                        yield types.SimpleNamespace(request_id=self.request_id)

                    return _gen()

            class _Gen:
                tokenizer = None

                def generate_async(self, inputs, sampling_params=None, cache_salt=None):
                    return _FakeStream(inputs["rid"])

            class _SrvCombo:
                def __init__(self) -> None:
                    self.app = types.SimpleNamespace(add_middleware=lambda _mw: None)
                    self.generator = _Gen()

            _patch_openai_server(types.SimpleNamespace(OpenAIServer=_SrvCombo))
            srv_combo = _SrvCombo()

            async def _run_combo() -> None:
                s_ok = srv_combo.generator.generate_async({"rid": "r_combo_ok"})
                sc_combo.bop.step_request("r_combo_ok", 5.0, in_think=True)
                sc_combo.configure_lowrank_batch(["r_combo_ok"], [True], total_rows=1)
                self.assertIn("r_combo_ok", sc_combo.bop._trackers)
                self.assertIn("r_combo_ok", sc_combo.lowrank._req_to_slot)
                async for _ in s_ok:
                    pass
                self.assertNotIn("r_combo_ok", sc_combo.bop._trackers)
                self.assertNotIn("r_combo_ok", sc_combo.lowrank._req_to_slot)

                s_abort = srv_combo.generator.generate_async({"rid": "r_combo_abort"})
                sc_combo.bop.step_request("r_combo_abort", 5.0, in_think=True)
                sc_combo.configure_lowrank_batch(["r_combo_abort"], [True], total_rows=1)
                self.assertIn("r_combo_abort", sc_combo.bop._trackers)
                self.assertIn("r_combo_abort", sc_combo.lowrank._req_to_slot)
                s_abort.abort()
                self.assertNotIn("r_combo_abort", sc_combo.bop._trackers)
                self.assertNotIn("r_combo_abort", sc_combo.lowrank._req_to_slot)

            asyncio.run(_run_combo())

    def test_model_engine_patch_forward_hot_reload_and_cleanup(self) -> None:
        n_layers, n_embd = 2, 16
        with tempfile.TemporaryDirectory() as td:
            p = save_bundle(
                Path(td) / "full.bga",
                sidecar=_make_bga_sidecar(n_layers=n_layers, n_embd=n_embd, weight=1.0),
                bop=_make_bop_probe(n_layers=n_layers, n_embd=n_embd),
            )
            os.environ["BERYL_BGA_PATH"] = str(p)
            os.environ["BERYL_BGA_HOT_RELOAD"] = "1"
            os.environ["BERYL_THINK_START_ID"] = "90"
            os.environ["BERYL_THINK_END_ID"] = "91"

            class _FakePyTorchModelEngine:
                def __init__(self) -> None:
                    self.device = torch.device("cpu")
                    self.model = _FakeTRTLLMModel(n_layers)

                def forward(self, scheduled_requests, resource_manager=None):
                    x = scheduled_requests.hidden_in
                    h = self.model(x)
                    n_reqs = len(scheduled_requests.context_requests) + len(
                        scheduled_requests.generation_requests
                    )
                    return {"hidden": h, "logits": torch.zeros((n_reqs, 100), dtype=torch.float32)}

            mod = types.SimpleNamespace(PyTorchModelEngine=_FakePyTorchModelEngine)
            _patch_model_engine(mod)
            engine = mod.PyTorchModelEngine()
            self.assertTrue(getattr(engine.model, "_beryl_trtllm_hooks_attached", False))
            self.assertEqual(_STATE["active_bga_path"], str(p))

            r1 = types.SimpleNamespace(
                request_id="req1",
                orig_prompt_len=2,
                num_computed_tokens=2,
                prompt_tokens=[10, 90],
                output_token_ids=[5],
                beryl_gate=1,
                is_finished=False,
            )
            r2 = types.SimpleNamespace(
                request_id="req2",
                orig_prompt_len=2,
                num_computed_tokens=2,
                prompt_tokens=[10, 90],
                output_token_ids=[5],
                beryl_gate=0,
                is_finished=True,
            )
            x_in = torch.zeros((2, n_embd), dtype=torch.float32)
            x_in[0, 0] = 3.0
            x_in[1, 0] = 3.0
            batch = types.SimpleNamespace(
                context_requests=[],
                generation_requests=[r1, r2],
                hidden_in=x_in,
            )
            out1 = engine.forward(batch)
            self.assertAlmostEqual(float(out1["hidden"][0, 0].item()), 0.0, places=5)
            self.assertAlmostEqual(float(out1["hidden"][1, 0].item()), 3.0, places=5)
            self.assertAlmostEqual(float(out1["logits"][0, 91].item()), 3.0, places=5)
            self.assertEqual(float(out1["logits"][1, 91].item()), 0.0)
            self.assertNotIn("req2", _STATE["req_gate_by_id"])

            sc = _STATE["sidecars"]["cpu"]
            assert sc.table is not None
            ptr_before = sc.table.params4.data_ptr()
            time.sleep(0.01)
            save_bundle(
                p,
                sidecar=_make_bga_sidecar(n_layers=n_layers, n_embd=n_embd, weight=0.5),
                bop=_make_bop_probe(n_layers=n_layers, n_embd=n_embd),
            )
            os.utime(p, (time.time() + 2.0, time.time() + 2.0))
            self.assertTrue(maybe_reload_sidecar(sc))
            self.assertEqual(sc.table.params4.data_ptr(), ptr_before)
            self.assertFalse(maybe_reload_sidecar(sc))

            r1_next = types.SimpleNamespace(
                request_id="req1",
                orig_prompt_len=2,
                num_computed_tokens=3,
                prompt_tokens=[10, 90],
                output_token_ids=[5, 6],
                beryl_gate=1,
                is_finished=True,
            )
            x_in2 = torch.zeros((1, n_embd), dtype=torch.float32)
            x_in2[0, 0] = 3.0
            out2 = engine.forward(
                types.SimpleNamespace(context_requests=[], generation_requests=[r1_next], hidden_in=x_in2)
            )
            self.assertAlmostEqual(float(out2["hidden"][0, 0].item()), 0.75, places=4)
            self.assertNotIn("req1", _STATE["req_gate_by_id"])

    def test_tp_rank0_coeff_resolution_from_trtllm_distributed(self) -> None:
        fake_pg = object()
        root_mod = types.ModuleType("tensorrt_llm")
        root_mod.__version__ = "0.19.0"  # type: ignore[attr-defined]
        root_mod.__path__ = []  # type: ignore[attr-defined]
        torch_mod = types.ModuleType("tensorrt_llm._torch")
        torch_mod.__path__ = []  # type: ignore[attr-defined]
        dist_mod = types.ModuleType("tensorrt_llm._torch.distributed")
        dist_mod.get_tp_size = lambda: 2  # type: ignore[attr-defined]
        dist_mod.get_tp_rank = lambda: 1  # type: ignore[attr-defined]
        dist_mod.get_tp_group = lambda: types.SimpleNamespace(device_group=fake_pg)  # type: ignore[attr-defined]
        root_mod._torch = torch_mod  # type: ignore[attr-defined]
        torch_mod.distributed = dist_mod  # type: ignore[attr-defined]

        saved_mods = {
            name: sys.modules.get(name)
            for name in ("tensorrt_llm", "tensorrt_llm._torch", "tensorrt_llm._torch.distributed")
        }
        try:
            sys.modules["tensorrt_llm"] = root_mod
            sys.modules["tensorrt_llm._torch"] = torch_mod
            sys.modules["tensorrt_llm._torch.distributed"] = dist_mod
            tp_size, tp_rank, tp_pg = trt_plugin._resolve_tp_info()
            self.assertEqual((tp_size, tp_rank), (2, 1))
            self.assertIs(tp_pg, fake_pg)
            self.assertEqual(trt_plugin.detect_trtllm_version(), "0.19.0")
        finally:
            for name, orig in saved_mods.items():
                if orig is None:
                    sys.modules.pop(name, None)
                else:
                    sys.modules[name] = orig

    def test_cache_salt_id_multiprocess_ipc_and_tokenizer_without_len(self) -> None:
        # 1. Bit-packed cache_salt_id carries (gate, tail_k) across RPC/MPI worker boundaries.
        salt_g0 = "__beryl_gate:0__"
        salt_g1 = "__beryl_gate:1:deadbeef1234:tk4:ph001122334455__"
        id_g0 = trt_plugin.encode_beryl_cache_salt_id(salt_g0, 0x123456789ABCDEF0)
        id_g1 = trt_plugin.encode_beryl_cache_salt_id(salt_g1, 0x123456789ABCDEF0)
        self.assertNotEqual(id_g0, id_g1)
        self.assertEqual(trt_plugin.decode_beryl_cache_salt_id(id_g0), (0, None))
        self.assertEqual(trt_plugin.decode_beryl_cache_salt_id(id_g1), (1, 4))

        # Plain user salt colliding on the top 16 bits avoids the Beryl magic tag cleanly.
        colliding_plain = trt_plugin.encode_beryl_cache_salt_id("tenant-a", 0xBE47_0000_0000_0001)
        self.assertIsNone(trt_plugin.decode_beryl_cache_salt_id(colliding_plain))

        # _req_gate_from_obj decodes gate directly from LlmRequest.cache_salt_id when req_id isn't local,
        # and prefers authoritative cache_salt_id over stale warmup IDs in _STATE["req_gate_by_id"].
        req_warmup = types.SimpleNamespace(request_id="9", cache_salt_id=None, orig_prompt_len=4)
        trt_plugin._extract_scheduled_batch_meta(
            types.SimpleNamespace(context_requests=[req_warmup], generation_requests=[]),
            default_gate=0,
            fallback_tk=0,
            think_start_id=None,
            think_end_id=None,
        )
        self.assertNotIn("9", _STATE["req_gate_by_id"])

        # Even if a stale entry existed in _STATE["req_gate_by_id"], authoritative cache_salt_id wins.
        _STATE["req_gate_by_id"]["9"] = 0
        req_g1 = types.SimpleNamespace(request_id="9", cache_salt_id=id_g1, orig_prompt_len=4)
        req_g0 = types.SimpleNamespace(request_id="remote-0", cache_salt_id=id_g0, orig_prompt_len=4)
        self.assertEqual(trt_plugin._req_gate_from_obj(req_g1, "9", default_gate=0), (1, True))
        self.assertEqual(trt_plugin._req_gate_from_obj(req_g0, "remote-0", default_gate=1), (0, True))
        meta_real = trt_plugin._extract_scheduled_batch_meta(
            types.SimpleNamespace(context_requests=[req_g1], generation_requests=[]),
            default_gate=0,
            fallback_tk=0,
            think_start_id=None,
            think_end_id=None,
        )
        self.assertEqual(meta_real["req_gates"]["9"], 1)
        self.assertEqual(meta_real["tail_ks"], [4])

        # _infer_model_name resolves PyTorchModelEngine.llm_args.model instead of class name fallback.
        eng_with_args = types.SimpleNamespace(
            llm_args=types.SimpleNamespace(model="/models/Qwen3-0.6B"),
        )
        self.assertEqual(trt_plugin._infer_model_name(eng_with_args), "/models/Qwen3-0.6B")

        # 2. Tokenizer subclasses raising NotImplementedError on __len__() (HF PreTrainedTokenizerBase)
        #    must never crash _resolve_engine_think_ids or _wrap_llm_generate_async.
        class _NoLenTokenizer:
            unk_token_id = 0

            def __len__(self) -> int:
                raise NotImplementedError()

            def convert_tokens_to_ids(self, tok: str) -> int:
                return {"<think>": 151667, "</think>": 151668}.get(tok, -1)

        engine_stub = types.SimpleNamespace(tokenizer=_NoLenTokenizer())
        self.assertEqual(trt_plugin._resolve_engine_think_ids(engine_stub), (151667, 151668))


if __name__ == "__main__":
    unittest.main()
