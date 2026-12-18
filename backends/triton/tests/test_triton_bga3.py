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


class TestSglangHookContract(unittest.TestCase):
    def setUp(self) -> None:
        if torch is not None:
            from beryl_triton import sglang_hook as hook_mod
        else:
            from beryl_triton import sglang_protocol as hook_mod  # type: ignore[no-redef]

        self.hook_mod = hook_mod
        self._env_backup = {
            k: os.environ.get(k)
            for k in (
                "BERYL_BGA_PATH",
                "BERYL_BGA_MAP",
                "BERYL_BGA_HOT_RELOAD",
                "BERYL_PER_REQUEST",
                "BERYL_MODE",
                "BERYL_DEFAULT_GATE",
                "BERYL_TRACE_BATCH",
                "BERYL_GATE_HEADER",
                "BERYL_GATE_FIELD",
                "BERYL_THINK_CLOSE_SEQ",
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
            responses: list[dict] = []

            async def recv():
                nonlocal sent
                if not sent:
                    sent = True
                    return {"type": "http.request", "body": raw, "more_body": False}
                return {"type": "http.disconnect"}

            async def send(msg):
                responses.append(msg)

            scope = {"type": "http", "method": "POST", "path": path, "headers": hdrs}
            await mw(scope, recv, send)
            status = responses[0]["status"] if responses else 0
            return status, scope.get("state", {}).get("beryl_gate")

        async def run_all():
            # Unified HTTP gate contract: Header OR Body OR matching both -> 200 OK;
            # missing both -> default gate=0 (fail-closed); invalid/conflicting -> HTTP 400.
            for p in ("/v1/chat/completions", "/v1/completions", "/generate", "/v1/responses", "/v1/messages"):
                st, g = await send_req(p, {"model": "m", "beryl_gate": 1, "temperature": 0.0}, [(b"x-beryl-gate", b"1")])
                self.assertEqual((st, g), (200, 1))
                self.assertEqual(captured[-1][0], 1)
                self.assertNotIn("beryl_gate", captured[-1][1])

            # Header-only OR body-only both work identically across SGLang / vLLM / oMLX.
            self.assertEqual(await send_req("/v1/chat/completions", {"model": "m"}, [(b"x-beryl-gate", b"1")]), (200, 1))
            self.assertEqual(await send_req("/v1/chat/completions", {"model": "m", "beryl_gate": 1}, []), (200, 1))
            self.assertNotIn("beryl_gate", captured[-1][1])
            self.assertEqual(await send_req("/v1/chat/completions", {"beryl_gate": 0}, [(b"x-beryl-gate", b"0")]), (200, 0))
            self.assertEqual(await send_req("/v1/chat/completions", {}, []), (200, 0))

            bad_400_cases = [
                ("conflict", {"beryl_gate": 1}, [(b"x-beryl-gate", b"0")]),
                ("bool_true", {"beryl_gate": True}, [(b"x-beryl-gate", b"1")]),
                ("str_one", {"beryl_gate": "1"}, [(b"x-beryl-gate", b"1")]),
                ("dup_hdr", {"beryl_gate": 1}, [(b"x-beryl-gate", b"1"), (b"x-beryl-gate", b"1")]),
                ("comma_hdr", {"beryl_gate": 1}, [(b"x-beryl-gate", b"1, 1")]),
                ("mixed_salt", {"beryl_gate": 1, "cache_salt": "__beryl_gate:1__"}, [(b"x-beryl-gate", b"1")]),
                ("mixed_extra", {"beryl_gate": 1, "extra_body": {"beryl_gate": 1}}, [(b"x-beryl-gate", b"1")]),
            ]
            for label, body, hdrs in bad_400_cases:
                st, _ = await send_req("/v1/chat/completions", dict(body), hdrs)
                self.assertEqual(st, 400, f"{label} must fail closed with HTTP 400")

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
            types.SimpleNamespace(cache_salt="__beryl_gate:1:deadbeef0123__"),
            types.SimpleNamespace(cache_salt=None),
            types.SimpleNamespace(cache_salt="__beryl_gate:1__", is_chunked=1),
        ]
        g_pre = int(TokenGate.ENABLE | TokenGate.IN_PREFILL)
        g_dec = int(TokenGate.ENABLE | TokenGate.IN_ANSWER)
        b_ext = types.SimpleNamespace(reqs=reqs, forward_mode=FakeMode("EXTEND"), extend_lens=[2, 3, 1, 2])
        rg, tg = self.hook_mod.build_token_gates_for_batch(b_ext)
        self.assertEqual(rg, [0, 1, 0, 1])
        # Unconfirmed provenance without frozen :tk<K> defaults to K=0 (zero prompt tokens marked IN_ANSWER).
        self.assertEqual(tg, [0, 0, g_pre, g_pre, g_pre, 0, g_pre, g_pre])

        # With frozen :tk1 in cache_salt, Req 1's final prompt token becomes IN_ANSWER while middle chunk stays IN_PREFILL.
        reqs_tk1 = [
            reqs[0],
            types.SimpleNamespace(cache_salt="__beryl_gate:1:deadbeef0123:tk1:ph0123456789ab__"),
            reqs[2],
            types.SimpleNamespace(cache_salt="__beryl_gate:1:deadbeef0123:tk1:ph0123456789ab__", is_chunked=1),
        ]
        b_ext_tk1 = types.SimpleNamespace(reqs=reqs_tk1, forward_mode=FakeMode("EXTEND"), extend_lens=[2, 3, 1, 2])
        _, tg_tk1 = self.hook_mod.build_token_gates_for_batch(b_ext_tk1)
        self.assertEqual(tg_tk1, [0, 0, g_pre, g_pre, g_dec, 0, g_pre, g_pre])

        b_dec = types.SimpleNamespace(reqs=reqs[:2], forward_mode=FakeMode("DECODE"))
        rg_d, tg_d = self.hook_mod.build_token_gates_for_batch(b_dec)
        self.assertEqual(rg_d, [0, 1])
        self.assertEqual(tg_d, [0, g_dec])

        # IN_THINK stage bit propagates into decode token_gate when req_in_think is True.
        g_think = int(TokenGate.ENABLE | TokenGate.IN_THINK)
        _, tg_think = self.hook_mod.build_token_gates_for_batch(
            b_dec, req_in_think=[False, True]
        )
        self.assertEqual(tg_think, [0, g_think])

    def test_reverse_in_think_and_stage_insensitive_cache_salt_and_brl_rows(self) -> None:
        # 1. Reverse `<think>` scan handles >16 prompt tokens + >16 output tokens without truncation.
        long_prompt = [10] * 40 + [900] + [11] * 25
        self.assertTrue(
            self.hook_mod.infer_in_think_reverse(long_prompt, [12] * 30, 900, 901)
        )
        self.assertFalse(
            self.hook_mod.infer_in_think_reverse(long_prompt, [12] * 30 + [901, 13], 900, 901)
        )

        # 2. StageMask.ALL sidecars (stage_sensitive=False, has_lowrank=False) omit `:ph<hash>` so
        # cross-request Prefix Cache sharing stays 100% intact across distinct prompts.
        s1, k1 = self.hook_mod.freeze_request_cache_salt(
            gate=1,
            digest="aabbccddeeff",
            existing_salt=None,
            tokenizer=None,
            prompt_token_ids=[1, 2, 3, 4],
            provenance="chat_template",
            stage_sensitive=False,
            has_lowrank=False,
        )
        s2, k2 = self.hook_mod.freeze_request_cache_salt(
            gate=1,
            digest="aabbccddeeff",
            existing_salt=None,
            tokenizer=None,
            prompt_token_ids=[1, 2, 3, 99],
            provenance="chat_template",
            stage_sensitive=False,
            has_lowrank=False,
        )
        self.assertEqual((k1, k2), (0, 0))
        self.assertEqual(s1, s2)
        self.assertNotIn(":ph", s1)

        # 3. BRL1 sidecar (has_lowrank=True) always freezes tail_k >= 1 + `:ph<hash>`.
        s_lr, k_lr = self.hook_mod.freeze_request_cache_salt(
            gate=1,
            digest=None,
            existing_salt=None,
            tokenizer=None,
            prompt_token_ids=[1, 2, 3, 4],
            provenance="unknown",
            stage_sensitive=False,
            has_lowrank=True,
        )
        self.assertGreaterEqual(k_lr, 1)
        self.assertIn(":ph", s_lr)

        # 4. build_lowrank_rows_for_batch marks ONLY boundary pos == len(P)-1 on enabled prefill.
        class FakeMode:
            def __init__(self, mode: str):
                self.mode = mode
            def is_idle(self): return self.mode == "IDLE"
            def is_decode(self): return self.mode == "DECODE"
            def is_target_verify(self): return self.mode == "TARGET_VERIFY"

        r_off = types.SimpleNamespace(rid="r0", cache_salt="__beryl_gate:0__", origin_input_ids=[1, 2])
        r_on = types.SimpleNamespace(rid="r1", cache_salt="__beryl_gate:1__", origin_input_ids=[5, 6, 7])
        b_ext = types.SimpleNamespace(
            reqs=[r_off, r_on], forward_mode=FakeMode("EXTEND"), extend_lens=[2, 3]
        )
        rids, bnds = self.hook_mod.build_lowrank_rows_for_batch(b_ext)
        self.assertEqual(rids, [None, None, None, None, "r1"])
        self.assertEqual(bnds, [False, False, False, False, True])

        b_dec = types.SimpleNamespace(reqs=[r_off, r_on], forward_mode=FakeMode("DECODE"))
        rids_d, bnds_d = self.hook_mod.build_lowrank_rows_for_batch(b_dec)
        self.assertEqual(rids_d, [None, "r1"])
        self.assertEqual(bnds_d, [False, False])

    @unittest.skipIf(torch is None, "PyTorch is required for SGLang runtime hook patchers")
    def test_upstream_symbol_drift_diagnostics(self) -> None:
        from beryl_triton import sglang_hook as hm

        orig_patched = set(hm._STATE["patched_mods"])
        orig_warnings = list(hm._STATE["drift_warnings"])
        try:
            hm._STATE["patched_mods"].discard("model_runner")
            hm._STATE["drift_warnings"].clear()

            # Simulate an upstream SGLang refactor where ModelRunner._forward_raw was renamed.
            drifted_mod = types.SimpleNamespace(ModelRunner=types.SimpleNamespace())
            hm._patch_model_runner(drifted_mod)

            self.assertNotIn("model_runner", hm._STATE["patched_mods"])
            diag = hm.get_sglang_hook_diagnostics()
            self.assertEqual(diag["tested_range"], hm.TESTED_SGLANG_RANGE)
            self.assertEqual(len(diag["drift_warnings"]), 1)
            warn = diag["drift_warnings"][0]
            self.assertEqual(warn["key"], "model_runner")
            self.assertEqual(warn["tier"], "core")
            self.assertIn("ModelRunner._forward_raw", warn["missing_required"])

            # Under BERYL_PER_REQUEST=1, core contract drift MUST fail closed with RuntimeError.
            os.environ["BERYL_PER_REQUEST"] = "1"
            with self.assertRaises(RuntimeError):
                hm._patch_model_runner(drifted_mod)
        finally:
            hm._STATE["patched_mods"].clear()
            hm._STATE["patched_mods"].update(orig_patched)
            hm._STATE["drift_warnings"].clear()
            hm._STATE["drift_warnings"].extend(orig_warnings)

    @unittest.skipIf(torch is None, "PyTorch is required for SGLang model attachment tests")
    def test_generic_sglang_model_attach_and_fail_closed(self) -> None:
        from beryl_triton import sglang_hook as hm
        from beryl_triton.sidecar import BGARuntimeSidecar

        class _Sub(torch.nn.Module):
            def __init__(self, *, reduce_results: bool = True) -> None:
                super().__init__()
                self.reduce_results = reduce_results

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return x

        class _GemmaLayer(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.self_attn = _Sub(reduce_results=False)
                self.post_attention_layernorm = _Sub()
                self.pre_feedforward_layernorm = _Sub()
                self.mlp = _Sub(reduce_results=False)
                self.post_feedforward_layernorm = _Sub()

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                x = x + self.post_attention_layernorm(self.self_attn(x))
                x = x + self.post_feedforward_layernorm(self.mlp(self.pre_feedforward_layernorm(x)))
                return x

        class _GemmaModel(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.model = types.SimpleNamespace(layers=torch.nn.ModuleList([_GemmaLayer(), _GemmaLayer()]))

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                for lyr in self.model.layers:
                    x = lyr(x)
                return x

        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "gemma_v3.bga"
            sc_ref = _make_bga3_sidecar(p, n_layers=2, n_embd=32, active_site=2, n_axes=2)
            os.environ["BERYL_BGA_PATH"] = str(p)
            rt = BGARuntimeSidecar(p, device="cpu", per_request_gate=False)
            hm._STATE["sidecars"][str(rt.device)] = rt
            try:
                gm = _GemmaModel()
                n_att = hm.attach_generic_sglang_model(gm, rt)
                self.assertEqual(n_att, 1)
                x = torch.zeros((2, 32), dtype=torch.float32)
                x[0] = torch.from_numpy(2.0 * sc_ref.dir_v[2, 0])
                out = gm(x.clone())
                self.assertFalse(torch.equal(out[0], x[0]))
                self.assertTrue(torch.equal(out[1].view(torch.int32), x[1].view(torch.int32)))

                # Empty layer shell with active sidecar must fail closed (0 hooks attached).
                bad_model = types.SimpleNamespace(
                    model=types.SimpleNamespace(layers=[types.SimpleNamespace(), types.SimpleNamespace()])
                )
                with self.assertRaises(RuntimeError):
                    hm.attach_generic_sglang_model(bad_model, rt)

                # PP > 1 must fail closed.
                pp_runner = types.SimpleNamespace(server_args=types.SimpleNamespace(pp_size=2))
                with self.assertRaises(RuntimeError):
                    hm._assert_supported_parallelism(pp_runner)
            finally:
                rt.remove()
                hm._STATE["sidecars"].pop(str(rt.device), None)
                hm._STATE["attached_model_ids"].clear()

    def test_bga_map_resolution_and_startup_validation(self) -> None:
        from beryl_triton.sglang_protocol import (
            parse_bga_map,
            resolve_bga_path_for_model,
            validate_startup_env,
        )

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            p_qwen = root / "qwen3_8b.bga"
            p_llama = root / "llama_70b.bga"
            p_def = root / "default.bga"
            _make_bga3_sidecar(p_qwen, n_layers=2, n_embd=32, n_axes=2)
            _make_bga3_sidecar(p_llama, n_layers=4, n_embd=64, n_axes=2)
            _make_bga3_sidecar(p_def, n_layers=3, n_embd=48, n_axes=1)

            # 1. Comma-separated pattern=path,... format.
            os.environ["BERYL_BGA_MAP"] = f"Qwen3-8B={p_qwen},Llama-70B={p_llama},*={p_def}"
            self.assertEqual(resolve_bga_path_for_model(model_name="Qwen/Qwen3-8B"), str(p_qwen))
            self.assertEqual(resolve_bga_path_for_model(model_name="meta-llama/Llama-70B-Instruct"), str(p_llama))
            self.assertEqual(resolve_bga_path_for_model(model_name="Mistral-7B"), str(p_def))
            # Geometry lookup when model_name is omitted.
            self.assertEqual(resolve_bga_path_for_model(n_layers=4, n_embd=64), str(p_llama))

            # 2. JSON string format.
            os.environ["BERYL_BGA_MAP"] = json.dumps({"Qwen3": str(p_qwen), "Llama": str(p_llama)})
            self.assertEqual(resolve_bga_path_for_model(model_name="Qwen3-8B"), str(p_qwen))
            self.assertIsNone(resolve_bga_path_for_model(model_name="Unknown-Model"))

            # 3. JSON file format + startup validation with BERYL_PER_REQUEST=1.
            map_file = root / "bga_map.json"
            map_file.write_text(json.dumps({"Qwen3": str(p_qwen), "*": str(p_def)}), encoding="utf-8")
            os.environ["BERYL_BGA_MAP"] = str(map_file)
            self.assertEqual(parse_bga_map(str(map_file)), {"Qwen3": str(p_qwen), "*": str(p_def)})
            os.environ["BERYL_PER_REQUEST"] = "1"
            self.assertIn(validate_startup_env(), (str(p_qwen), str(p_def)))

            # Fallback to BERYL_BGA_PATH when map doesn't match.
            os.environ["BERYL_BGA_MAP"] = json.dumps({"OtherModel": str(p_llama)})
            os.environ["BERYL_BGA_PATH"] = str(p_qwen)
            self.assertEqual(resolve_bga_path_for_model(model_name="Qwen3-8B"), str(p_qwen))
            # Geometry mismatch filters BERYL_BGA_PATH when n_layers is explicitly supplied.
            self.assertIsNone(resolve_bga_path_for_model(model_name="Qwen3-8B", n_layers=8, n_embd=32))

            # Bound _ACTIVE_BGA_PATH takes precedence over BERYL_BGA_PATH so RadixCache salt
            # always uses the exact same `.bga` digest as the loaded model weights.
            from beryl.bundle import load_bundle
            from beryl_triton.sglang_protocol import current_residual_digest, set_active_bga_path

            os.environ["BERYL_BGA_MAP"] = json.dumps({"Llama-70B": str(p_llama)})
            os.environ["BERYL_BGA_PATH"] = str(p_qwen)
            set_active_bga_path(str(p_llama))
            try:
                self.assertEqual(current_residual_digest(), load_bundle(p_llama).residual_digest)
                self.assertNotEqual(current_residual_digest(), load_bundle(p_qwen).residual_digest)
            finally:
                set_active_bga_path(None)

    def test_asgi_middleware_delegates_subsequent_receive_calls(self) -> None:
        os.environ["BERYL_PER_REQUEST"] = "1"
        second_events: list[dict] = []

        async def streaming_app(scope, receive, send):
            first = await receive()
            self.assertEqual(first["type"], "http.request")
            second = await receive()
            second_events.append(second)
            await send({"type": "http.response.start", "status": 200, "headers": []})
            await send({"type": "http.response.body", "body": b"{}"})

        mw = self.hook_mod.BerylAsgiMiddleware(streaming_app)

        async def run_req():
            step = 0

            async def orig_receive():
                nonlocal step
                step += 1
                if step == 1:
                    return {"type": "http.request", "body": b'{"model":"m","beryl_gate":1}', "more_body": False}
                return {"type": "http.custom_wait_event", "ok": True}

            async def send(_msg):
                pass

            await mw(
                {"type": "http", "method": "POST", "path": "/v1/chat/completions", "headers": []},
                orig_receive,
                send,
            )

        asyncio.run(run_req())
        self.assertEqual(second_events, [{"type": "http.custom_wait_event", "ok": True}])

    def test_kmp_think_close_spec_truncation(self) -> None:
        from beryl_triton.sglang_protocol import (
            find_think_close_cut,
            infer_in_think_reverse,
            truncate_spec_tokens_at_think_close,
        )

        # Single-token </think> cut.
        self.assertEqual(find_think_close_cut([10, 99, 20, 21], 99), (1, 0))
        self.assertEqual(truncate_spec_tokens_at_think_close([10, 99, 20, 21], True, 99), ([10, 99], 0, True))
        # </think> already at last position -> no truncation, hit_close=True.
        self.assertEqual(truncate_spec_tokens_at_think_close([10, 99], True, 99), ([10, 99], 0, True))
        # Outside <think> -> untouched, matched=0.
        self.assertEqual(
            truncate_spec_tokens_at_think_close([10, 99, 20, 21], False, 99),
            ([10, 99, 20, 21], 0, False),
        )

        # Multi-token KMP cut with overlapping prefix [1, 1, 2] on [1, 1, 1, 2, 50, 51] + -1 padding skip.
        self.assertEqual(find_think_close_cut([1, -1, 1, 1, 2, 50, 51], None, think_close_seq=[1, 1, 2]), (4, 0))
        self.assertEqual(
            truncate_spec_tokens_at_think_close([1, 1, 1, 2, 50, 51], True, None, think_close_seq=[1, 1, 2]),
            ([1, 1, 1, 2], 0, True),
        )
        # Cross-step persistent KMP matching across 1-token and multi-token steps.
        t1, m1, h1 = truncate_spec_tokens_at_think_close([10, 1], True, None, think_close_seq=[1, 1, 2], prev_matched=0)
        self.assertEqual((t1, m1, h1), ([10, 1], 1, False))
        t2, m2, h2 = truncate_spec_tokens_at_think_close([1], True, None, think_close_seq=[1, 1, 2], prev_matched=m1)
        self.assertEqual((t2, m2, h2), ([1], 2, False))
        t3, m3, h3 = truncate_spec_tokens_at_think_close([2, 60, 61], True, None, think_close_seq=[1, 1, 2], prev_matched=m2)
        self.assertEqual((t3, m3, h3), ([2], 0, True))

        # Pure multi-token think_close_seq without single think_end_id tracks <think> accurately.
        self.assertTrue(infer_in_think_reverse([5, 80, 10], [1, 1], 80, None, think_close_seq=[1, 1, 2]))
        self.assertFalse(infer_in_think_reverse([5, 80, 10], [1, 1, 2, 30], 80, None, think_close_seq=[1, 1, 2]))

    def test_pth_autoload_script_zero_overhead_and_activation(self) -> None:
        pth_path = Path(__file__).resolve().parents[1] / "beryl_triton_autoload.pth"
        self.assertTrue(pth_path.is_file(), "beryl_triton_autoload.pth must exist")
        lines = [ln for ln in pth_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        self.assertEqual(len(lines), 1)
        line = lines[0]
        self.assertTrue(line.startswith("import "), "pth executable line must start with 'import '")

        # 1. Unconfigured env (or BERYL_PER_REQUEST=0) -> zero imports.
        calls: list[str] = []
        fake_hook_mod = types.ModuleType("beryl_triton.sglang_hook")
        fake_hook_mod.install_sglang_hooks_from_pth = lambda: calls.append("installed") or True  # type: ignore[attr-defined]
        orig_mod = sys.modules.get("beryl_triton.sglang_hook")
        sys.modules["beryl_triton.sglang_hook"] = fake_hook_mod
        try:
            for k in ("BERYL_BGA_PATH", "BERYL_BGA_MAP", "BERYL_PER_REQUEST", "BERYL_MODE"):
                os.environ.pop(k, None)
            exec(compile(line, str(pth_path), "exec"), {})
            self.assertEqual(calls, [])

            os.environ["BERYL_BGA_PATH"] = "   "
            os.environ["BERYL_PER_REQUEST"] = "0"
            os.environ["BERYL_MODE"] = "global"
            exec(compile(line, str(pth_path), "exec"), {})
            self.assertEqual(calls, [])

            os.environ["BERYL_BGA_PATH"] = "/tmp/fake.bga"
            exec(compile(line, str(pth_path), "exec"), {})
            self.assertEqual(calls, ["installed"])

            os.environ.pop("BERYL_BGA_PATH", None)
            os.environ["BERYL_BGA_MAP"] = "Qwen3=/tmp/fake.bga"
            exec(compile(line, str(pth_path), "exec"), {})
            self.assertEqual(calls, ["installed", "installed"])

            # BERYL_PER_REQUEST=1 or BERYL_MODE=per_request without PATH/MAP MUST invoke fail-closed hook!
            os.environ.pop("BERYL_BGA_MAP", None)
            os.environ["BERYL_PER_REQUEST"] = "1"
            exec(compile(line, str(pth_path), "exec"), {})
            self.assertEqual(calls, ["installed", "installed", "installed"])

            os.environ.pop("BERYL_PER_REQUEST", None)
            os.environ["BERYL_MODE"] = "per_request"
            exec(compile(line, str(pth_path), "exec"), {})
            self.assertEqual(calls, ["installed", "installed", "installed", "installed"])
        finally:
            if orig_mod is None:
                sys.modules.pop("beryl_triton.sglang_hook", None)
            else:
                sys.modules["beryl_triton.sglang_hook"] = orig_mod

    @unittest.skipIf(torch is None, "PyTorch is required for SGLang fail-closed blocker tests")
    def test_pth_fail_closed_blocker_aborts_sglang_import_on_misconfig(self) -> None:
        from beryl_triton import sglang_hook as hm

        orig_meta_path = list(sys.meta_path)
        orig_installed = hm._STATE["installed"]
        orig_err = hm._STATE["startup_error"]
        try:
            hm._STATE["installed"] = False
            os.environ["BERYL_PER_REQUEST"] = "1"
            os.environ.pop("BERYL_BGA_PATH", None)
            os.environ.pop("BERYL_BGA_MAP", None)

            # install_sglang_hooks_from_pth does not let CPython site.py swallow the error:
            # it installs a fail-closed blocker on sys.meta_path that aborts `import sglang`.
            ok = hm.install_sglang_hooks_from_pth(force=True)
            self.assertFalse(ok)
            self.assertIsNotNone(hm.get_sglang_hook_diagnostics()["startup_error"])
            blockers = [f for f in sys.meta_path if isinstance(f, hm._FailClosedSglangBlocker)]
            self.assertEqual(len(blockers), 1)
            self.assertIsNone(blockers[0].find_spec("unrelated_pkg"))
            with self.assertRaisesRegex(RuntimeError, "Fail-closed startup block"):
                blockers[0].find_spec("sglang.srt.entrypoints.http_server")

            # Also verify strict_map raises on unmatched model under BERYL_PER_REQUEST=1.
            with tempfile.TemporaryDirectory() as td:
                p_a = Path(td) / "a.bga"
                _make_bga3_sidecar(p_a, n_layers=2, n_embd=32, n_axes=1)
                os.environ["BERYL_BGA_MAP"] = f"ModelA={p_a}"
                with self.assertRaisesRegex(RuntimeError, "did not match"):
                    hm._resolve_sglang_bga_path(model_name="UnmatchedModelB", strict_map=True)
        finally:
            sys.meta_path[:] = orig_meta_path
            hm._STATE["installed"] = orig_installed
            hm._STATE["startup_error"] = orig_err

    @unittest.skipIf(torch is None, "PyTorch is required for SGLang speculative verify tests")
    def test_sglang_spec_verify_truncation_and_optional_contract_drift(self) -> None:
        from beryl_triton import sglang_hook as hm

        # 1. SGLang v0.5.x EAGLEWorker.verify 4-tuple `(logits_output, EagleVerifyOutput, batch, can_cg)`
        # with packed 1D `verified_id`, `accept_length`, `accepted_indices`, `accept_length_per_req_cpu`,
        # and cross-step persistent KMP state.
        kmp_state: dict[str, int] = {}
        # Step 1: req0 emits partial multi-token close prefix [10, 1] (matches 1 of [1, 1, 2]).
        vo_step1 = types.SimpleNamespace(
            verified_id=torch.tensor([10, 1, 30, 31], dtype=torch.int64),
            accept_length=torch.tensor([2, 2], dtype=torch.int64),
            accepted_indices=torch.tensor([0, 1, 2, 3], dtype=torch.int64),
            accept_length_per_req_cpu=[2, 2],
        )
        logits_step1 = types.SimpleNamespace(next_token_logits=torch.arange(4 * 8, dtype=torch.float32).view(4, 8))
        hm.truncate_sglang_spec_verify_output(
            (logits_step1, vo_step1, None, False),
            req_in_think=[True, False],
            think_end_id=None,
            think_close_seq=(1, 1, 2),
            stage_or_bop_active=True,
            req_ids=["req0", "req1"],
            kmp_state=kmp_state,
        )
        self.assertEqual(kmp_state["req0"], 1)
        self.assertEqual(vo_step1.verified_id.tolist(), [10, 1, 30, 31])

        # Step 2: req0 emits [1, 2, 50, 51] -> completes [1, 1, 2] at idx 1 -> truncates [50, 51]!
        vo_step2 = types.SimpleNamespace(
            verified_id=torch.tensor([1, 2, 50, 51, 40, 1, 1, 2, 60], dtype=torch.int64),
            accept_length=torch.tensor([4, 5], dtype=torch.int64),
            accepted_indices=torch.tensor([10, 11, 12, 13, 20, 21, 22, 23, 24], dtype=torch.int64),
            accept_length_per_req_cpu=[4, 5],
        )
        logits_step2 = types.SimpleNamespace(next_token_logits=torch.arange(9 * 4, dtype=torch.float32).view(9, 4))
        hm.truncate_sglang_spec_verify_output(
            (logits_step2, vo_step2, None, True),
            req_in_think=[True, False],
            think_end_id=None,
            think_close_seq=(1, 1, 2),
            stage_or_bop_active=True,
            req_ids=["req0", "req1"],
            kmp_state=kmp_state,
        )
        self.assertEqual(kmp_state["req0"], 0)
        self.assertEqual(vo_step2.accept_length.tolist(), [2, 5])
        self.assertEqual(vo_step2.accept_length_per_req_cpu, [2, 5])
        self.assertEqual(vo_step2.verified_id.tolist(), [1, 2, 40, 1, 1, 2, 60])
        self.assertEqual(vo_step2.accepted_indices.tolist(), [10, 11, 20, 21, 22, 23, 24])
        self.assertEqual(int(logits_step2.next_token_logits.shape[0]), 7)

        # 2. Legacy 3-tuple (predict, accept_index, accept_length) truncation.
        predict = torch.tensor([10, 99, 20, 21, 30, 99, 40, 41], dtype=torch.int64)
        accept_index = torch.tensor([[0, 1, 2, 3], [4, 5, 6, 7]], dtype=torch.int64)
        accept_length = torch.tensor([4, 4], dtype=torch.int64)
        hm.truncate_sglang_spec_verify_output(
            (predict, accept_index, accept_length),
            req_in_think=[True, False],
            think_end_id=99,
            stage_or_bop_active=True,
        )
        self.assertEqual(accept_index[0].tolist(), [0, 1, -1, -1])
        self.assertEqual(int(accept_length[0].item()), 2)
        self.assertEqual(accept_index[1].tolist(), [4, 5, 6, 7])
        self.assertEqual(int(accept_length[1].item()), 4)

        # 3. Unrecognized verify output under in_think + fail_closed=True raises instead of silently bypassing.
        orig_patched = set(hm._STATE["patched_mods"])
        orig_warnings = list(hm._STATE["drift_warnings"])
        orig_fb = hm._STATE["active_fb"]
        orig_scs = dict(hm._STATE["sidecars"])
        try:
            hm._STATE["drift_warnings"].clear()
            with self.assertRaisesRegex(RuntimeError, "Cannot safely truncate"):
                hm.truncate_sglang_spec_verify_output(
                    types.SimpleNamespace(unexpected_field=123),
                    req_in_think=[True],
                    think_end_id=99,
                    stage_or_bop_active=True,
                    fail_closed=True,
                )
            self.assertEqual(len(hm._STATE["drift_warnings"]), 1)

            # 4. Optional speculative contract drift records diagnostic warning without crashing under PER_REQUEST=1.
            hm._STATE["patched_mods"].discard("speculative_eagle_worker")
            hm._STATE["drift_warnings"].clear()
            os.environ["BERYL_PER_REQUEST"] = "1"
            drifted_spec_mod = types.SimpleNamespace()
            hm._patch_speculative_eagle_worker(drifted_spec_mod)
            self.assertNotIn("speculative_eagle_worker", hm._STATE["patched_mods"])
            self.assertEqual(len(hm._STATE["drift_warnings"]), 1)
            self.assertEqual(hm._STATE["drift_warnings"][0]["tier"], "optional")

            # Valid mock EAGLEWorker.verify gets wrapped and truncates outputs when stage/bop active.
            class _MockEagleWorker:
                def verify(self):
                    return torch.tensor([[10, 99, 20, 21]], dtype=torch.int64)

            good_spec_mod = types.SimpleNamespace(EAGLEWorker=_MockEagleWorker)
            hm._patch_speculative_eagle_worker(good_spec_mod)
            self.assertIn("speculative_eagle_worker", hm._STATE["patched_mods"])
            hm._STATE["active_fb"] = types.SimpleNamespace(
                _beryl_req_in_think=[True],
                _beryl_think_end_id=99,
                _beryl_think_close_seq=None,
                _beryl_req_ids=["r_eagle"],
            )
            hm._STATE["sidecars"]["cpu"] = types.SimpleNamespace(
                is_stage_sensitive=True,
                has_bop=False,
                finish_request=lambda _r: None,
            )
            out = _MockEagleWorker().verify()
            self.assertEqual(out[0].tolist(), [10, 99, -1, -1])
            hm._finish_request("r_eagle")
            self.assertNotIn("r_eagle", hm._STATE["kmp_matched_by_req"])
        finally:
            hm._STATE["patched_mods"].clear()
            hm._STATE["patched_mods"].update(orig_patched)
            hm._STATE["drift_warnings"].clear()
            hm._STATE["drift_warnings"].extend(orig_warnings)
            hm._STATE["active_fb"] = orig_fb
            hm._STATE["sidecars"] = orig_scs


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

            # Verify TP=2 rank0_coeff authority sync preserves exact BGX3 cross-layer vote consensus!
            rt_r0 = BGARuntimeSidecar(p, device=device, per_request_gate=True)
            rt_r1 = BGARuntimeSidecar(p, device=device, per_request_gate=True)
            rt_r0.update_token_gate(gates, total_rows=3)
            rt_r1.update_token_gate(gates, total_rows=3)
            tp_buf: list[torch.Tensor | None] = [None]

            def tp_ar_r0(t: torch.Tensor, op: str = "sum") -> None:
                tp_buf[0] = t.clone()
                t.copy_(tp_buf[0])

            def tp_ar_r1(t: torch.Tensor, op: str = "sum") -> None:
                self.assertEqual(float(t.abs().max().item()), 0.0)
                assert tp_buf[0] is not None
                t.copy_(tp_buf[0])

            y0_r0, y0_r1 = y0_orig.clone(), y0_orig.clone()
            rt_r0.apply_site(y0_r0, site=0, tp_size=2, tp_rank=0, all_reduce_fn=tp_ar_r0)
            rt_r1.apply_site(y0_r1, site=0, tp_size=2, tp_rank=1, all_reduce_fn=tp_ar_r1)
            self.assertTrue(torch.equal(y0_r0.view(torch.int32), y0_r1.view(torch.int32)))
            self.assertTrue(torch.equal(y0_r0[1].view(torch.int32), y0_orig[1].view(torch.int32)))

            y1_r0, y1_r1 = y1_orig.clone(), y1_orig.clone()
            rt_r0.apply_site(y1_r0, site=1, tp_size=2, tp_rank=0, all_reduce_fn=tp_ar_r0)
            rt_r1.apply_site(y1_r1, site=1, tp_size=2, tp_rank=1, all_reduce_fn=tp_ar_r1)
            self.assertTrue(torch.equal(y1_r0.view(torch.int32), y1_r1.view(torch.int32)))
            self.assertTrue(torch.equal(y1_r0[1].view(torch.int32), y1_orig[1].view(torch.int32)))
            self.assertAlmostEqual(float(y1_r0[2, 0].item()), 0.0, places=5)

    def test_probe_only_and_continuous_batch_lowrank_runtime_0ulp(self) -> None:
        from beryl.bundle import save_bundle
        from beryl.lowrank import BRL_OP_LOWRANK_SILU, LowRankAdapter, LowRankRouteProbe, LowRankWriteBlock
        from beryl.probes import OverthinkConfig, OverthinkProbe, OverthinkProbeSpec
        from beryl_triton.sidecar import BGARuntimeSidecar

        n_layers, n_embd = 2, 32
        vecs = np.zeros((2, n_embd), dtype=np.float32)
        vecs[0, 0] = 1.0
        vecs[1, 0] = 1.0
        bop = OverthinkProbe(
            n_layers=n_layers,
            n_embd=n_embd,
            specs=[
                OverthinkProbeSpec(layer=0, half=0, mu=0.0, inv_sd=0.5),
                OverthinkProbeSpec(layer=1, half=0, mu=0.0, inv_sd=0.5),
            ],
            vecs=vecs,
            cfg=OverthinkConfig(
                ema_alpha=1.0, thresh=1.0, k_consec=2.0, min_think_toks=2.0,
                bias_init=2.5, bias_step=0.5, max_bias=5.0, decay_rate=1.0,
            ),
        )
        with tempfile.TemporaryDirectory() as td:
            p_probe_bga = save_bundle(Path(td) / "think_only.bga", bop=bop)
            rt = BGARuntimeSidecar(p_probe_bga, device="cpu")
            self.assertFalse(rt.has_residual)
            self.assertTrue(rt.has_bop)
            self.assertIsNone(rt.residual_digest)
            assert rt.bop is not None

            y = torch.zeros((2, n_embd), dtype=torch.float32)
            y[0, 0] = 2.0  # mean z-score = 0.5*2 + 0.5*2 = 2.0 > 1.0
            y[1, 0] = 0.2  # benign
            y[0, 5] = float("-0.0")
            y_ref = y.clone()

            rt.apply_site(y, site=0)
            rt.apply_site(y, site=2)
            # Read-only BOP probe leaves activations 0-ULP bitwise untouched!
            self.assertTrue(torch.equal(y.view(torch.int32), y_ref.view(torch.int32)))

            scores = rt.bop.last_scores()
            self.assertAlmostEqual(float(scores[0]), 2.0, places=5)
            self.assertAlmostEqual(float(scores[1]), 0.2, places=5)

            # Step 1 (< min_think=2) -> 0.0; Step 2 (streak=1) -> 0.0; Step 3 (streak=2) -> bias_init 2.5!
            self.assertEqual(rt.bop.step_request("r0", float(scores[0]), in_think=True), 0.0)
            self.assertEqual(rt.bop.step_request("r0", float(scores[0]), in_think=True), 0.0)
            b3 = rt.bop.step_request("r0", float(scores[0]), in_think=True)
            self.assertAlmostEqual(b3, 2.5, places=5)
            self.assertEqual(rt.bop.step_request("r0", float(scores[0]), in_think=False), 0.0)

            logits = torch.zeros((2, 16), dtype=torch.float32)
            logits_ref = logits.clone()
            rt.bop.apply_logit_bias(logits, [b3, 0.0], think_end_id=7)
            self.assertAlmostEqual(float(logits[0, 7].item()), 2.5, places=5)
            self.assertTrue(torch.equal(logits[1].view(torch.int32), logits_ref[1].view(torch.int32)))
            self.assertEqual(float(logits[0, 6].item()), 0.0)

            # Embedded BRL1 low-rank `.bga` executes continuously batched AutoRoute + boundary writes
            # inside BGARuntimeSidecar while preserving strict 0-ULP on disabled/benign/prefix rows!
            b_mat = np.zeros((2, n_embd), dtype=np.float32)
            b_mat[0, 0] = 1.0
            u_t = np.zeros((2, n_embd), dtype=np.float32)
            u_t[0, 1] = 0.5
            r_vec = np.zeros((1, n_embd), dtype=np.float32)
            r_vec[0, 0] = 1.0
            lr = LowRankAdapter(
                n_layers=n_layers,
                n_embd=n_embd,
                blocks=(
                    LowRankWriteBlock(
                        site=3,
                        rank=2,
                        op_kind=BRL_OP_LOWRANK_SILU,
                        B=b_mat,
                        b=np.zeros((2,), dtype=np.float32),
                        U_T=u_t,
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
            )
            p_lr_bga = save_bundle(Path(td) / "lowrank_only.bga", lowrank=lr)
            rt_lr = BGARuntimeSidecar(p_lr_bga, device="cpu", per_request_gate=True)
            self.assertTrue(rt_lr.has_lowrank)
            self.assertTrue(rt_lr.is_stage_sensitive)

            # Continuous batch of 4 prefill rows:
            # - row 0: req_pos prefix body (None, False) -> 0-ULP even with high activation
            # - row 1: req_pos boundary ("req_pos", True) -> score 3.0 > 1.0 -> latches ON & writes!
            # - row 2: req_neg boundary ("req_neg", True) -> score 0.2 <= 1.0 -> latches OFF & 0-ULP!
            # - row 3: gate=0 request (None, False) -> 0-ULP!
            rt_lr.configure_lowrank_batch(
                [None, "req_pos", "req_neg", None],
                [False, True, True, False],
                total_rows=4,
            )
            y_pre = torch.zeros((4, n_embd), dtype=torch.float32)
            y_pre[0, 0] = 3.0
            y_pre[1, 0] = 3.0
            y_pre[2, 0] = 0.2
            y_pre[3, 0] = 3.0
            y_pre[:, 4] = float("-0.0")
            y_pre_ref = y_pre.clone()

            rt_lr.apply_site(y_pre, site=0)  # AutoRoute probe site: 0-ULP read-only
            self.assertTrue(torch.equal(y_pre.view(torch.int32), y_pre_ref.view(torch.int32)))

            rt_lr.apply_site(y_pre, site=3)  # Low-rank write site
            for r_untouched in (0, 2, 3):
                self.assertTrue(
                    torch.equal(y_pre[r_untouched].view(torch.int32), y_pre_ref[r_untouched].view(torch.int32)),
                    f"prefill row {r_untouched} violated 0-ULP",
                )
            self.assertGreater(float(y_pre[1, 1].item()), 0.5)

            # Subsequent decode step: req_pos stays latched ON, req_neg stays latched OFF (0-ULP)!
            rt_lr.configure_lowrank_batch(["req_pos", "req_neg"], [False, False], total_rows=2)
            y_dec = torch.zeros((2, n_embd), dtype=torch.float32)
            y_dec[:, 0] = 2.0
            y_dec_ref = y_dec.clone()
            rt_lr.apply_site(y_dec, site=0)
            rt_lr.apply_site(y_dec, site=3)
            self.assertGreater(float(y_dec[0, 1].item()), 0.3)
            self.assertTrue(torch.equal(y_dec[1].view(torch.int32), y_dec_ref[1].view(torch.int32)))
            rt_lr.finish_request("req_pos")
            rt_lr.finish_request("req_neg")

            if torch.cuda.is_available():
                from beryl.lowrank import BRL_OP_ORTHO_ROT

                d_wide = 8704  # > 8192 to exercise 2-pass BLOCK_D=512 tiled Triton kernels!
                b_wide = np.zeros((2, d_wide), dtype=np.float32)
                b_wide[0, 0] = 1.0
                ut_wide = np.zeros((2, d_wide), dtype=np.float32)
                ut_wide[0, 1] = 0.5
                qt_wide = np.zeros((2, d_wide), dtype=np.float32)
                qt_wide[0, 0] = 1.0
                qt_wide[1, 1] = 1.0
                m_wide = np.array([[-0.2, -0.6], [0.6, -0.2]], dtype=np.float32)
                rv_wide = np.zeros((1, d_wide), dtype=np.float32)
                rv_wide[0, 0] = 1.0

                for op_k, kw in (
                    (BRL_OP_LOWRANK_SILU, {"B": b_wide, "b": np.zeros((2,), dtype=np.float32), "U_T": ut_wide}),
                    (BRL_OP_ORTHO_ROT, {"Q_T": qt_wide, "M": m_wide}),
                ):
                    lr_cuda = LowRankAdapter(
                        n_layers=2,
                        n_embd=d_wide,
                        blocks=(LowRankWriteBlock(site=3, rank=2, op_kind=op_k, **kw),),
                        route_probe=LowRankRouteProbe(
                            sites=(0,),
                            boundary_k=1,
                            thresh=1.0,
                            vecs=rv_wide,
                            mus=np.array([0.0], dtype=np.float32),
                            inv_sds=np.array([1.0], dtype=np.float32),
                        ),
                    )
                    p_cuda = save_bundle(Path(td) / f"lr_cuda_{op_k}.bga", lowrank=lr_cuda)
                    rt_cuda = BGARuntimeSidecar(p_cuda, device="cuda", per_request_gate=True)
                    rt_cuda.configure_lowrank_batch([None, "rp", "rn"], [False, True, True], total_rows=3)
                    yc = torch.zeros((3, d_wide), dtype=torch.bfloat16, device="cuda")
                    yc[0, 0] = 3.0
                    yc[1, 0] = 3.0
                    yc[2, 0] = 0.2
                    yc[:, 5] = float("-0.0")
                    yc_ref = yc.clone()
                    rt_cuda.apply_site(yc, site=0)
                    rt_cuda.apply_site(yc, site=3)
                    self.assertTrue(torch.equal(yc[0].view(torch.int16), yc_ref[0].view(torch.int16)))
                    self.assertTrue(torch.equal(yc[2].view(torch.int16), yc_ref[2].view(torch.int16)))
                    self.assertNotEqual(float(yc[1, 1].item()), 0.0)
                    # Active request with all-zero input (delta == 0) must ALSO preserve -0.0 (0-ULP zero-delta guard)!
                    rt_cuda.configure_lowrank_batch(["rp"], [False], total_rows=1)
                    yz = torch.zeros((1, d_wide), dtype=torch.bfloat16, device="cuda")
                    yz[0, 5] = float("-0.0")
                    yz_ref = yz.clone()
                    rt_cuda.apply_site(yz, site=3)
                    self.assertTrue(torch.equal(yz.view(torch.int16), yz_ref.view(torch.int16)))

    def test_gate_relu_disabled_parity_with_oracle(self) -> None:
        from beryl.format import BGA_FLAG_HAS_DET
        from beryl_triton.sidecar import BGARuntimeSidecar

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
        with tempfile.TemporaryDirectory() as td:
            p = save_bga(Path(td) / "no_relu.bga", sc_off)
            rt = BGARuntimeSidecar(p, device="cpu", per_request_gate=False)
            yt = torch.from_numpy(y_np.copy())
            rt.apply_site(yt, site=0)
            np.testing.assert_allclose(yt.numpy(), ref_np, atol=1e-5)
            self.assertTrue(torch.equal(yt[1].view(torch.int32), torch.from_numpy(y_np[1]).view(torch.int32)))

            # Non-contiguous 3D tensor view [T, B, D].transpose(0, 1) must update in-place cleanly.
            y_3d_base = torch.from_numpy(y_np.copy()).unsqueeze(1).expand(2, 2, n_embd).contiguous()
            y_nc = y_3d_base.transpose(0, 1)  # non-contiguous outer dims, stride(-1) == 1
            self.assertFalse(y_nc.is_contiguous())
            rt.apply_site(y_nc, site=0)
            np.testing.assert_allclose(y_nc[0].numpy(), ref_np, atol=1e-5)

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

    def test_lowrank_runtime_from_bga_and_boundary_invariants(self) -> None:
        from beryl.bundle import save_bundle
        from beryl.lowrank import (
            BRL_DTYPE_FP16,
            BRL_OP_ORTHO_ROT,
            LowRankAdapter,
            LowRankRouteProbe,
            LowRankWriteBlock,
            make_model_fingerprint,
        )
        from beryl_triton.lowrank import LowRankRuntime

        class _ToyAttn(torch.nn.Module):
            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return x.clone()

        class _ToyMLP(torch.nn.Module):
            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return x.clone()

        class _ToyLayer(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.self_attn = _ToyAttn()
                self.mlp = _ToyMLP()

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return self.mlp(self.self_attn(x))

        class _ToyModel(torch.nn.Module):
            def __init__(self, n_layers: int, n_embd: int) -> None:
                super().__init__()
                self.config = types.SimpleNamespace(hidden_size=n_embd)
                self.model = types.SimpleNamespace(layers=torch.nn.ModuleList([_ToyLayer() for _ in range(n_layers)]))

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                for layer in self.model.layers:
                    x = layer(x)
                return x

        n_layers, n_embd, rank = 2, 32, 4
        rng = np.random.default_rng(2026)
        q_col, _ = np.linalg.qr(rng.standard_normal((n_embd, rank)))
        k_raw = rng.standard_normal((rank, rank)) * 0.4
        skew = 0.5 * (k_raw - k_raw.T)
        eye = np.eye(rank)
        r_mat = np.linalg.solve(eye + skew, eye - skew)
        blk = LowRankWriteBlock(
            site=3,
            rank=rank,
            op_kind=BRL_OP_ORTHO_ROT,
            Q_T=q_col.T.astype(np.float32),
            M=(r_mat - eye).astype(np.float32),
        )
        rvec = np.zeros((1, n_embd), dtype=np.float32)
        rvec[0, 0] = 1.0
        rp = LowRankRouteProbe(
            sites=(0,),
            boundary_k=1,
            thresh=1.0,
            vecs=rvec,
            mus=np.array([0.0], dtype=np.float32),
            inv_sds=np.array([1.0], dtype=np.float32),
        )
        adapter = LowRankAdapter(
            n_layers=n_layers,
            n_embd=n_embd,
            blocks=(blk,),
            route_probe=rp,
            dtype_code=BRL_DTYPE_FP16,
            model_fingerprint=make_model_fingerprint("toy-4b", n_layers, n_embd),
        )

        with tempfile.TemporaryDirectory() as td:
            p = save_bundle(Path(td) / "toy_lowrank.bga", lowrank=adapter)
            rt = LowRankRuntime.from_bga(p)
            # Baked OP_ORTHO_ROT must refuse .train(True).
            with self.assertRaises(RuntimeError):
                rt.blocks["3"].train(True)

            model = _ToyModel(n_layers, n_embd)
            with self.assertRaises(ValueError):
                rt.attach(model, model_id="wrong-model")
            rt.attach(model, model_id="toy-4b")

            # 1. batch_size=2 fails closed.
            x_b2 = torch.zeros((2, 3, n_embd), dtype=torch.float32)
            with rt.request_scope(), rt.step_scope("prefill", is_prompt_boundary=True):
                with self.assertRaisesRegex(ValueError, "batch_size"):
                    model(x_b2)

            # 2. Single-token prefill (T=1) still routes properly.
            x_t1 = torch.zeros((1, 1, n_embd), dtype=torch.float32)
            x_t1[0, 0, 0] = 3.0
            with rt.request_scope():
                with rt.step_scope("prefill", is_prompt_boundary=True):
                    y_t1 = model(x_t1)
                self.assertTrue(rt._req_enabled)
                self.assertFalse(torch.equal(y_t1, x_t1))

            # 3. 2+2 chunked prefill matches 4-token full prefill bitwise, leaving [0..2] 0-ULP!
            x4 = torch.randn((1, 4, n_embd), dtype=torch.float32) * 0.1
            x4[0, 1, 0] = 3.0  # non-boundary spike must NEVER be written
            x4[0, 3, 0] = 3.0  # boundary triggers
            with rt.request_scope():
                with rt.step_scope("prefill", is_prompt_boundary=True):
                    y_full = model(x4)
            with rt.request_scope():
                with rt.step_scope("prefill", is_prompt_boundary=False):
                    y_c1 = model(x4[:, :2, :])
                with rt.step_scope("prefill", is_prompt_boundary=True):
                    y_c2 = model(x4[:, 2:, :])
            y_chunked = torch.cat([y_c1, y_c2], dim=1)
            self.assertTrue(torch.equal(y_full.view(torch.int32), y_chunked.view(torch.int32)))
            self.assertTrue(torch.equal(y_full[:, :3, :].view(torch.int32), x4[:, :3, :].view(torch.int32)))

            # 4. Forward outside request_scope fails closed (no cross-request leak).
            with self.assertRaisesRegex(RuntimeError, "request_scope"):
                model(x_t1)
            rt.detach()

    def test_train_lowrank_pipeline_orthorot_and_silu_end_to_end(self) -> None:
        cal_dir = str(Path(__file__).resolve().parents[3] / "calibration")
        if cal_dir not in sys.path:
            sys.path.insert(0, cal_dir)

        from beryl.bundle import save_bundle
        from beryl.cli import main as cli_main
        from beryl_triton.lowrank import LowRankRuntime
        from train_lowrank import build_train_sample, train_lowrank_adapter

        class _MiniAttn(torch.nn.Module):
            def __init__(self, d: int) -> None:
                super().__init__()
                self.proj = torch.nn.Linear(d, d, bias=False)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return self.proj(x)

        class _MiniMLP(torch.nn.Module):
            def __init__(self, d: int) -> None:
                super().__init__()
                self.fc = torch.nn.Linear(d, d, bias=False)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return torch.tanh(self.fc(x))

        class _MiniLayer(torch.nn.Module):
            def __init__(self, d: int) -> None:
                super().__init__()
                self.self_attn = _MiniAttn(d)
                self.mlp = _MiniMLP(d)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                x = x + self.self_attn(x)
                x = x + self.mlp(x)
                return x

        class _MiniCausalLM(torch.nn.Module):
            def __init__(self, vocab: int = 16, n_layers: int = 4, d: int = 32) -> None:
                super().__init__()
                self.config = types.SimpleNamespace(hidden_size=d, use_cache=True)
                self.embed = torch.nn.Embedding(vocab, d)
                self.model = types.SimpleNamespace(layers=torch.nn.ModuleList([_MiniLayer(d) for _ in range(n_layers)]))
                self.lm_head = torch.nn.Linear(d, vocab, bias=False)

            def forward(self, input_ids: torch.Tensor, labels: torch.Tensor | None = None):
                h = self.embed(input_ids)
                for layer in self.model.layers:
                    h = layer(h)
                logits = self.lm_head(h)
                loss = None
                if labels is not None:
                    loss = torch.nn.functional.cross_entropy(
                        logits[:, :-1, :].reshape(-1, logits.shape[-1]),
                        labels[:, 1:].reshape(-1),
                        ignore_index=-100,
                    )
                return types.SimpleNamespace(logits=logits, loss=loss)

        torch.manual_seed(7)
        model = _MiniCausalLM(vocab=16, n_layers=4, d=32)
        base_snapshot = {k: v.detach().clone() for k, v in model.state_dict().items()}

        # Positive prompts end in token 1..4; negative prompts end in token 11..14 so AutoRoute separates cleanly.
        pos_prompts = [[0, 1, 2], [0, 2, 3], [0, 3, 4], [0, 4, 1], [0, 1, 3], [0, 2, 4]]
        neg_prompts = [[9, 10, 11], [9, 11, 12], [9, 12, 13], [9, 13, 14], [9, 10, 12], [9, 11, 13]]
        samples = [build_train_sample(p, [5, 6]) for p in pos_prompts]

        # Causality violation must fail closed.
        with self.assertRaisesRegex(ValueError, "Causality"):
            train_lowrank_adapter(
                model,
                samples,
                pos_prompts=pos_prompts,
                neg_prompts=neg_prompts,
                write_sites=[5, 7],
                route_sites=[5],
                rank=4,
                op="orthorot",
                epochs=1,
            )

        with tempfile.TemporaryDirectory() as td:
            for op_name in ("orthorot", "silu"):
                adapter, summary = train_lowrank_adapter(
                    model,
                    samples,
                    pos_prompts=pos_prompts,
                    neg_prompts=neg_prompts,
                    model_id="mini-lm",
                    write_sites=[5, 7],
                    route_sites=[0, 2],
                    rank=4,
                    op=op_name,
                    dtype="fp16",
                    epochs=6,
                    lr=5e-2,
                    grad_accum=2,
                    lambda_delta=0.05,
                    seed=123,
                )
                self.assertLess(summary["ce_end"], summary["ce_start"])
                assert summary["route_stats"] is not None
                self.assertEqual(summary["route_stats"]["train_auroc"], 1.0)

                # Base model weights MUST remain bit-for-bit untouched after training!
                for k, orig_t in base_snapshot.items():
                    self.assertTrue(torch.equal(model.state_dict()[k], orig_t), f"base weight {k} mutated")

                out_bga = save_bundle(Path(td) / f"trained_{op_name}.bga", lowrank=adapter)
                self.assertEqual(cli_main(["verify", str(out_bga)]), 0)

                # Reload into LowRankRuntime: negative prompt stays 0-ULP stock, positive routes ON!
                pos_in = torch.tensor([pos_prompts[0]], dtype=torch.long)
                neg_in = torch.tensor([neg_prompts[0]], dtype=torch.long)
                with torch.no_grad():
                    stock_pos = model(pos_in).logits.clone()
                    stock_neg = model(neg_in).logits.clone()

                rt = LowRankRuntime.from_bga(out_bga)
                rt.attach(model, model_id="mini-lm")
                try:
                    with torch.no_grad():
                        with rt.request_scope():
                            with rt.step_scope("prefill", is_prompt_boundary=True):
                                out_neg = model(neg_in).logits
                            self.assertFalse(rt._req_enabled)
                        self.assertTrue(
                            torch.equal(out_neg.view(torch.int32), stock_neg.view(torch.int32)),
                            f"{op_name}: negative prompt violated 0-ULP parity",
                        )

                        with rt.request_scope():
                            with rt.step_scope("prefill", is_prompt_boundary=True):
                                out_pos = model(pos_in).logits
                            self.assertTrue(rt._req_enabled)
                        self.assertFalse(rt._req_enabled)  # request_scope clears latch on exit
                        # Prefix body positions [0..-2] remain strictly 0-ULP; boundary [-1] is adapted!
                        self.assertTrue(
                            torch.equal(out_pos[:, :-1, :].view(torch.int32), stock_pos[:, :-1, :].view(torch.int32)),
                            f"{op_name}: active prefix body [0..-2] violated 0-ULP parity",
                        )
                        self.assertFalse(torch.equal(out_pos[:, -1, :], stock_pos[:, -1, :]))
                finally:
                    rt.detach()

    def test_sglang_ffn_only_attach_retraction_latch_and_sparse_zero_ulp(self) -> None:
        from beryl.bundle import save_bundle
        from beryl.lowrank import BRL_OP_LOWRANK_SILU, LowRankAdapter, LowRankRouteProbe, LowRankWriteBlock
        from beryl_triton import sglang_hook as sh
        from beryl_triton.sidecar import BGARuntimeSidecar

        n_layers, n_embd = 2, 32
        b_mat = np.zeros((2, n_embd), dtype=np.float32)
        b_mat[0, 0] = 1.0
        u_t = np.zeros((2, n_embd), dtype=np.float32)
        u_t[0, 1] = 0.5  # ONLY coordinate 1 receives nonzero delta; coordinate 5 has delta == 0.0!
        r_vec = np.zeros((1, n_embd), dtype=np.float32)
        r_vec[0, 0] = 1.0
        lr_ffn_only = LowRankAdapter(
            n_layers=n_layers,
            n_embd=n_embd,
            blocks=(
                LowRankWriteBlock(
                    site=3,
                    rank=2,
                    op_kind=BRL_OP_LOWRANK_SILU,
                    B=b_mat,
                    b=np.zeros((2,), dtype=np.float32),
                    U_T=u_t,
                ),
            ),
            route_probe=LowRankRouteProbe(
                sites=(1,),  # FFN-only site 1 + FFN-only site 3 (zero attention sites active!)
                boundary_k=1,
                thresh=1.0,
                vecs=r_vec,
                mus=np.array([0.0], dtype=np.float32),
                inv_sds=np.array([1.0], dtype=np.float32),
            ),
        )

        class _Sub(torch.nn.Module):
            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return x

        class _GoodLayer(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.self_attn = _Sub()
                self.mlp = _Sub()

        class _BrokenLayer(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.self_attn = _Sub()  # missing .mlp!

        class _WrapModel(torch.nn.Module):
            def __init__(self, layers: list[torch.nn.Module]) -> None:
                super().__init__()
                self.model = types.SimpleNamespace(layers=torch.nn.ModuleList(layers))

        with tempfile.TemporaryDirectory() as td:
            p = save_bundle(Path(td) / "ffn_only.bga", lowrank=lr_ffn_only)
            sc = BGARuntimeSidecar(p, device="cpu", per_request_gate=True)

            # 1. FFN-only attach_generic_sglang_model attaches cleanly (no UnboundLocalError)
            # and fails closed if any active site's submodule is missing or DP-attention is enabled.
            good_m = _WrapModel([_GoodLayer(), _GoodLayer()])
            self.assertEqual(sh.attach_generic_sglang_model(good_m, sc), 2)

            bad_m = _WrapModel([_GoodLayer(), _BrokenLayer()])
            with self.assertRaisesRegex(RuntimeError, "site 3"):
                sh.attach_generic_sglang_model(bad_m, sc)

            dp_m = _WrapModel([_GoodLayer(), _GoodLayer()])
            with self.assertRaisesRegex(RuntimeError, "enable-dp-attention"):
                sh.attach_generic_sglang_model(
                    dp_m, sc, server_args=types.SimpleNamespace(enable_dp_attention=True)
                )

            # 2. Sparse delta == 0.0 coordinate preserves exact IEEE-754 -0.0 (0x80000000) even on an ACTIVE row!
            sc.configure_lowrank_batch(["req_retract"], [True], total_rows=1)
            y = torch.zeros((1, n_embd), dtype=torch.float32)
            y[0, 0] = 3.0
            y[0, 5] = float("-0.0")
            sc.apply_site(y, site=1)
            sc.apply_site(y, site=3)
            self.assertGreater(float(y[0, 1].item()), 0.3)
            self.assertEqual(int(y[0, 5].view(torch.uint32).item()), 0x80000000)

            # 3. KV retraction resets BOP1 without destroying the BRL1 AutoRoute slot latch!
            old_sidecars = dict(sh._STATE["sidecars"])
            sh._STATE["sidecars"]["cpu"] = sc
            try:
                sh._retract_request("req_retract")
                sc.configure_lowrank_batch(["req_retract"], [False], total_rows=1)
                y_after = torch.zeros((1, n_embd), dtype=torch.float32)
                y_after[0, 0] = 2.0
                sc.apply_site(y_after, site=3)
                self.assertGreater(float(y_after[0, 1].item()), 0.2)
                sh._finish_request("req_retract")
            finally:
                sh._STATE["sidecars"] = old_sidecars

    def test_sidecar_hot_reload_pointer_invariance_and_fail_closed(self) -> None:
        from beryl.bundle import save_bundle
        from beryl.format import BGA_MAX_AXES_V3
        from beryl.lowrank import BRL_OP_LOWRANK_SILU, LowRankAdapter, LowRankRouteProbe, LowRankWriteBlock
        from beryl.probes import OverthinkConfig, OverthinkProbe, OverthinkProbeSpec
        from beryl_triton.sidecar import BGARuntimeSidecar

        n_layers, n_embd = 2, 32

        def _make_bundle_parts(
            *,
            n_axes: int,
            w_site0: float,
            w_site1: float,
            bop_bias_init: float,
            bop_vec_scale: float,
            brl_u_val: float,
            brl_rank: int = 2,
            layers: int = n_layers,
        ):
            p4 = np.zeros((2 * layers, n_axes, 4), dtype=np.float32)
            dv = np.zeros((2 * layers, n_axes, n_embd), dtype=np.float32)
            dt = np.zeros((2 * layers, n_axes, n_embd), dtype=np.float32)
            dv[0, 0, 0] = dt[0, 0, 0] = 1.0
            p4[0, 0] = [w_site0, 0.0, 0.0, 0.5]
            if w_site1 != 0.0:
                dv[1, 0, 2] = dt[1, 0, 2] = 1.0
                p4[1, 0] = [w_site1, 0.0, 0.0, 0.5]
            sc = BGASidecar(
                version=3,
                n_layers=layers,
                n_embd=n_embd,
                params4=p4,
                dir_v=dv,
                det_v=dt,
                axis_modes=[AxisMode.LINEAR] * n_axes,
            )
            bop_v = np.zeros((1, n_embd), dtype=np.float32)
            bop_v[0, 0] = bop_vec_scale
            bop = OverthinkProbe(
                n_layers=layers,
                n_embd=n_embd,
                specs=[OverthinkProbeSpec(layer=0, half=0, mu=0.0, inv_sd=1.0)],
                vecs=bop_v,
                cfg=OverthinkConfig(
                    ema_alpha=1.0, thresh=0.5, k_consec=1.0, min_think_toks=1.0,
                    bias_init=bop_bias_init, bias_step=0.5, max_bias=10.0, decay_rate=1.0,
                ),
            )
            b_mat = np.zeros((brl_rank, n_embd), dtype=np.float32)
            b_mat[0, 5] = 1.0
            u_t = np.zeros((brl_rank, n_embd), dtype=np.float32)
            u_t[0, 3] = brl_u_val
            r_vec = np.zeros((1, n_embd), dtype=np.float32)
            r_vec[0, 5] = 1.0
            lr = LowRankAdapter(
                n_layers=layers,
                n_embd=n_embd,
                blocks=(
                    LowRankWriteBlock(
                        site=3,
                        rank=brl_rank,
                        op_kind=BRL_OP_LOWRANK_SILU,
                        B=b_mat,
                        b=np.zeros((brl_rank,), dtype=np.float32),
                        U_T=u_t,
                    ),
                ),
                route_probe=LowRankRouteProbe(
                    sites=(0,),
                    boundary_k=1,
                    thresh=0.5,
                    vecs=r_vec,
                    mus=np.array([0.0], dtype=np.float32),
                    inv_sds=np.array([1.0], dtype=np.float32),
                ),
            )
            return sc, bop, lr

        with tempfile.TemporaryDirectory() as td:
            bga_path = Path(td) / "hot_reload.bga"
            sc1, bop1, lr1 = _make_bundle_parts(
                n_axes=2, w_site0=0.5, w_site1=0.0, bop_bias_init=2.0, bop_vec_scale=1.0, brl_u_val=0.25
            )
            save_bundle(bga_path, sidecar=sc1, bop=bop1, lowrank=lr1)

            rt = BGARuntimeSidecar(bga_path, device="cpu", per_request_gate=False, hot_reload=True)
            assert rt.table is not None and rt.bop is not None and rt.lowrank is not None
            self.assertEqual(rt.active_sites, [True] * (2 * n_layers))
            self.assertEqual(rt.table.params4.shape, (2 * n_layers, BGA_MAX_AXES_V3, 4))
            self.assertEqual(rt.agg_accum_buf.shape[1], BGA_MAX_AXES_V3)
            self.assertEqual(rt.telemetry_buf.shape[1], BGA_MAX_AXES_V3 + 2)
            self.assertEqual(rt._coeff_scratch.shape[1], BGA_MAX_AXES_V3 * 2)

            # Snapshot every device tensor data_ptr() before reload.
            ptrs_before = {
                "params4": rt.table.params4.data_ptr(),
                "dir_v": rt.table.dir_v.data_ptr(),
                "det_v": rt.table.det_v.data_ptr() if rt.table.det_v is not None else 0,
                "agg_cfg": rt.table.agg_cfg.data_ptr(),
                "agg_accum_buf": rt.agg_accum_buf.data_ptr(),
                "telemetry_buf": rt.telemetry_buf.data_ptr(),
                "coeff_scratch": rt._coeff_scratch.data_ptr(),
                "state_buf": rt.state_buf.data_ptr(),
                "p4_s0": rt._p4_sites[0].data_ptr(),
                "p4_s1": rt._p4_sites[1].data_ptr(),
                "bop_scores": rt.bop._scores.data_ptr(),
                "bop_v0": rt.bop._probe_vecs[0].data_ptr(),
                "brl_B": rt.lowrank._write_blocks[3]["B"].data_ptr(),  # type: ignore[union-attr]
                "brl_b": rt.lowrank._write_blocks[3]["b"].data_ptr(),  # type: ignore[union-attr]
                "brl_UT": rt.lowrank._write_blocks[3]["U_T"].data_ptr(),  # type: ignore[union-attr]
                "brl_rv0": rt.lowrank._route_sites[0][0].data_ptr(),
            }

            # No change on disk -> immediate False.
            self.assertFalse(rt.maybe_reload())

            # Before reload: site 0 scales dim0 by (1 - 0.5) = 0.5; site 1 is inactive (0-ULP).
            y0 = torch.zeros((1, n_embd), dtype=torch.float32)
            y0[0, 0] = 2.0
            rt.apply_site(y0, site=0)
            self.assertAlmostEqual(float(y0[0, 0].item()), 1.0, places=5)
            y1_before = torch.zeros((1, n_embd), dtype=torch.float32)
            y1_before[0, 2] = 2.0
            rt.apply_site(y1_before, site=1)
            self.assertEqual(float(y1_before[0, 2].item()), 2.0)

            # Rewrite bundle with 4 axes, new site 0 weight 1.0, newly active site 1, updated BOP & BRL1!
            sc2, bop2, lr2 = _make_bundle_parts(
                n_axes=4, w_site0=1.0, w_site1=0.75, bop_bias_init=4.5, bop_vec_scale=2.0, brl_u_val=1.5
            )
            save_bundle(bga_path, sidecar=sc2, bop=bop2, lowrank=lr2)
            st = os.stat(bga_path)
            os.utime(bga_path, ns=(st.st_atime_ns, st.st_mtime_ns + 5_000_000_000))

            self.assertTrue(rt.maybe_reload())
            self.assertFalse(rt.maybe_reload())

            # Every single fixed-address device tensor pointer must be strictly invariant.
            ptrs_after = {
                "params4": rt.table.params4.data_ptr(),
                "dir_v": rt.table.dir_v.data_ptr(),
                "det_v": rt.table.det_v.data_ptr() if rt.table.det_v is not None else 0,
                "agg_cfg": rt.table.agg_cfg.data_ptr(),
                "agg_accum_buf": rt.agg_accum_buf.data_ptr(),
                "telemetry_buf": rt.telemetry_buf.data_ptr(),
                "coeff_scratch": rt._coeff_scratch.data_ptr(),
                "state_buf": rt.state_buf.data_ptr(),
                "p4_s0": rt._p4_sites[0].data_ptr(),
                "p4_s1": rt._p4_sites[1].data_ptr(),
                "bop_scores": rt.bop._scores.data_ptr(),
                "bop_v0": rt.bop._probe_vecs[0].data_ptr(),
                "brl_B": rt.lowrank._write_blocks[3]["B"].data_ptr(),  # type: ignore[union-attr]
                "brl_b": rt.lowrank._write_blocks[3]["b"].data_ptr(),  # type: ignore[union-attr]
                "brl_UT": rt.lowrank._write_blocks[3]["U_T"].data_ptr(),  # type: ignore[union-attr]
                "brl_rv0": rt.lowrank._route_sites[0][0].data_ptr(),
            }
            self.assertEqual(ptrs_before, ptrs_after)

            # Verify updated numerical behavior across BGA3, BOP1, and BRL1.
            self.assertEqual(rt.table.n_axes, 4)
            y0_new = torch.zeros((1, n_embd), dtype=torch.float32)
            y0_new[0, 0] = 2.0
            y0_new[0, 5] = 2.0
            rt.configure_lowrank_batch(["req_hr"], [True], total_rows=1)
            rt.apply_site(y0_new, site=0)
            self.assertAlmostEqual(float(y0_new[0, 0].item()), 0.0, places=5)
            self.assertAlmostEqual(float(rt.bop.last_scores(1)[0]), 4.0, places=5)
            self.assertAlmostEqual(rt.bop.step_request("req_hr", 4.0, in_think=True), 4.5, places=5)

            y1_after = torch.zeros((1, n_embd), dtype=torch.float32)
            y1_after[0, 2] = 2.0
            rt.apply_site(y1_after, site=1)
            self.assertAlmostEqual(float(y1_after[0, 2].item()), 0.5, places=5)

            y3 = torch.zeros((1, n_embd), dtype=torch.float32)
            y3[0, 5] = 2.0
            rt.apply_site(y3, site=3)
            self.assertGreater(float(y3[0, 3].item()), 2.0)

            # Fail-closed tests: corrupt file, geometry mismatch, BRL1 rank mismatch -> keep previous table.
            bga_path.write_bytes(b"BAD!" + b"\x00" * 40)
            st_c = os.stat(bga_path)
            os.utime(bga_path, ns=(st_c.st_atime_ns, st_c.st_mtime_ns + 10_000_000_000))
            self.assertFalse(rt.maybe_reload())
            self.assertEqual(rt.table.n_axes, 4)

            sc_bad_l, bop_bad_l, lr_bad_l = _make_bundle_parts(
                n_axes=2, w_site0=0.2, w_site1=0.0, bop_bias_init=1.0, bop_vec_scale=1.0, brl_u_val=0.1, layers=3
            )
            save_bundle(bga_path, sidecar=sc_bad_l, bop=bop_bad_l, lowrank=lr_bad_l)
            st_g = os.stat(bga_path)
            os.utime(bga_path, ns=(st_g.st_atime_ns, st_g.st_mtime_ns + 15_000_000_000))
            self.assertFalse(rt.maybe_reload())
            self.assertEqual(rt.table.n_axes, 4)

            sc_bad_r, bop_bad_r, lr_bad_r = _make_bundle_parts(
                n_axes=2, w_site0=0.2, w_site1=0.0, bop_bias_init=1.0, bop_vec_scale=1.0, brl_u_val=0.1, brl_rank=3
            )
            save_bundle(bga_path, sidecar=sc_bad_r, bop=bop_bad_r, lowrank=lr_bad_r)
            st_r = os.stat(bga_path)
            os.utime(bga_path, ns=(st_r.st_atime_ns, st_r.st_mtime_ns + 20_000_000_000))
            self.assertFalse(rt.maybe_reload())
            self.assertEqual(rt.table.n_axes, 4)
            self.assertAlmostEqual(rt.bop.cfg.bias_init, 4.5, places=5)

            # BOP1 probe site topology change MUST fail closed (never cfg-only returning True).
            bop_moved_site = OverthinkProbe(
                n_layers=n_layers,
                n_embd=n_embd,
                specs=[OverthinkProbeSpec(layer=1, half=0, mu=0.0, inv_sd=1.0)],
                vecs=bop2.vecs.copy(),
                cfg=OverthinkConfig(
                    ema_alpha=1.0, thresh=0.5, k_consec=1.0, min_think_toks=1.0,
                    bias_init=9.0, bias_step=0.5, max_bias=10.0, decay_rate=1.0,
                ),
            )
            save_bundle(bga_path, sidecar=sc2, bop=bop_moved_site, lowrank=lr2)
            st_t = os.stat(bga_path)
            os.utime(bga_path, ns=(st_t.st_atime_ns, st_t.st_mtime_ns + 25_000_000_000))
            self.assertFalse(rt.maybe_reload())
            self.assertAlmostEqual(rt.bop.cfg.bias_init, 4.5, places=5)

            # Mid-commit failure triggers full atomic rollback (weights, BOP, state_buf, bundle all restored).
            sc3, bop3, lr3 = _make_bundle_parts(
                n_axes=3, w_site0=0.25, w_site1=0.25, bop_bias_init=7.5, bop_vec_scale=3.0, brl_u_val=2.0
            )
            save_bundle(bga_path, sidecar=sc3, bop=bop3, lowrank=lr3)
            st_rb = os.stat(bga_path)
            os.utime(bga_path, ns=(st_rb.st_atime_ns, st_rb.st_mtime_ns + 30_000_000_000))
            orig_lr_update = rt.lowrank.update_inplace
            rt.lowrank.update_inplace = lambda _a: False  # type: ignore[method-assign]
            try:
                self.assertFalse(rt.maybe_reload())
            finally:
                rt.lowrank.update_inplace = orig_lr_update  # type: ignore[method-assign]
            # Verify complete rollback to sc2 / bop2 (w_site0=1.0, n_axes=4, bop.bias_init=4.5, ptrs unchanged).
            self.assertEqual(rt.table.n_axes, 4)
            self.assertAlmostEqual(float(rt.table.params4[0, 0, 0].item()), 1.0, places=5)
            self.assertAlmostEqual(rt.bop.cfg.bias_init, 4.5, places=5)
            self.assertEqual(rt.table.params4.data_ptr(), ptrs_before["params4"])

            # Residual-change drain boundary: when allow_residual_change=False, pure BOP1 tuning
            # (same residual_digest) succeeds immediately while residual change is deferred until drained!
            bop2_tuned = OverthinkProbe(
                n_layers=n_layers,
                n_embd=n_embd,
                specs=list(bop2.specs),
                vecs=bop2.vecs.copy(),
                cfg=OverthinkConfig(
                    ema_alpha=1.0, thresh=0.5, k_consec=1.0, min_think_toks=1.0,
                    bias_init=6.25, bias_step=0.5, max_bias=10.0, decay_rate=1.0,
                ),
            )
            save_bundle(bga_path, sidecar=sc2, bop=bop2_tuned, lowrank=lr2)
            st_bop_only = os.stat(bga_path)
            os.utime(bga_path, ns=(st_bop_only.st_atime_ns, st_bop_only.st_mtime_ns + 35_000_000_000))
            self.assertTrue(rt.maybe_reload(allow_residual_change=False))
            self.assertAlmostEqual(rt.bop.cfg.bias_init, 6.25, places=5)

            save_bundle(bga_path, sidecar=sc3, bop=bop3, lowrank=lr3)
            st_res = os.stat(bga_path)
            os.utime(bga_path, ns=(st_res.st_atime_ns, st_res.st_mtime_ns + 40_000_000_000))
            self.assertFalse(rt.maybe_reload(allow_residual_change=False))
            self.assertEqual(rt.table.n_axes, 4)  # still deferred
            self.assertTrue(rt.maybe_reload(allow_residual_change=True))
            self.assertEqual(rt.table.n_axes, 3)  # committed once drained!
            self.assertAlmostEqual(float(rt.table.params4[0, 0, 0].item()), 0.25, places=5)

    def test_attach_hf_model_generate_e2e_gemma_bga_bop_brl(self) -> None:
        from beryl.bundle import save_bundle
        from beryl.format import StageMask
        from beryl.lowrank import BRL_OP_LOWRANK_SILU, LowRankAdapter, LowRankRouteProbe, LowRankWriteBlock
        from beryl.probes import OverthinkConfig, OverthinkProbe, OverthinkProbeSpec
        from beryl_triton import attach_hf_model

        n_layers, n_embd, vocab = 2, 16, 12
        tok_think_start, tok_think_end = 8, 9

        class _FakeTok:
            unk_token_id = 0

            def convert_tokens_to_ids(self, tok: str) -> int:
                return {"<think>": tok_think_start, "</think>": tok_think_end}.get(tok, -1)

        class _Pass(torch.nn.Module):
            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return x.clone()

        class _GemmaSandwichLayer(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.self_attn = _Pass()
                self.post_attention_layernorm = _Pass()
                self.pre_feedforward_layernorm = _Pass()
                self.mlp = _Pass()
                self.post_feedforward_layernorm = _Pass()

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                h = self.post_attention_layernorm(self.self_attn(x))
                return self.post_feedforward_layernorm(self.mlp(self.pre_feedforward_layernorm(h)))

        class _FakeHFGemmaCausalLM(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.model = types.SimpleNamespace(
                    layers=torch.nn.ModuleList([_GemmaSandwichLayer() for _ in range(n_layers)])
                )
                self.dummy = torch.nn.Parameter(torch.zeros(1))
                self.step_outputs: list[torch.Tensor] = []

            def forward(self, input_ids: torch.Tensor, **kwargs):
                bsz, seq = input_ids.shape
                h = torch.zeros((bsz, seq, n_embd), dtype=torch.float32)
                # Row 0 has strong dim-0/dim-1/dim-2 signal; Row 1 stays benign.
                h[0, :, 0] = 3.0
                h[0, :, 1] = 3.0
                h[0, :, 2] = 3.0
                h[1, :, 0] = 0.1
                for lyr in self.model.layers:
                    h = lyr(h)
                self.step_outputs.append(h.detach().clone())
                logits = torch.zeros((bsz, seq, vocab), dtype=torch.float32)
                logits[:, :, 2] = 1.0  # default greedy next token = 2 unless BOP1 nudges tok_think_end (9)
                return types.SimpleNamespace(logits=logits)

            def generate(self, input_ids: torch.Tensor, max_new_tokens: int = 3, logits_processor=None, **kwargs):
                seq = input_ids.clone()
                # Prefill pass.
                out = self(seq)
                next_logits = out.logits[:, -1, :].clone()
                for proc in logits_processor or ():
                    next_logits = proc(seq, next_logits)
                nxt = next_logits.argmax(dim=-1, keepdim=True)
                seq = torch.cat([seq, nxt], dim=1)
                # Decode passes (T=1 KV-cached steps).
                for _ in range(max_new_tokens - 1):
                    out = self(nxt)
                    next_logits = out.logits[:, -1, :].clone()
                    for proc in logits_processor or ():
                        next_logits = proc(seq, next_logits)
                    nxt = next_logits.argmax(dim=-1, keepdim=True)
                    seq = torch.cat([seq, nxt], dim=1)
                return seq

        # Build 3-in-1 `.bga`:
        # - Axis 0 (site 0): THINK_ONLY on dim 1 (erases dim 1 only in IN_THINK)
        # - Axis 1 (site 0): ANSWER-only on dim 2 (erases dim 2 only in IN_ANSWER)
        # - BOP1 (site 0): triggers on dim 0 > 1.0 after min_think_toks=1 -> adds +5.0 bias to </think> (9)
        # - BRL1 (route site 0, write site 3): writes +0.8 on dim 4 when dim 0 > 1.0 at prompt boundary
        p4 = np.zeros((2 * n_layers, 2, 4), dtype=np.float32)
        dv = np.zeros((2 * n_layers, 2, n_embd), dtype=np.float32)
        dt = np.zeros((2 * n_layers, 2, n_embd), dtype=np.float32)
        dv[0, 0, 1] = dt[0, 0, 1] = 1.0
        p4[0, 0] = [1.0, 0.0, 0.0, 0.5]
        dv[0, 1, 2] = dt[0, 1, 2] = 1.0
        p4[0, 1] = [1.0, 0.0, 0.0, 0.5]
        sc = BGASidecar(
            version=3,
            n_layers=n_layers,
            n_embd=n_embd,
            params4=p4,
            dir_v=dv,
            det_v=dt,
            axis_modes=[AxisMode.LINEAR_THINK_ONLY, AxisMode.LINEAR],
            axis_stage_masks=[StageMask.THINK, StageMask.ANSWER],
        )
        bop_v = np.zeros((1, n_embd), dtype=np.float32)
        bop_v[0, 0] = 1.0
        bop = OverthinkProbe(
            n_layers=n_layers,
            n_embd=n_embd,
            specs=[OverthinkProbeSpec(layer=0, half=0, mu=0.0, inv_sd=1.0)],
            vecs=bop_v,
            cfg=OverthinkConfig(
                ema_alpha=1.0, thresh=1.0, k_consec=1.0, min_think_toks=1.0,
                bias_init=5.0, bias_step=0.5, max_bias=8.0, decay_rate=1.0,
            ),
        )
        b_mat = np.zeros((2, n_embd), dtype=np.float32)
        b_mat[0, 0] = 1.0
        u_t = np.zeros((2, n_embd), dtype=np.float32)
        u_t[0, 4] = 0.8
        r_vec = np.zeros((1, n_embd), dtype=np.float32)
        r_vec[0, 0] = 1.0
        lr = LowRankAdapter(
            n_layers=n_layers,
            n_embd=n_embd,
            blocks=(
                LowRankWriteBlock(
                    site=3, rank=2, op_kind=BRL_OP_LOWRANK_SILU,
                    B=b_mat, b=np.zeros((2,), dtype=np.float32), U_T=u_t,
                ),
            ),
            route_probe=LowRankRouteProbe(
                sites=(0,), boundary_k=1, thresh=1.0, vecs=r_vec,
                mus=np.array([0.0], dtype=np.float32), inv_sds=np.array([1.0], dtype=np.float32),
            ),
        )

        with tempfile.TemporaryDirectory() as td:
            p = save_bundle(Path(td) / "hf_3in1.bga", sidecar=sc, bop=bop, lowrank=lr)
            model = _FakeHFGemmaCausalLM()
            orig_gen_bound = model.generate
            handle = attach_hf_model(model, p, tokenizer=_FakeTok(), prefill_tail_tokens=1)
            self.assertEqual(handle.attached_sites, 2)  # site 0 + site 3

            # Batch of 2: row 0 ends with <think> (8); row 1 is normal prompt without <think>.
            prompt = torch.tensor([[1, 2, tok_think_start], [1, 2, 3]], dtype=torch.long)
            gen_ids = model.generate(prompt, max_new_tokens=3)

            # Row 0: BOP1 nudged </think> (9) at step 0, then switches out of think -> token 2 afterwards.
            self.assertEqual(int(gen_ids[0, 3].item()), tok_think_end)
            self.assertEqual(int(gen_ids[0, 4].item()), 2)
            # Row 1: never in_think -> stays greedy token 2 throughout.
            self.assertEqual(gen_ids[1, 3:].tolist(), [2, 2, 2])

            # Prefill step_outputs[0]:
            # - row 0 pos 0..1 (IN_PREFILL): dim1=3, dim2=3, dim4=0 (BRL1 skips prefix body)
            # - row 0 pos 2 (tail_k=1 inside <think> -> IN_THINK): dim1 erased -> 0, dim2=3, dim4 > 0 (BRL1 boundary!)
            h_pre = model.step_outputs[0]
            self.assertEqual(float(h_pre[0, 0, 1].item()), 3.0)
            self.assertEqual(float(h_pre[0, 0, 4].item()), 0.0)
            self.assertAlmostEqual(float(h_pre[0, 2, 1].item()), 0.0, places=5)
            self.assertEqual(float(h_pre[0, 2, 2].item()), 3.0)
            self.assertGreater(float(h_pre[0, 2, 4].item()), 0.5)
            # Row 1 (benign): BRL1 latched OFF -> dim 4 == 0.0 everywhere.
            self.assertEqual(float(h_pre[1, 2, 4].item()), 0.0)

            # Decode step 1 fed token </think> (9) for row 0 -> switches to IN_ANSWER -> dim2 erased, dim1 stays 3!
            h_dec1 = model.step_outputs[1]
            self.assertEqual(float(h_dec1[0, 0, 1].item()), 3.0)
            self.assertAlmostEqual(float(h_dec1[0, 0, 2].item()), 0.0, places=5)
            self.assertGreater(float(h_dec1[0, 0, 4].item()), 0.5)

            # Cleanup invariant: BOP1 trackers and BRL1 request slots are completely empty after generate().
            assert handle.sidecar.bop is not None and handle.sidecar.lowrank is not None
            self.assertEqual(len(handle.sidecar.bop._trackers), 0)
            self.assertEqual(len(handle.sidecar.lowrank._req_to_slot), 0)

            # Detach cleanly restores model.generate and removes all hooks.
            handle.detach()
            self.assertEqual(model.generate, orig_gen_bound)
            model.step_outputs.clear()
            gen_after = model.generate(prompt, max_new_tokens=2)
            self.assertEqual(gen_after[0, 3:].tolist(), [2, 2])
            self.assertEqual(float(model.step_outputs[0][0, 2, 1].item()), 3.0)
            self.assertEqual(float(model.step_outputs[0][0, 2, 4].item()), 0.0)

    def test_lowrank_runtime_attach_gemma_sandwich_and_multimodal_layout(self) -> None:
        from beryl.bundle import save_bundle
        from beryl.lowrank import (
            BRL_DTYPE_FP16,
            BRL_OP_LOWRANK_SILU,
            LowRankAdapter,
            LowRankRouteProbe,
            LowRankWriteBlock,
            make_model_fingerprint,
        )
        from beryl_triton.lowrank import LowRankRuntime

        n_layers, n_embd, rank = 2, 16, 2
        b_mat = np.zeros((rank, n_embd), dtype=np.float32)
        b_mat[0, 0] = 1.0
        u_t = np.zeros((rank, n_embd), dtype=np.float32)
        u_t[0, 2] = 0.5
        r_vec = np.zeros((1, n_embd), dtype=np.float32)
        r_vec[0, 0] = 1.0
        adapter = LowRankAdapter(
            n_layers=n_layers,
            n_embd=n_embd,
            blocks=(
                LowRankWriteBlock(
                    site=3, rank=rank, op_kind=BRL_OP_LOWRANK_SILU,
                    B=b_mat, b=np.zeros((rank,), dtype=np.float32), U_T=u_t,
                ),
            ),
            route_probe=LowRankRouteProbe(
                sites=(0,), boundary_k=1, thresh=1.0, vecs=r_vec,
                mus=np.array([0.0], dtype=np.float32), inv_sds=np.array([1.0], dtype=np.float32),
            ),
            dtype_code=BRL_DTYPE_FP16,
            model_fingerprint=make_model_fingerprint("gemma3-vl", n_layers, n_embd),
        )

        class _Pass(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.called = 0

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                self.called += 1
                return x.clone()

        class _SandwichLayer(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.self_attn = _Pass()
                self.post_attention_layernorm = _Pass()
                self.pre_feedforward_layernorm = _Pass()
                self.mlp = _Pass()
                self.post_feedforward_layernorm = _Pass()

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                x = self.post_attention_layernorm(self.self_attn(x))
                return self.post_feedforward_layernorm(self.mlp(self.pre_feedforward_layernorm(x)))

        class _MultimodalGemma3(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.config = types.SimpleNamespace(text_config=types.SimpleNamespace(hidden_size=n_embd))
                self.language_model = types.SimpleNamespace(
                    layers=torch.nn.ModuleList([_SandwichLayer() for _ in range(n_layers)])
                )

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                for lyr in self.language_model.layers:
                    x = lyr(x)
                return x

        with tempfile.TemporaryDirectory() as td:
            p = save_bundle(Path(td) / "gemma3_lr.bga", lowrank=adapter)
            rt = LowRankRuntime.from_bga(p)
            mm_model = _MultimodalGemma3()
            rt.attach(mm_model, model_id="gemma3-vl")

            # Verify hooks landed on post_attention_layernorm (site 0) & post_feedforward_layernorm (site 3).
            self.assertEqual(len(mm_model.language_model.layers[0].post_attention_layernorm._forward_hooks), 1)
            self.assertEqual(len(mm_model.language_model.layers[0].self_attn._forward_hooks), 0)
            self.assertEqual(len(mm_model.language_model.layers[1].post_feedforward_layernorm._forward_hooks), 1)
            self.assertEqual(len(mm_model.language_model.layers[1].mlp._forward_hooks), 0)

            x = torch.zeros((1, 2, n_embd), dtype=torch.float32)
            x[0, 1, 0] = 3.0
            with rt.request_scope():
                with rt.step_scope("prefill", is_prompt_boundary=True):
                    out = mm_model(x)
                self.assertTrue(rt._req_enabled)
            self.assertEqual(float(out[0, 0, 2].item()), 0.0)
            self.assertGreater(float(out[0, 1, 2].item()), 0.5)
            rt.detach()

    def test_hf_runtime_lifecycle_guards_gate_cache_beam_reentry_encoder_decoder(self) -> None:
        from beryl.bundle import save_bundle
        from beryl.format import StageMask
        from beryl.lowrank import BRL_DTYPE_FP16, BRL_OP_LOWRANK_SILU, LowRankAdapter, LowRankWriteBlock, make_model_fingerprint
        from beryl.probes import OverthinkConfig, OverthinkProbe, OverthinkProbeSpec
        from beryl_triton import LowRankRuntime, attach_hf_model

        n_layers, n_embd, vocab = 2, 16, 12
        tok_start, tok_end = 8, 9

        class _FakeTok:
            unk_token_id = 0

            def convert_tokens_to_ids(self, tok: str) -> int:
                return {"<think>": tok_start, "</think>": tok_end}.get(tok, -1)

        class _Pass(torch.nn.Module):
            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return x.clone()

        class _Layer(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.self_attn = _Pass()
                self.mlp = _Pass()

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return self.mlp(self.self_attn(x))

        class _FlexHFModel(torch.nn.Module):
            def __init__(self, *, with_reorder: bool = False) -> None:
                super().__init__()
                self.model = types.SimpleNamespace(layers=torch.nn.ModuleList([_Layer() for _ in range(n_layers)]))
                self.dummy = torch.nn.Parameter(torch.zeros(1))
                self.recorded_h: list[torch.Tensor] = []
                if with_reorder:
                    self._reorder_cache = lambda past, beam_idx: past  # type: ignore[method-assign]

            def forward(self, input_ids: torch.Tensor, past_key_values=None, **kwargs):
                bsz, seq = input_ids.shape
                h = torch.zeros((bsz, seq, n_embd), dtype=torch.float32)
                h[:, :, 0] = 3.0
                h[:, :, 1] = 3.0
                for lyr in self.model.layers:
                    h = lyr(h)
                self.recorded_h.append(h.detach().clone())
                logits = torch.zeros((bsz, seq, vocab), dtype=torch.float32)
                logits[:, :, 2] = 1.0
                return types.SimpleNamespace(logits=logits)

            def generate(self, input_ids: torch.Tensor, **kwargs):
                mode = kwargs.get("test_mode", "simple")
                if mode == "reenter":
                    return self.generate(input_ids, test_mode="simple")
                if mode == "cached_prefix":
                    # Simulates pre-warmed KV cache covering prefix [1, <think>, 2] (past_len=3)
                    # followed by uncached boundary token [3], then cached multi-token verification [4, </think>, 5].
                    pkv1 = ((torch.zeros((1, 2, 3, 4)), torch.zeros((1, 2, 3, 4))),)
                    self(input_ids[:, -1:], past_key_values=pkv1)
                    pkv2 = ((torch.zeros((1, 2, 4, 4)), torch.zeros((1, 2, 4, 4))),)
                    self(torch.tensor([[4, tok_end, 5]], dtype=torch.long), past_key_values=pkv2)
                    return input_ids
                if mode == "beam_reorder":
                    # Prefill 2 beams: beam 0 in <think> (8), beam 1 in answer (2), then swap via _reorder_cache([1, 0]).
                    self(input_ids)
                    lp = kwargs.get("logits_processor") or ()
                    logits = torch.zeros((2, vocab), dtype=torch.float32)
                    for p in lp:
                        logits = p(input_ids, logits)
                    self._reorder_cache("past", torch.tensor([1, 0], dtype=torch.long))
                    self(torch.tensor([[2], [2]], dtype=torch.long))
                    return input_ids
                self(input_ids)
                return input_ids

        with tempfile.TemporaryDirectory() as td:
            # (a) StageMask.ALL + per_request_gate=False: `generate(beryl_gate=0)` MUST be strict 0-ULP!
            p_all = Path(td) / "all_stage.bga"
            p4_all = np.zeros((2 * n_layers, 1, 4), dtype=np.float32)
            dv_all = np.zeros((2 * n_layers, 1, n_embd), dtype=np.float32)
            dv_all[0, 0, 0] = 1.0
            p4_all[0, 0] = [1.0, 0.0, 0.0, 0.5]
            save_bga(
                p_all,
                BGASidecar(
                    version=3, n_layers=n_layers, n_embd=n_embd,
                    params4=p4_all, dir_v=dv_all, det_v=dv_all,
                    axis_modes=[AxisMode.LINEAR], axis_stage_masks=[StageMask.ALL],
                ),
            )
            m_gate = _FlexHFModel()
            h_gate = attach_hf_model(m_gate, p_all, per_request_gate=False)
            m_gate.generate(torch.tensor([[1, 2]], dtype=torch.long), beryl_gate=0)
            self.assertEqual(float(m_gate.recorded_h[-1][0, 0, 0].item()), 3.0)  # strict 0-ULP!
            m_gate.generate(torch.tensor([[1, 2]], dtype=torch.long))
            self.assertAlmostEqual(float(m_gate.recorded_h[-1][0, 0, 0].item()), 0.0, places=5)
            # (d) Re-entrant generate() MUST fail closed with RuntimeError!
            with self.assertRaisesRegex(RuntimeError, "re-entrant"):
                m_gate.generate(torch.tensor([[1, 2]], dtype=torch.long), test_mode="reenter")
            h_gate.detach()

            # (b) & (c): Stage-gated THINK_ONLY + BOP1 bundle for cached prefix, verification, and beam search.
            p_th = Path(td) / "think_bop.bga"
            p4_th = np.zeros((2 * n_layers, 1, 4), dtype=np.float32)
            dv_th = np.zeros((2 * n_layers, 1, n_embd), dtype=np.float32)
            dv_th[0, 0, 1] = 1.0
            p4_th[0, 0] = [1.0, 0.0, 0.0, 0.5]
            sc_th = BGASidecar(
                version=3, n_layers=n_layers, n_embd=n_embd,
                params4=p4_th, dir_v=dv_th, det_v=dv_th,
                axis_modes=[AxisMode.LINEAR_THINK_ONLY], axis_stage_masks=[StageMask.THINK],
            )
            bop_th = OverthinkProbe(
                n_layers=n_layers, n_embd=n_embd,
                specs=[OverthinkProbeSpec(layer=0, half=0, mu=0.0, inv_sd=1.0)],
                vecs=np.eye(1, n_embd, dtype=np.float32),
                cfg=OverthinkConfig(
                    ema_alpha=1.0, thresh=1.0, k_consec=1.0, min_think_toks=1.0,
                    bias_init=4.0, bias_step=0.5, max_bias=8.0, decay_rate=1.0,
                ),
            )
            save_bundle(p_th, sidecar=sc_th, bop=bop_th)

            # (b) Cached prefix preserves `<think>` + cached multi-token verification transitions on `</think>`!
            m_cache = _FlexHFModel()
            h_cache = attach_hf_model(m_cache, p_th, tokenizer=_FakeTok(), prefill_tail_tokens=1)
            full_prompt = torch.tensor([[1, tok_start, 2, 3]], dtype=torch.long)
            m_cache.generate(full_prompt, test_mode="cached_prefix")
            # Step 0 (uncached boundary token [3] at global pos 3 with tail_k=1): inside <think> -> dim 1 erased!
            self.assertAlmostEqual(float(m_cache.recorded_h[0][0, 0, 1].item()), 0.0, places=5)
            # Step 1 (cached verify [4, </think>, 5]): pos 0 (tok 4) stays IN_THINK -> erased;
            # pos 1 (</think>) & pos 2 (tok 5) switch to IN_ANSWER -> dim 1 untouched (3.0)!
            self.assertAlmostEqual(float(m_cache.recorded_h[1][0, 0, 1].item()), 0.0, places=5)
            self.assertEqual(float(m_cache.recorded_h[1][0, 1, 1].item()), 3.0)
            self.assertEqual(float(m_cache.recorded_h[1][0, 2, 1].item()), 3.0)
            h_cache.detach()

            # (c1) Beam search without `_reorder_cache` MUST fail closed with NotImplementedError!
            m_no_reorder = _FlexHFModel(with_reorder=False)
            h_nr = attach_hf_model(m_no_reorder, p_th, tokenizer=_FakeTok())
            with self.assertRaises(NotImplementedError):
                m_no_reorder.generate(torch.tensor([[1, tok_start]], dtype=torch.long), num_beams=2)
            h_nr.detach()

            # (c2) Beam search WITH `_reorder_cache` swaps beam 0 (IN_THINK) and beam 1 (IN_ANSWER) cleanly!
            m_beam = _FlexHFModel(with_reorder=True)
            h_beam = attach_hf_model(m_beam, p_th, tokenizer=_FakeTok(), prefill_tail_tokens=1)
            beam_in = torch.tensor([[1, tok_start], [1, 2]], dtype=torch.long)
            m_beam.generate(beam_in, num_beams=2, test_mode="beam_reorder")
            # After `_reorder_cache([1, 0])`, beam 0 is now IN_ANSWER (dim 1 = 3.0) and beam 1 is IN_THINK (dim 1 = 0.0)!
            self.assertEqual(float(m_beam.recorded_h[1][0, 0, 1].item()), 3.0)
            self.assertAlmostEqual(float(m_beam.recorded_h[1][1, 0, 1].item()), 0.0, places=5)
            h_beam.detach()

            # (e) Encoder-decoder models and vision-encoder-only ModuleLists MUST fail closed!
            class _EncDecModel(torch.nn.Module):
                def __init__(self) -> None:
                    super().__init__()
                    self.config = types.SimpleNamespace(is_encoder_decoder=True, hidden_size=n_embd)
                    self.encoder = types.SimpleNamespace(layers=torch.nn.ModuleList([_Layer(), _Layer()]))
                    self.decoder = types.SimpleNamespace(layers=torch.nn.ModuleList([_Layer(), _Layer()]))

            class _VisionOnlyModel(torch.nn.Module):
                def __init__(self) -> None:
                    super().__init__()
                    self.vision_tower = torch.nn.Module()
                    self.vision_tower.encoder = torch.nn.Module()
                    self.vision_tower.encoder.layers = torch.nn.ModuleList([_Layer(), _Layer()])

            with self.assertRaisesRegex(ValueError, "Encoder-decoder"):
                attach_hf_model(_EncDecModel(), p_all)
            with self.assertRaisesRegex(ValueError, "Could not discover decoder layers"):
                attach_hf_model(_VisionOnlyModel(), p_all)

            lr_enc = LowRankAdapter(
                n_layers=n_layers, n_embd=n_embd,
                blocks=(
                    LowRankWriteBlock(
                        site=3, rank=2, op_kind=BRL_OP_LOWRANK_SILU,
                        B=np.zeros((2, n_embd), dtype=np.float32),
                        b=np.zeros((2,), dtype=np.float32),
                        U_T=np.zeros((2, n_embd), dtype=np.float32),
                    ),
                ),
                dtype_code=BRL_DTYPE_FP16,
                model_fingerprint=make_model_fingerprint("encdec", n_layers, n_embd),
            )
            p_lr = save_bundle(Path(td) / "encdec_lr.bga", lowrank=lr_enc)
            rt_lr = LowRankRuntime.from_bga(p_lr)
            with self.assertRaisesRegex(ValueError, "Encoder-decoder"):
                rt_lr.attach(_EncDecModel(), model_id="encdec")

    def test_bop_apply_logit_bias_inference_mode_tensor(self) -> None:
        """Inference-mode logits returned outside torch.inference_mode() must update cleanly in-place."""
        from beryl_triton.bop_sidecar import OverthinkRuntimeSidecar

        with torch.inference_mode():
            inf_logits = torch.zeros((2, 8), dtype=torch.float32)
            inf_scalar = torch.zeros((1, 8), dtype=torch.float32)

        self.assertTrue(inf_logits.is_inference())
        out = OverthinkRuntimeSidecar.apply_logit_bias(inf_logits, [0.0, 5.5], think_end_id=3)
        self.assertIs(out, inf_logits)
        self.assertEqual(float(inf_logits[0, 3].item()), 0.0)
        self.assertAlmostEqual(float(inf_logits[1, 3].item()), 5.5, places=5)

        out_s = OverthinkRuntimeSidecar.apply_logit_bias(inf_scalar, 4.25, think_end_id=6)
        self.assertIs(out_s, inf_scalar)
        self.assertAlmostEqual(float(inf_scalar[0, 6].item()), 4.25, places=5)


if __name__ == "__main__":
    unittest.main()
