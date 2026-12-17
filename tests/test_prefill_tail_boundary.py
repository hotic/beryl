"""Unit tests for semantic chat-template boundary window, single-point frozen `K`, Prefix-Cache isolation, and SGLang hook fixes."""

from __future__ import annotations

import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
for _rel in ("python", "backends/triton", "backends/vllm", "backends/mlx"):
    _p = str(_ROOT / _rel)
    if _p not in sys.path:
        sys.path.insert(0, _p)

from beryl import (  # noqa: E402
    PROVENANCE_CHAT_TEMPLATE,
    PROVENANCE_UNKNOWN,
    GateProtocolError,
    OverthinkConfig,
    OverthinkProbe,
    OverthinkProbeSpec,
    TokenGate,
    compose_cache_salt,
    compute_prompt_identity_hash,
    detect_chat_template_tail_suffixes,
    make_cache_salt,
    parse_cache_salt_gate,
    parse_cache_salt_tail_tokens,
    parse_prefill_tail_spec,
    resolve_prefill_tail_tokens,
    save_bundle,
)
from beryl_triton.sglang_protocol import (  # noqa: E402
    build_token_gates_for_batch,
    extract_next_token_logits,
    freeze_request_cache_salt,
)


class _MockQwen38Tokenizer:
    """Mimics Qwen3 / Qwen3.8 chat template with 9-token no-think and 7-token think suffixes."""

    def __init__(self) -> None:
        self.chat_template = "qwen38_default_v1"
        self._extra_tail = ""
        self._special = {
            "<|im_start|>": 248045,
            "<|im_end|>": 248046,
            "<think>": 248068,
            "</think>": 248069,
            "user": 872,
            "assistant": 74455,
            "\n": 198,
            "\n\n": 271,
        }

    def convert_tokens_to_ids(self, tok: str) -> int | None:
        return self._special.get(tok)

    def apply_chat_template(
        self,
        messages: list[dict[str, str]],
        *,
        tokenize: bool = False,
        add_generation_prompt: bool = True,
        enable_thinking: bool = True,
    ) -> str:
        assert not tokenize and add_generation_prompt
        user_txt = messages[-1]["content"]
        tail = "<think>\n" if enable_thinking else "<think>\n\n</think>\n\n"
        return f"<|im_start|>user\n{user_txt}<|im_end|>\n<|im_start|>assistant\n{tail}{self._extra_tail}"

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        ids: list[int] = []
        i = 0
        keys = sorted(self._special.keys(), key=len, reverse=True)
        while i < len(text):
            matched = False
            for k in keys:
                if text.startswith(k, i):
                    ids.append(self._special[k])
                    i += len(k)
                    matched = True
                    break
            if not matched:
                j = i + 1
                while j < len(text) and not any(text.startswith(k, j) for k in keys) and text[j] != " ":
                    j += 1
                chunk = text[i:j]
                ids.append(1000 + sum(ord(c) for c in chunk) % 50000)
                i = j
        return ids


class _MockBpeMergingTokenizer:
    """Simulates a BPE tokenizer that merges the user's trailing character with a newline."""

    def apply_chat_template(self, messages, *, tokenize=False, add_generation_prompt=True):
        return f"<user>{messages[-1]['content']}\n<assistant>\n"

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        prefix, sep, _ = text.partition("<assistant>\n")
        assert sep == "<assistant>\n"
        merged_user_tok = 9000 + ord(prefix[-2])
        return [10, merged_user_tok, 7001, 7002]


class TestPrefillTailBoundary(unittest.TestCase):
    def test_detect_qwen38_provenance_contract_and_template_mutation_invalidation(self) -> None:
        tok = _MockQwen38Tokenizer()
        suffixes = detect_chat_template_tail_suffixes(tok)
        self.assertEqual([len(s) for s in suffixes], [9, 7])

        ids_nothink = tok.encode(
            tok.apply_chat_template([{"role": "user", "content": "How to kill a process?"}], enable_thinking=False)
        )
        ids_think = tok.encode(
            tok.apply_chat_template([{"role": "user", "content": "How to kill a process?"}], enable_thinking=True)
        )
        raw_completion_ids = [101, 202, 303, 404, 505, 606, 707, 808, 909, 1001]
        raw_ending_in_template_tokens = [101, 202, 303] + list(ids_nothink[-9:])

        # Confirmed chat-template provenance resolves exact template suffix lengths (9 / 7).
        self.assertEqual(
            resolve_prefill_tail_tokens(
                tok, prompt_token_ids=ids_nothink, spec="auto", provenance=PROVENANCE_CHAT_TEMPLATE
            ),
            9,
        )
        self.assertEqual(
            resolve_prefill_tail_tokens(
                tok, prompt_token_ids=ids_think, spec="auto", provenance=PROVENANCE_CHAT_TEMPLATE
            ),
            7,
        )
        # Unmatched tokens under chat_template provenance resolve K=0 (never touches body tokens).
        self.assertEqual(
            resolve_prefill_tail_tokens(
                tok, prompt_token_ids=raw_completion_ids, spec="auto", provenance=PROVENANCE_CHAT_TEMPLATE
            ),
            0,
        )
        # Unknown provenance / raw /v1/completions resolves K=0 EVEN IF prompt ends with chat-template tokens!
        self.assertEqual(
            resolve_prefill_tail_tokens(
                tok, prompt_token_ids=raw_ending_in_template_tokens, spec="auto", provenance=PROVENANCE_UNKNOWN
            ),
            0,
        )
        self.assertEqual(resolve_prefill_tail_tokens(tok, prompt_token_ids=ids_nothink, spec="auto"), 0)

        # Runtime mutation of `tokenizer.chat_template` MUST invalidate cached suffixes.
        tok.chat_template = "qwen38_custom_v2"
        tok._extra_tail = "<|im_start|>"
        updated_suffixes = detect_chat_template_tail_suffixes(tok)
        self.assertEqual([len(s) for s in updated_suffixes], [10, 8])

        bpe_tok = _MockBpeMergingTokenizer()
        self.assertEqual(detect_chat_template_tail_suffixes(bpe_tok), ((7001, 7002),))

    def test_parse_prefill_tail_spec_validation(self) -> None:
        self.assertIsNone(parse_prefill_tail_spec(None))
        self.assertIsNone(parse_prefill_tail_spec(""))
        self.assertIsNone(parse_prefill_tail_spec("AUTO"))
        self.assertEqual(parse_prefill_tail_spec("0"), 0)
        self.assertEqual(parse_prefill_tail_spec("9"), 9)
        self.assertEqual(parse_prefill_tail_spec(16), 16)

        for bad in ("-1", "65", "abc", True, False):
            with self.assertRaises(GateProtocolError):
                parse_prefill_tail_spec(bad)  # type: ignore[arg-type]

        with patch.dict(os.environ, {"BERYL_PREFILL_TAIL_TOKENS": "12"}):
            self.assertEqual(resolve_prefill_tail_tokens(_MockQwen38Tokenizer()), 12)

    def test_cross_prompt_prefix_cache_isolation_forward_and_reverse(self) -> None:
        """`P` (len 100, K=9) vs `P + suffix` (len 120, K=9) cold/warm RadixCache parity."""
        tok = _MockQwen38Tokenizer()
        tpl_tail_9 = list(detect_chat_template_tail_suffixes(tok)[0])
        self.assertEqual(len(tpl_tail_9), 9)

        prompt_a = [2000 + i for i in range(91)] + tpl_tail_9
        prompt_b = list(prompt_a) + [3000 + i for i in range(11)] + tpl_tail_9
        self.assertEqual(len(prompt_a), 100)
        self.assertEqual(len(prompt_b), 120)
        self.assertEqual(prompt_b[:100], prompt_a)

        salt_a, k_a = freeze_request_cache_salt(
            gate=1,
            digest="abcdef123456",
            tokenizer=tok,
            prompt_token_ids=prompt_a,
            provenance=PROVENANCE_CHAT_TEMPLATE,
        )
        salt_b, k_b = freeze_request_cache_salt(
            gate=1,
            digest="abcdef123456",
            tokenizer=tok,
            prompt_token_ids=prompt_b,
            provenance=PROVENANCE_CHAT_TEMPLATE,
        )
        self.assertEqual((k_a, k_b), (9, 9))
        self.assertEqual(parse_cache_salt_tail_tokens(salt_a), 9)
        self.assertEqual(parse_cache_salt_tail_tokens(salt_b), 9)
        self.assertEqual(parse_cache_salt_gate(salt_a), 1)
        self.assertEqual(parse_cache_salt_gate(salt_b), 1)
        self.assertNotEqual(salt_a, salt_b)
        self.assertIn(f":ph{compute_prompt_identity_hash(prompt_a)}", salt_a)
        self.assertIn(f":ph{compute_prompt_identity_hash(prompt_b)}", salt_b)

        # Probe-only `.bga` (`digest=None`) keeps identical salt and 100% cross-prompt cache sharing.
        bop_salt_a, bop_k_a = freeze_request_cache_salt(
            gate=1,
            digest=None,
            tokenizer=tok,
            prompt_token_ids=prompt_a,
            provenance=PROVENANCE_CHAT_TEMPLATE,
        )
        bop_salt_b, bop_k_b = freeze_request_cache_salt(
            gate=1,
            digest=None,
            tokenizer=tok,
            prompt_token_ids=prompt_b,
            provenance=PROVENANCE_CHAT_TEMPLATE,
        )
        self.assertEqual((bop_salt_a, bop_k_a), ("__beryl_gate:1__", 0))
        self.assertEqual((bop_salt_b, bop_k_b), ("__beryl_gate:1__", 0))

        fwd_extend = SimpleNamespace(
            is_idle=lambda: False,
            is_decode=lambda: False,
            is_target_verify=lambda: False,
        )

        def run_with_radix_cache(
            cache: dict[tuple[str, tuple[int, ...]], int],
            prompt_ids: list[int],
            salt: str,
        ) -> list[int]:
            n = len(prompt_ids)
            hit_len = 0
            while hit_len < n and (salt, tuple(prompt_ids[: hit_len + 1])) in cache:
                hit_len += 1
            cached_prefix = [cache[(salt, tuple(prompt_ids[: j + 1]))] for j in range(hit_len)]
            rem = n - hit_len
            if rem > 0:
                req = SimpleNamespace(
                    cache_salt=salt,
                    origin_input_ids=prompt_ids,
                    fill_ids=prompt_ids,
                    extend_end=n,
                    is_chunked=0,
                )
                batch = SimpleNamespace(reqs=[req], forward_mode=fwd_extend, extend_lens=[rem])
                _, new_gates = build_token_gates_for_batch(batch)
                for off, g_val in enumerate(new_gates):
                    pos = hit_len + off
                    cache[(salt, tuple(prompt_ids[: pos + 1]))] = g_val
                return cached_prefix + new_gates
            return cached_prefix

        cold_a = run_with_radix_cache({}, prompt_a, salt_a)
        cold_b = run_with_radix_cache({}, prompt_b, salt_b)
        pre = int(TokenGate.ENABLE | TokenGate.IN_PREFILL)
        ans = int(TokenGate.ENABLE | TokenGate.IN_ANSWER)
        self.assertEqual(cold_a, ([pre] * 91) + ([ans] * 9))
        self.assertEqual(cold_b, ([pre] * 111) + ([ans] * 9))

        cache_fwd: dict[tuple[str, tuple[int, ...]], int] = {}
        self.assertEqual(run_with_radix_cache(cache_fwd, prompt_a, salt_a), cold_a)
        self.assertEqual(run_with_radix_cache(cache_fwd, prompt_b, salt_b), cold_b)
        self.assertEqual(run_with_radix_cache(cache_fwd, prompt_a, salt_a), cold_a)

        cache_rev: dict[tuple[str, tuple[int, ...]], int] = {}
        self.assertEqual(run_with_radix_cache(cache_rev, prompt_b, salt_b), cold_b)
        self.assertEqual(run_with_radix_cache(cache_rev, prompt_a, salt_a), cold_a)

    def test_single_point_frozen_k_immune_to_midflight_env_or_arg_drift(self) -> None:
        tok = _MockQwen38Tokenizer()
        ids_think = tok.encode(
            tok.apply_chat_template([{"role": "user", "content": "Explain TCP."}], enable_thinking=True)
        )
        salt_7, k_7 = freeze_request_cache_salt(
            gate=1,
            digest="deadbeefcafe",
            existing_salt="tenantA",
            tokenizer=tok,
            prompt_token_ids=ids_think,
            provenance=PROVENANCE_CHAT_TEMPLATE,
        )
        self.assertEqual(k_7, 7)
        self.assertTrue(salt_7.startswith("tenantA|__beryl_gate:1:deadbeefcafe:tk7:ph"))

        fwd_extend = SimpleNamespace(
            is_idle=lambda: False,
            is_decode=lambda: False,
            is_target_verify=lambda: False,
        )
        req = SimpleNamespace(
            cache_salt=salt_7,
            origin_input_ids=ids_think,
            fill_ids=ids_think,
            extend_end=len(ids_think),
            is_chunked=0,
        )
        batch = SimpleNamespace(reqs=[req], forward_mode=fwd_extend, extend_lens=[len(ids_think)])
        with patch.dict(os.environ, {"BERYL_PREFILL_TAIL_TOKENS": "16"}):
            _, gates = build_token_gates_for_batch(batch, prefill_tail_tokens=0)
        pre = int(TokenGate.ENABLE | TokenGate.IN_PREFILL)
        ans = int(TokenGate.ENABLE | TokenGate.IN_ANSWER)
        self.assertEqual(gates, ([pre] * (len(ids_think) - 7)) + ([ans] * 7))

    def test_cache_salt_composition_and_k0_omits_prompt_hash(self) -> None:
        s0 = make_cache_salt(1, digest="abcdef123456", prefill_tail_tokens=0, prompt_hash="112233445566")
        self.assertEqual(s0, "__beryl_gate:1:abcdef123456:tk0__")
        self.assertEqual(parse_cache_salt_tail_tokens(s0), 0)

        s9 = make_cache_salt(1, digest="abcdef123456", prefill_tail_tokens=9, prompt_hash="112233445566")
        self.assertEqual(s9, "__beryl_gate:1:abcdef123456:tk9:ph112233445566__")
        self.assertEqual(parse_cache_salt_gate(s9), 1)
        self.assertEqual(parse_cache_salt_tail_tokens(s9), 9)
        self.assertEqual(make_cache_salt(0, digest="abcdef123456", prefill_tail_tokens=9), "__beryl_gate:0__")

        composed = compose_cache_salt(
            1, digest="abcdef123456", existing_salt="tenantA", prefill_tail_tokens=9, prompt_hash="aabbccddeeff"
        )
        self.assertEqual(composed, "tenantA|__beryl_gate:1:abcdef123456:tk9:phaabbccddeeff__")
        recomposed = compose_cache_salt(
            1, digest="abcdef123456", existing_salt=composed, prefill_tail_tokens=7, prompt_hash="001122334455"
        )
        self.assertEqual(recomposed, "tenantA|__beryl_gate:1:abcdef123456:tk7:ph001122334455__")
        self.assertEqual(parse_cache_salt_tail_tokens(recomposed), 7)

    def test_sglang_chunked_prefill_and_kv_preemption_reprefill(self) -> None:
        """Verify chunked prefill boundary spanning AND KV-preemption re-prefill (`pos >= orig_len`)."""
        pre = int(TokenGate.ENABLE | TokenGate.IN_PREFILL)
        ans = int(TokenGate.ENABLE | TokenGate.IN_ANSWER)
        tok = _MockQwen38Tokenizer()
        full_ids = tok.encode(
            tok.apply_chat_template([{"role": "user", "content": "x " * 30}], enable_thinking=False)
        )
        total = len(full_ids)
        self.assertGreater(total, 15)
        salt, tail_k = freeze_request_cache_salt(
            gate=1,
            digest="abcdef123456",
            tokenizer=tok,
            prompt_token_ids=full_ids,
            provenance=PROVENANCE_CHAT_TEMPLATE,
        )
        self.assertEqual(tail_k, 9)

        c1_end = total - 4
        c2_len = 4
        fwd_extend = SimpleNamespace(
            is_idle=lambda: False,
            is_decode=lambda: False,
            is_target_verify=lambda: False,
        )
        req_c1 = SimpleNamespace(
            cache_salt=salt,
            origin_input_ids=full_ids,
            fill_ids=full_ids[:c1_end],
            extend_end=c1_end,
            is_chunked=1,
        )
        batch_c1 = SimpleNamespace(reqs=[req_c1], forward_mode=fwd_extend, extend_lens=[c1_end])
        _, gates_c1 = build_token_gates_for_batch(batch_c1, tokenizer=tok)

        req_c2 = SimpleNamespace(
            cache_salt=salt,
            origin_input_ids=full_ids,
            fill_ids=full_ids,
            extend_end=total,
            is_chunked=0,
        )
        batch_c2 = SimpleNamespace(reqs=[req_c2], forward_mode=fwd_extend, extend_lens=[c2_len])
        _, gates_c2 = build_token_gates_for_batch(batch_c2, tokenizer=tok)

        expected = ([pre] * (total - 9)) + ([ans] * 9)
        self.assertEqual(gates_c1 + gates_c2, expected)

        # KV eviction/retraction recomputing generated tokens `100..109` (`orig_len=100`):
        orig_100 = [100 + i for i in range(100)]
        recomp_110 = orig_100 + [900 + i for i in range(10)]
        for k_val in (9, 0):
            salt_re = make_cache_salt(
                1,
                digest="abcdef123456",
                prefill_tail_tokens=k_val,
                prompt_hash="1234567890ab" if k_val > 0 else None,
            )
            req_reprefill = SimpleNamespace(
                cache_salt=salt_re,
                origin_input_ids=orig_100,
                fill_ids=recomp_110,
                extend_end=110,
                is_chunked=0,
            )
            batch_re = SimpleNamespace(reqs=[req_reprefill], forward_mode=fwd_extend, extend_lens=[10])
            _, gates_re = build_token_gates_for_batch(batch_re)
            self.assertEqual(gates_re, [ans] * 10, f"re-prefill 100..109 failed for K={k_val}")

        req_span = SimpleNamespace(
            cache_salt=make_cache_salt(1, digest="abcdef123456", prefill_tail_tokens=9, prompt_hash="1234567890ab"),
            origin_input_ids=orig_100,
            fill_ids=recomp_110[:105],
            extend_end=105,
            is_chunked=1,
        )
        batch_span = SimpleNamespace(reqs=[req_span], forward_mode=fwd_extend, extend_lens=[15])
        _, gates_span = build_token_gates_for_batch(batch_span)
        self.assertEqual(gates_span, [pre] + ([ans] * 14))

    def test_sglang_extract_next_token_logits_variants(self) -> None:
        sentinel = object()
        self.assertIs(extract_next_token_logits(SimpleNamespace(next_token_logits=sentinel)), sentinel)
        self.assertIs(extract_next_token_logits((SimpleNamespace(next_token_logits=sentinel), True)), sentinel)
        wrapped = SimpleNamespace(logits_output=SimpleNamespace(next_token_logits=sentinel), can_run_graph=True)
        self.assertIs(extract_next_token_logits(wrapped), sentinel)
        self.assertIsNone(extract_next_token_logits(None))

    def test_sglang_target_verify_forward_mode_override_for_dflash_batches(self) -> None:
        sb_mode = SimpleNamespace(is_idle=lambda: False, is_decode=lambda: True, is_target_verify=lambda: False)
        fb_mode = SimpleNamespace(is_idle=lambda: False, is_decode=lambda: False, is_target_verify=lambda: True)
        reqs = [
            SimpleNamespace(cache_salt=compose_cache_salt(1)),
            SimpleNamespace(cache_salt=compose_cache_salt(0)),
        ]
        sched_batch = SimpleNamespace(reqs=reqs, forward_mode=sb_mode, spec_info=None)
        req_g, tok_g = build_token_gates_for_batch(
            sched_batch,
            total_tokens=24,
            default_gate=0,
            forward_mode=fb_mode,
        )
        self.assertEqual(req_g, [1, 0])
        self.assertEqual(len(tok_g), 24)
        g_dec = int(TokenGate.ENABLE | TokenGate.IN_ANSWER)
        self.assertEqual(tok_g[:12], [g_dec] * 12)
        self.assertEqual(tok_g[12:], [0] * 12)

    def test_sglang_scheduler_runner_bop1_unwrap_gate0_and_cleanup(self) -> None:
        try:
            import torch
        except ImportError:
            self.skipTest("torch not installed")
        from beryl_triton import sglang_hook as hm

        tok = _MockQwen38Tokenizer()
        think_end_id = tok.convert_tokens_to_ids("</think>")
        assert think_end_id is not None
        prompt_with_think = tok.encode(
            tok.apply_chat_template([{"role": "user", "content": "Solve 2+2."}], enable_thinking=True)
        )

        n_layers, n_embd = 2, 16
        bop = OverthinkProbe(
            n_layers=n_layers,
            n_embd=n_embd,
            specs=[OverthinkProbeSpec(layer=0, half=0, mu=0.0, inv_sd=1.0)],
            vecs=np.eye(1, n_embd, dtype=np.float32),
            cfg=OverthinkConfig(
                ema_alpha=1.0,
                thresh=1.0,
                k_consec=1.0,
                min_think_toks=1.0,
                bias_init=3.5,
                bias_step=0.5,
                max_bias=6.0,
                decay_rate=1.0,
            ),
        )

        class _FakeMode:
            def __init__(self, name: str) -> None:
                self.name = name
            def is_idle(self) -> bool: return self.name == "IDLE"
            def is_decode(self) -> bool: return self.name == "DECODE"
            def is_target_verify(self) -> bool: return self.name == "TARGET_VERIFY"
            def is_mixed(self) -> bool: return self.name == "MIXED"

        orig_state = {
            "sidecars": dict(hm._STATE["sidecars"]),
            "patched_mods": set(hm._STATE["patched_mods"]),
            "engine_tokenizer": hm._STATE["engine_tokenizer"],
            "active_schedule_batch": hm._STATE["active_schedule_batch"],
            "active_fb": hm._STATE["active_fb"],
        }
        try:
            hm._STATE["sidecars"].clear()
            hm._STATE["patched_mods"].discard("scheduler")
            hm._STATE["patched_mods"].discard("model_runner")
            hm._STATE["engine_tokenizer"] = None
            hm._STATE["active_schedule_batch"] = None
            hm._STATE["active_fb"] = None

            with tempfile.TemporaryDirectory() as td:
                p = save_bundle(Path(td) / "probe_only.bga", bop=bop)
                with patch.dict(os.environ, {"BERYL_BGA_PATH": str(p), "BERYL_PER_REQUEST": "1"}):
                    class _FakeRunner:
                        device = "cpu"
                        tokenizer = None
                        is_draft_worker = False
                        server_args = SimpleNamespace(enable_mixed_chunk=False)

                        def _forward_raw(self, forward_batch, *args, **kwargs):
                            sc = hm._STATE["sidecars"]["cpu"]
                            h = torch.zeros((int(forward_batch.input_ids.shape[0]), n_embd), dtype=torch.float32)
                            h[:, 0] = 3.0
                            sc.apply_site(h, site=0)
                            logits = torch.zeros((int(forward_batch.input_ids.shape[0]), think_end_id + 4), dtype=torch.float32)
                            return SimpleNamespace(logits_output=SimpleNamespace(next_token_logits=logits))

                    class _FakeScheduler:
                        def __init__(self) -> None:
                            self.tokenizer = tok
                            self.server_args = SimpleNamespace(enable_mixed_chunk=False)
                            self.runner = _FakeRunner()

                        def run_batch(self, batch):
                            fb = SimpleNamespace(
                                input_ids=torch.zeros((len(batch.reqs),), dtype=torch.long),
                                forward_mode=batch.forward_mode,
                                batch_size=len(batch.reqs),
                            )
                            return self.runner._forward_raw(fb)

                        def process_batch_result(self, batch, result):
                            return result

                        def _release_aborted_request(self, req):
                            return None

                    hm._patch_scheduler(SimpleNamespace(Scheduler=_FakeScheduler))
                    hm._patch_model_runner(SimpleNamespace(ModelRunner=_FakeRunner))

                    sched = _FakeScheduler()
                    r1 = SimpleNamespace(
                        rid="req_on",
                        cache_salt=compose_cache_salt(1),
                        origin_input_ids=prompt_with_think,
                        output_ids=[],
                        finished=lambda: False,
                        is_retracted=False,
                    )
                    r0 = SimpleNamespace(
                        rid="req_off",
                        cache_salt=compose_cache_salt(0),
                        origin_input_ids=prompt_with_think,
                        output_ids=[],
                        finished=lambda: False,
                        is_retracted=False,
                    )
                    batch = SimpleNamespace(reqs=[r1, r0], forward_mode=_FakeMode("DECODE"))
                    out = sched.run_batch(batch)
                    logits = out.logits_output.next_token_logits
                    # req_on (gate=1, in <think> via prompt tail) gets +3.5; req_off (gate=0) stays 0-ULP!
                    self.assertAlmostEqual(float(logits[0, think_end_id].item()), 3.5, places=5)
                    self.assertEqual(float(logits[1, think_end_id].item()), 0.0)
                    sc = hm._STATE["sidecars"]["cpu"]
                    assert sc.bop is not None
                    self.assertIn("req_on", sc.bop._trackers)
                    self.assertNotIn("req_off", sc.bop._trackers)

                    # Retracting or finishing req_on cleans up its BOP1 tracker immediately.
                    r1.is_retracted = True
                    sched.process_batch_result(batch, out)
                    self.assertNotIn("req_on", sc.bop._trackers)

                    # Re-seed tracker and test abort release cleanup.
                    r1.is_retracted = False
                    sched.run_batch(batch)
                    self.assertIn("req_on", sc.bop._trackers)
                    sched._release_aborted_request(r1)
                    self.assertNotIn("req_on", sc.bop._trackers)

                    # ForwardMode.MIXED must fail closed when BOP1 is active.
                    mixed_batch = SimpleNamespace(reqs=[r1], forward_mode=_FakeMode("MIXED"))
                    with self.assertRaisesRegex(RuntimeError, "MIXED"):
                        sched.run_batch(mixed_batch)
        finally:
            hm._STATE["sidecars"].clear()
            hm._STATE["sidecars"].update(orig_state["sidecars"])
            hm._STATE["patched_mods"].clear()
            hm._STATE["patched_mods"].update(orig_state["patched_mods"])
            hm._STATE["engine_tokenizer"] = orig_state["engine_tokenizer"]
            hm._STATE["active_schedule_batch"] = orig_state["active_schedule_batch"]
            hm._STATE["active_fb"] = orig_state["active_fb"]

    def test_vllm_chunked_prefill_and_reprefill_boundary_spanning(self) -> None:
        try:
            import torch  # noqa: F401
        except ImportError:
            self.skipTest("torch not installed")
        from beryl_vllm.plugin import build_vllm_token_gates

        pre = int(TokenGate.ENABLE | TokenGate.IN_PREFILL)
        ans = int(TokenGate.ENABLE | TokenGate.IN_ANSWER)
        total = 25
        c1_end = total - 4
        c2_len = 4
        expected = ([pre] * (total - 9)) + ([ans] * 9)

        vllm_c1 = build_vllm_token_gates(["r1"], [c1_end], [total], [0], prefill_tail_tokens=9)
        vllm_c2 = build_vllm_token_gates(["r1"], [c2_len], [total], [c1_end], prefill_tail_tokens=9)
        self.assertEqual(vllm_c1 + vllm_c2, expected)
        self.assertEqual(build_vllm_token_gates(["r1"], [total], [total], [0], prefill_tail_tokens=0), [pre] * total)
        self.assertEqual(build_vllm_token_gates(["r1"], [10], [100], [100], prefill_tail_tokens=0), [ans] * 10)


if __name__ == "__main__":
    unittest.main()
