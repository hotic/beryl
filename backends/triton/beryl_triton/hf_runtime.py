"""Unified HuggingFace Transformers runtime wrapper for `.bga` (BGA1-3/BGX3 + BOP1 + BRL1)."""

from __future__ import annotations

import itertools
from pathlib import Path
import threading
from typing import Any, Callable, Sequence

import torch
import torch.nn as nn

from beryl.format import TokenGate
from beryl.http_gate import (
    PROVENANCE_CHAT_TEMPLATE,
    PROVENANCE_UNKNOWN,
    resolve_prefill_tail_tokens,
)
from beryl_triton.bop_sidecar import resolve_think_close_seq, resolve_think_token_ids
from beryl_triton.lowrank import discover_hf_decoder_layers
from beryl_triton.sglang_protocol import (
    _advance_seq_prefix,
    infer_in_think_reverse,
)
from beryl_triton.sidecar import BGARuntimeSidecar

try:
    from transformers import LogitsProcessor as _HFLogitsProcessorBase  # type: ignore[import-untyped]
    from transformers import LogitsProcessorList as _HFLogitsProcessorList  # type: ignore[import-untyped]
except Exception:
    _HFLogitsProcessorBase = object  # type: ignore[assignment,misc]
    _HFLogitsProcessorList = None  # type: ignore[assignment]

_GEN_COUNTER = itertools.count(1)


def _infer_model_device(model: nn.Module) -> torch.device:
    for p in model.parameters():
        return p.device
    for b in model.buffers():
        return b.device
    return torch.device("cpu")


def _extract_input_ids(args: tuple[Any, ...], kwargs: dict[str, Any]) -> torch.Tensor | None:
    cand = kwargs.get("input_ids")
    if isinstance(cand, torch.Tensor):
        return cand
    cand = kwargs.get("inputs")
    if isinstance(cand, torch.Tensor):
        return cand
    if args and isinstance(args[0], torch.Tensor):
        return args[0]
    return None


def _extract_tensor_shape(args: tuple[Any, ...], kwargs: dict[str, Any]) -> tuple[int, int] | None:
    in_ids = _extract_input_ids(args, kwargs)
    if in_ids is not None:
        if in_ids.ndim == 2:
            return int(in_ids.shape[0]), int(in_ids.shape[1])
        if in_ids.ndim == 1:
            return 1, int(in_ids.shape[0])
    embeds = kwargs.get("inputs_embeds")
    if isinstance(embeds, torch.Tensor) and embeds.ndim >= 2:
        return int(embeds.shape[0]), int(embeds.shape[1])
    return None


def _extract_past_seq_len(kwargs: dict[str, Any]) -> int:
    """Extract cached prefix token count from `past_key_values` or `cache_position`."""
    pkv = kwargs.get("past_key_values")
    if pkv is not None:
        get_len = getattr(pkv, "get_seq_length", None)
        if callable(get_len):
            try:
                val = get_len()
                if val is not None:
                    return max(0, int(val))
            except Exception:
                pass
        if isinstance(pkv, (tuple, list)) and len(pkv) > 0:
            first = pkv[0]
            if isinstance(first, (tuple, list)) and len(first) > 0 and isinstance(first[0], torch.Tensor):
                if first[0].ndim >= 3:
                    return max(0, int(first[0].shape[-2]))
            elif isinstance(first, torch.Tensor) and first.ndim >= 3:
                return max(0, int(first.shape[-2]))

    cache_pos = kwargs.get("cache_position")
    if isinstance(cache_pos, torch.Tensor) and cache_pos.numel() > 0:
        try:
            return max(0, int(cache_pos.reshape(-1)[0].item()))
        except Exception:
            pass
    return 0


def _resolve_num_beams(model: nn.Module, kwargs: dict[str, Any]) -> int:
    if "num_beams" in kwargs and kwargs["num_beams"] is not None:
        return int(kwargs["num_beams"])
    gen_cfg = kwargs.get("generation_config")
    if gen_cfg is not None and getattr(gen_cfg, "num_beams", None) is not None:
        return int(gen_cfg.num_beams)
    model_cfg = getattr(model, "generation_config", None)
    if model_cfg is not None and getattr(model_cfg, "num_beams", None) is not None:
        return int(model_cfg.num_beams)
    return 1


def _expand_per_seq(vals: list[Any], target_len: int, default_val: Any) -> list[Any]:
    if len(vals) == target_len:
        return vals
    if vals and target_len > len(vals) and (target_len % len(vals)) == 0:
        repeat = target_len // len(vals)
        out: list[Any] = []
        for v in vals:
            out.extend([v] * repeat)
        return out
    if len(vals) > target_len:
        return vals[:target_len]
    return vals + [default_val] * (target_len - len(vals))


def _advance_think_token(
    in_th: bool,
    matched: int,
    tok: int,
    think_start_id: int | None,
    think_end_id: int | None,
    think_close_seq: tuple[int, ...] | None,
) -> tuple[bool, int]:
    if tok < 0:
        return in_th, matched
    if think_start_id is not None and tok == think_start_id:
        return True, 0
    if not in_th:
        return False, 0
    if think_end_id is not None and tok == think_end_id:
        return False, 0
    if think_close_seq:
        matched = _advance_seq_prefix(think_close_seq, matched, tok)
        if matched == len(think_close_seq):
            return False, 0
    return True, matched


class _BerylHFBopLogitsProcessor(_HFLogitsProcessorBase):  # type: ignore[misc]
    """Multi-batch read-only `BOP1` logits processor for HuggingFace `model.generate()`."""

    def __init__(
        self,
        sidecar: BGARuntimeSidecar,
        think_start_id: int | None,
        think_end_id: int,
        think_close_seq: tuple[int, ...] | None,
        get_state: Callable[[], dict[str, Any] | None],
    ) -> None:
        self._sidecar = sidecar
        self._think_start_id = think_start_id
        self._think_end_id = int(think_end_id)
        self._think_close_seq = think_close_seq
        self._get_state = get_state

    def __call__(self, input_ids: torch.Tensor, scores: torch.Tensor) -> torch.Tensor:
        bop = self._sidecar.bop
        if bop is None or not self._sidecar.enabled or scores.ndim != 2:
            return scores
        state = self._get_state()
        if state is None:
            return scores

        batch_sz = int(scores.shape[0])
        if batch_sz <= 0:
            return scores

        score_rows: list[int] = list(state.get("last_score_rows") or [])
        if len(score_rows) == batch_sz:
            need_rows = max(score_rows) + 1 if score_rows else 0
            bop_scores = bop.last_scores(need_rows)
        else:
            bop_scores = bop.last_scores()
            if bop_scores.size >= batch_sz and (bop_scores.size % batch_sz) == 0:
                stride = int(bop_scores.size // batch_sz)
                score_rows = [(b + 1) * stride - 1 for b in range(batch_sz)]
            else:
                score_rows = list(range(min(batch_sz, int(bop_scores.size))))

        if bop_scores.size == 0 or len(score_rows) < batch_sz:
            return scores

        req_gates: list[int] = _expand_per_seq(
            list(state.get("last_gates") or []),
            batch_sz,
            int(state.get("default_gate", 1)),
        )
        req_ids: list[str] = list(state.get("last_req_ids") or [])
        if len(req_ids) != batch_sz:
            gen_prefix = str(state["gen_prefix"])
            req_ids = [f"{gen_prefix}:{b}" for b in range(batch_sz)]
            state["all_req_ids"].update(req_ids)

        ids_list: list[list[int]] | None = None
        if isinstance(input_ids, torch.Tensor):
            raw = input_ids.detach().cpu().tolist()
            if raw and isinstance(raw[0], int):
                ids_list = [raw]
            elif isinstance(raw, list):
                ids_list = raw
        elif isinstance(input_ids, Sequence):
            raw_seq = list(input_ids)
            if raw_seq and isinstance(raw_seq[0], int):
                ids_list = [[int(t) for t in raw_seq]]
            else:
                ids_list = [[int(t) for t in row] for row in raw_seq]

        biases: list[float] = []
        for b in range(batch_sz):
            if req_gates[b] == 0:
                biases.append(0.0)
                continue
            row_idx = score_rows[b]
            if row_idx < 0 or row_idx >= int(bop_scores.size):
                biases.append(0.0)
                continue
            if ids_list is not None and b < len(ids_list):
                in_th = infer_in_think_reverse(
                    (),
                    ids_list[b],
                    self._think_start_id,
                    self._think_end_id,
                    self._think_close_seq,
                )
            else:
                seq_flags = state.get("seq_in_think") or []
                in_th = bool(seq_flags[b]) if b < len(seq_flags) else False
            if not in_th:
                biases.append(0.0)
                continue
            biases.append(bop.step_request(req_ids[b], float(bop_scores[row_idx]), in_think=True))

        return bop.apply_logit_bias(scores, biases, self._think_end_id)


class BerylHFHandle:
    """Lifecycle handle returned by `attach_hf_model()`, supporting clean `detach()`."""

    def __init__(
        self,
        model: nn.Module,
        sidecar: BGARuntimeSidecar,
        layers: list[Any],
        attached_sites: int,
        *,
        tokenizer: Any = None,
        prefill_tail_tokens: int | str | None = None,
        per_request_gate: bool = False,
    ) -> None:
        self.model = model
        self.sidecar = sidecar
        self.layers = layers
        self.attached_sites = int(attached_sites)
        self.tokenizer = tokenizer
        self.prefill_tail_tokens = prefill_tail_tokens
        self._explicit_per_request = bool(per_request_gate)
        self._detached = False
        self._gen_lock = threading.Lock()
        self._in_generate = False
        self._gen_state: dict[str, Any] | None = None
        self._pre_hook_handle: Any = None
        self._wrapped_generate = False
        self._orig_generate_on_instance = False
        self._orig_generate: Any = None

        self._pre_hook_handle = model.register_forward_pre_hook(
            self._on_model_pre_forward,
            with_kwargs=True,
        )
        self._wrap_generate()

    def _wrap_generate(self) -> None:
        orig_gen = getattr(self.model, "generate", None)
        if not callable(orig_gen):
            return
        self._orig_generate_on_instance = "generate" in getattr(self.model, "__dict__", {})
        self._orig_generate = orig_gen

        def _beryl_generate(*args: Any, **kwargs: Any) -> Any:
            if self._detached:
                return orig_gen(*args, **kwargs)

            with self._gen_lock:
                if self._in_generate:
                    raise RuntimeError(
                        "Concurrent or re-entrant model.generate() calls are not supported "
                        "on a shared BerylHFHandle"
                    )
                self._in_generate = True

            state: dict[str, Any] | None = None
            prev_per_req = self.sidecar.per_request_gate
            wrapped_reorder = False
            orig_reorder_on_inst = False
            orig_reorder: Any = None

            try:
                if self.sidecar.hot_reload:
                    self.sidecar.maybe_reload()

                raw_gate = kwargs.pop("beryl_gate", None)
                def_gate = int(self.sidecar.default_gate) if self._explicit_per_request else 1

                num_beams = _resolve_num_beams(self.model, kwargs)
                needs_beam_sync = bool(
                    self.sidecar.is_stage_sensitive
                    or self.sidecar.has_bop
                    or self.sidecar.has_lowrank
                    or self._explicit_per_request
                    or raw_gate is not None
                )
                if num_beams > 1 and needs_beam_sync:
                    cand_reorder = getattr(self.model, "_reorder_cache", None)
                    if not callable(cand_reorder):
                        raise NotImplementedError(
                            "BerylHFHandle requires model._reorder_cache for beam search "
                            "(num_beams > 1) with stage-gated, BOP1, BRL1, or per-request steering"
                        )
                    orig_reorder_on_inst = "_reorder_cache" in getattr(self.model, "__dict__", {})
                    orig_reorder = cand_reorder

                    def _beryl_reorder_cache(past_key_values: Any, beam_idx: torch.Tensor) -> Any:
                        cur_state = self._gen_state
                        if cur_state is not None and isinstance(beam_idx, torch.Tensor):
                            idxs = [int(i) for i in beam_idx.detach().cpu().tolist()]
                            n_new = len(idxs)
                            old_rids: list[str] = list(cur_state["req_ids"])
                            old_th: list[bool] = list(cur_state["seq_in_think"])
                            old_kmp: list[int] = list(cur_state["kmp_matched"])
                            old_gates: list[int] = list(cur_state["req_gates"])
                            old_tks: list[int] = list(cur_state["tail_ks"])
                            old_plens: list[int] = list(cur_state["prompt_lens"])

                            cur_state["seq_in_think"] = [
                                old_th[i] if 0 <= i < len(old_th) else False for i in idxs
                            ]
                            cur_state["kmp_matched"] = [
                                old_kmp[i] if 0 <= i < len(old_kmp) else 0 for i in idxs
                            ]
                            cur_state["req_gates"] = [
                                old_gates[i] if 0 <= i < len(old_gates) else int(cur_state["default_gate"])
                                for i in idxs
                            ]
                            cur_state["tail_ks"] = [
                                old_tks[i] if 0 <= i < len(old_tks) else 0 for i in idxs
                            ]
                            cur_state["prompt_lens"] = [
                                old_plens[i] if 0 <= i < len(old_plens) else 0 for i in idxs
                            ]

                            new_rids = [f"{cur_state['gen_prefix']}:{b}" for b in range(n_new)]
                            cur_state["req_ids"] = new_rids
                            cur_state["all_req_ids"].update(new_rids)
                            if self.sidecar.bop is not None:
                                self.sidecar.bop.reorder_requests(old_rids, idxs, new_rids)
                            if self.sidecar.lowrank is not None:
                                self.sidecar.lowrank.reorder_requests(old_rids, idxs, new_rids)
                        return orig_reorder(past_key_values, beam_idx)

                    setattr(self.model, "_reorder_cache", _beryl_reorder_cache)
                    wrapped_reorder = True

                # Ensure token_gate is always active during generate() so `beryl_gate=0`
                # and stage transitions are strictly honored even when `per_request_gate=False`.
                if not prev_per_req:
                    self.sidecar.set_per_request(True)

                in_ids = _extract_input_ids(args, kwargs)
                batch_sz = 1
                prompt_seqs: list[list[int]] = []
                if in_ids is not None:
                    ids_2d = in_ids.unsqueeze(0) if in_ids.ndim == 1 else in_ids
                    batch_sz = int(ids_2d.shape[0])
                    prompt_seqs = [[int(v) for v in row] for row in ids_2d.detach().cpu().tolist()]
                else:
                    embeds = kwargs.get("inputs_embeds")
                    if isinstance(embeds, torch.Tensor) and embeds.ndim >= 2:
                        batch_sz = int(embeds.shape[0])

                if raw_gate is None:
                    req_gates = [def_gate] * batch_sz
                elif isinstance(raw_gate, (int, bool)):
                    req_gates = [1 if int(raw_gate) != 0 else 0] * batch_sz
                else:
                    req_gates = _expand_per_seq(
                        [1 if int(g) != 0 else 0 for g in raw_gate],
                        batch_sz,
                        def_gate,
                    )

                t_start, t_end = resolve_think_token_ids(self.tokenizer)
                t_close_seq = resolve_think_close_seq(self.tokenizer)
                prov = PROVENANCE_CHAT_TEMPLATE if self.tokenizer is not None else PROVENANCE_UNKNOWN
                tail_ks: list[int] = []
                init_in_think: list[bool] = []
                for b in range(batch_sz):
                    seq_b = prompt_seqs[b] if b < len(prompt_seqs) else None
                    tk = resolve_prefill_tail_tokens(
                        self.tokenizer,
                        prompt_token_ids=seq_b,
                        spec=self.prefill_tail_tokens,
                        provenance=prov,
                    )
                    tail_ks.append(int(tk))
                    if seq_b is not None and (t_end is not None or t_close_seq):
                        init_in_think.append(
                            infer_in_think_reverse(seq_b, (), t_start, t_end, t_close_seq)
                        )
                    else:
                        init_in_think.append(False)

                gen_prefix = f"hf-{next(_GEN_COUNTER)}"
                init_rids = [f"{gen_prefix}:{b}" for b in range(batch_sz)]
                state = {
                    "gen_prefix": gen_prefix,
                    "req_ids": init_rids,
                    "all_req_ids": set(init_rids),
                    "req_gates": req_gates,
                    "default_gate": def_gate,
                    "tail_ks": tail_ks,
                    "think_start_id": t_start,
                    "think_end_id": t_end,
                    "think_close_seq": t_close_seq,
                    "prefill_done": False,
                    "full_prompt_seqs": prompt_seqs,
                    "prompt_lens": [len(s) for s in prompt_seqs] if prompt_seqs else [0] * batch_sz,
                    "seq_in_think": init_in_think,
                    "kmp_matched": [0] * batch_sz,
                    "last_score_rows": [],
                    "last_gates": list(req_gates),
                    "last_req_ids": list(init_rids),
                }

                if self.sidecar.has_bop and t_end is not None:
                    bop_proc = _BerylHFBopLogitsProcessor(
                        self.sidecar,
                        t_start,
                        int(t_end),
                        t_close_seq,
                        lambda: self._gen_state,
                    )
                    existing_lp = kwargs.get("logits_processor")
                    if existing_lp is None:
                        if _HFLogitsProcessorList is not None:
                            kwargs["logits_processor"] = _HFLogitsProcessorList([bop_proc])
                        else:
                            kwargs["logits_processor"] = [bop_proc]
                    else:
                        merged = list(existing_lp) + [bop_proc]
                        if _HFLogitsProcessorList is not None and isinstance(
                            existing_lp, _HFLogitsProcessorList
                        ):
                            kwargs["logits_processor"] = _HFLogitsProcessorList(merged)
                        else:
                            kwargs["logits_processor"] = merged

                self._gen_state = state
                return orig_gen(*args, **kwargs)
            finally:
                if state is not None:
                    for rid in list(state["all_req_ids"]):
                        self.sidecar.finish_request(rid)
                self._gen_state = None
                if wrapped_reorder:
                    if orig_reorder_on_inst:
                        setattr(self.model, "_reorder_cache", orig_reorder)
                    elif "_reorder_cache" in getattr(self.model, "__dict__", {}):
                        delattr(self.model, "_reorder_cache")
                if not prev_per_req and self.sidecar.per_request_gate:
                    self.sidecar.set_per_request(False)
                with self._gen_lock:
                    self._in_generate = False

        setattr(self.model, "generate", _beryl_generate)
        self._wrapped_generate = True

    def _on_model_pre_forward(
        self,
        _mod: nn.Module,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> None:
        state = self._gen_state
        if self._detached or state is None:
            return
        shape = _extract_tensor_shape(args, kwargs)
        if shape is None:
            return
        batch_sz, seq_len = shape
        if batch_sz <= 0 or seq_len <= 0:
            return

        in_ids = _extract_input_ids(args, kwargs)
        ids_2d: list[list[int]] | None = None
        if in_ids is not None:
            t_in = in_ids.unsqueeze(0) if in_ids.ndim == 1 else in_ids
            ids_2d = [[int(v) for v in row] for row in t_in.detach().cpu().tolist()]

        attn_mask = kwargs.get("attention_mask")
        mask_2d: list[list[int]] | None = None
        if isinstance(attn_mask, torch.Tensor):
            t_m = attn_mask.unsqueeze(0) if attn_mask.ndim == 1 else attn_mask
            if int(t_m.shape[0]) == batch_sz and int(t_m.shape[1]) == seq_len:
                mask_2d = [[1 if int(v) != 0 else 0 for v in row] for row in t_m.detach().cpu().tolist()]

        past_len = _extract_past_seq_len(kwargs)

        req_gates: list[int] = _expand_per_seq(
            state["req_gates"], batch_sz, int(state["default_gate"])
        )
        tail_ks: list[int] = _expand_per_seq(state["tail_ks"], batch_sz, 0)
        seq_in_think: list[bool] = _expand_per_seq(state["seq_in_think"], batch_sz, False)
        kmp_matched: list[int] = _expand_per_seq(state["kmp_matched"], batch_sz, 0)
        prompt_lens: list[int] = _expand_per_seq(state["prompt_lens"], batch_sz, seq_len + past_len)
        full_prompt_seqs: list[list[int]] = _expand_per_seq(
            state.get("full_prompt_seqs") or [], batch_sz, []
        )

        if len(state["req_ids"]) != batch_sz:
            gen_prefix = str(state["gen_prefix"])
            req_ids = [f"{gen_prefix}:{b}" for b in range(batch_sz)]
            state["req_ids"] = req_ids
            state["all_req_ids"].update(req_ids)
        else:
            req_ids = list(state["req_ids"])

        t_start: int | None = state["think_start_id"]
        t_end: int | None = state["think_end_id"]
        t_close_seq: tuple[int, ...] | None = state["think_close_seq"]
        has_think_delim = t_end is not None or bool(t_close_seq)

        g_pre = int(TokenGate.ENABLE | TokenGate.IN_PREFILL)
        g_ans = int(TokenGate.ENABLE | TokenGate.IN_ANSWER)
        g_th = int(TokenGate.ENABLE | TokenGate.IN_THINK)

        tok_gates: list[int] = []
        brl_rids: list[str | None] = []
        brl_bnds: list[bool] = []
        score_rows: list[int] = []

        if not state["prefill_done"]:
            new_prompt_lens: list[int] = []
            for b in range(batch_sz):
                row_mask = mask_2d[b] if mask_2d is not None else None
                if row_mask is not None:
                    valid_positions = [idx for idx, m in enumerate(row_mask) if m != 0]
                    last_valid_local = valid_positions[-1] if valid_positions else (seq_len - 1)
                else:
                    valid_positions = None
                    last_valid_local = seq_len - 1

                # When `past_key_values` was supplied at entry, `input_ids` in this first forward
                # carries only the uncached suffix `[past_len .. full_len - 1]`.
                full_seq = full_prompt_seqs[b] if b < len(full_prompt_seqs) else []
                row_ids = ids_2d[b] if (ids_2d is not None and b < len(ids_2d)) else None
                use_full_prefix = past_len > 0 and len(full_seq) >= past_len + seq_len
                last_valid_global = past_len + last_valid_local
                new_prompt_lens.append(last_valid_global + 1)
                score_rows.append(b * seq_len + last_valid_local)

                gate_b = req_gates[b]
                tk_b = max(0, int(tail_ks[b]))
                tail_start_global = max(0, last_valid_global + 1 - tk_b)

                for t in range(seq_len):
                    is_pad = row_mask is not None and row_mask[t] == 0
                    if gate_b == 0 or is_pad:
                        tok_gates.append(0)
                        brl_rids.append(None)
                        brl_bnds.append(False)
                        continue
                    abs_pos = past_len + t
                    if tk_b > 0 and tail_start_global <= abs_pos <= last_valid_global:
                        if has_think_delim:
                            if use_full_prefix:
                                prefix_ids = full_seq[: abs_pos + 1]
                            elif row_ids is not None:
                                prefix_ids = (
                                    [row_ids[p] for p in valid_positions if p <= t]
                                    if valid_positions is not None
                                    else row_ids[: t + 1]
                                )
                            else:
                                prefix_ids = []
                            in_th_p = (
                                infer_in_think_reverse(prefix_ids, (), t_start, t_end, t_close_seq)
                                if prefix_ids
                                else seq_in_think[b]
                            )
                            tok_gates.append(g_th if in_th_p else g_ans)
                        else:
                            tok_gates.append(g_ans)
                    else:
                        tok_gates.append(g_pre)

                    if t == last_valid_local:
                        brl_rids.append(req_ids[b])
                        brl_bnds.append(True)
                    else:
                        brl_rids.append(None)
                        brl_bnds.append(False)

                if has_think_delim:
                    if use_full_prefix:
                        eff_ids = full_seq[: last_valid_global + 1]
                        seq_in_think[b] = infer_in_think_reverse(eff_ids, (), t_start, t_end, t_close_seq)
                    elif row_ids is not None and past_len == 0:
                        eff_ids = (
                            [row_ids[p] for p in valid_positions]
                            if valid_positions is not None
                            else row_ids
                        )
                        seq_in_think[b] = infer_in_think_reverse(eff_ids, (), t_start, t_end, t_close_seq)
                    elif row_ids is not None:
                        # Cached prefix with missing full_prompt_seqs: incrementally advance from entry state.
                        th_c, m_c = seq_in_think[b], kmp_matched[b]
                        for tok in row_ids[: last_valid_local + 1]:
                            th_c, m_c = _advance_think_token(th_c, m_c, tok, t_start, t_end, t_close_seq)
                        seq_in_think[b], kmp_matched[b] = th_c, m_c

            state["prompt_lens"] = new_prompt_lens
            state["prefill_done"] = True
        elif seq_len == 1:
            for b in range(batch_sz):
                if has_think_delim and ids_2d is not None and b < len(ids_2d):
                    seq_in_think[b], kmp_matched[b] = _advance_think_token(
                        seq_in_think[b],
                        kmp_matched[b],
                        ids_2d[b][0],
                        t_start,
                        t_end,
                        t_close_seq,
                    )
                score_rows.append(b)
                if req_gates[b] == 0:
                    tok_gates.append(0)
                    brl_rids.append(None)
                    brl_bnds.append(False)
                else:
                    tok_gates.append(g_th if seq_in_think[b] else g_ans)
                    brl_rids.append(req_ids[b])
                    brl_bnds.append(False)
        else:
            # Either cached multi-token decode/verification (`past_len > 0`) or uncached full-sequence
            # recomputation (`past_len == 0`, e.g. `use_cache=False`).
            for b in range(batch_sz):
                row_mask = mask_2d[b] if mask_2d is not None else None
                if row_mask is not None:
                    valid_positions = [idx for idx, m in enumerate(row_mask) if m != 0]
                    last_valid = valid_positions[-1] if valid_positions else (seq_len - 1)
                else:
                    valid_positions = None
                    last_valid = seq_len - 1
                score_rows.append(b * seq_len + last_valid)

                gate_b = req_gates[b]
                p_len = max(1, int(prompt_lens[b]))
                tk_b = max(0, int(tail_ks[b]))
                tail_start = max(0, p_len - tk_b)
                row_ids = ids_2d[b] if (ids_2d is not None and b < len(ids_2d)) else None
                cur_th = seq_in_think[b]
                cur_m = kmp_matched[b]

                for t in range(seq_len):
                    is_pad = row_mask is not None and row_mask[t] == 0
                    if gate_b == 0 or is_pad:
                        tok_gates.append(0)
                        brl_rids.append(None)
                        brl_bnds.append(False)
                        continue
                    abs_pos = past_len + t
                    if abs_pos < p_len:
                        if tk_b > 0 and tail_start <= abs_pos < p_len:
                            if has_think_delim and row_ids is not None and past_len == 0:
                                in_th_p = infer_in_think_reverse(
                                    row_ids[: t + 1], (), t_start, t_end, t_close_seq
                                )
                                tok_gates.append(g_th if in_th_p else g_ans)
                            else:
                                tok_gates.append(g_th if cur_th else g_ans)
                        else:
                            tok_gates.append(g_pre)
                        if abs_pos == p_len - 1:
                            brl_rids.append(req_ids[b])
                            brl_bnds.append(False)
                        else:
                            brl_rids.append(None)
                            brl_bnds.append(False)
                    else:
                        if has_think_delim and row_ids is not None:
                            if past_len > 0:
                                cur_th, cur_m = _advance_think_token(
                                    cur_th, cur_m, row_ids[t], t_start, t_end, t_close_seq
                                )
                                tok_gates.append(g_th if cur_th else g_ans)
                            else:
                                in_th_p = infer_in_think_reverse(
                                    row_ids[: t + 1], (), t_start, t_end, t_close_seq
                                )
                                tok_gates.append(g_th if in_th_p else g_ans)
                        else:
                            tok_gates.append(g_th if cur_th else g_ans)
                        brl_rids.append(req_ids[b])
                        brl_bnds.append(False)

                if has_think_delim and row_ids is not None:
                    if past_len > 0:
                        seq_in_think[b] = cur_th
                        kmp_matched[b] = cur_m
                    else:
                        eff_ids = (
                            [row_ids[p] for p in valid_positions]
                            if valid_positions is not None
                            else row_ids
                        )
                        seq_in_think[b] = infer_in_think_reverse(eff_ids, (), t_start, t_end, t_close_seq)
                        kmp_matched[b] = 0

        state["seq_in_think"] = seq_in_think
        state["kmp_matched"] = kmp_matched
        state["last_score_rows"] = score_rows
        state["last_gates"] = req_gates
        state["last_req_ids"] = req_ids

        total_rows = batch_sz * seq_len
        if self.sidecar.per_request_gate:
            self.sidecar.update_token_gate(tok_gates, total_rows=total_rows)
        if self.sidecar.has_lowrank:
            self.sidecar.configure_lowrank_batch(brl_rids, brl_bnds, total_rows=total_rows)

    def set_enabled(self, on: bool) -> None:
        self.sidecar.set_enabled(on)

    def maybe_reload(self) -> bool:
        return self.sidecar.maybe_reload()

    def detach(self) -> None:
        """Remove all forward hooks and restore the original `model.generate` method."""
        if self._detached:
            return
        self._detached = True
        self.sidecar.remove()
        if self._pre_hook_handle is not None:
            self._pre_hook_handle.remove()
            self._pre_hook_handle = None
        if self._wrapped_generate:
            if self._orig_generate_on_instance:
                setattr(self.model, "generate", self._orig_generate)
            elif "generate" in getattr(self.model, "__dict__", {}):
                delattr(self.model, "generate")
            self._wrapped_generate = False
        self._gen_state = None

    def __enter__(self) -> BerylHFHandle:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.detach()


def attach_hf_model(
    model: nn.Module,
    bga_path: str | Path,
    *,
    tokenizer: Any = None,
    per_request_gate: bool = False,
    hot_reload: bool | None = None,
    prefill_tail_tokens: int | str | None = None,
) -> BerylHFHandle:
    """Attach a `.bga` sidecar (BGA1-3/BGX3 + BOP1 + BRL1) to a HuggingFace causal LM.

    Automatically discovers transformer decoder layers (including Gemma 2/3 sandwich post-norms),
    rejects encoder-decoder architectures fail-closed, mounts a single `BGARuntimeSidecar`, and
    wraps `model.generate` for stage-aware `token_gate`, `BRL1` prompt-boundary routing/cleanup,
    beam cache reordering, and multi-batch `BOP1` logits nudging.
    """
    layers = discover_hf_decoder_layers(model)
    if not layers:
        raise ValueError(f"Could not discover decoder layers on HuggingFace model {type(model).__name__}")

    device = _infer_model_device(model)
    default_gate = 0 if per_request_gate else int(TokenGate.ENABLE)
    sidecar = BGARuntimeSidecar(
        bga_path,
        device=device,
        per_request_gate=bool(per_request_gate),
        default_gate=default_gate,
        hot_reload=hot_reload,
    )
    if (sidecar.is_stage_sensitive or sidecar.has_lowrank) and not sidecar.per_request_gate:
        sidecar.set_per_request(True)

    attached = sidecar.attach_hf_layers(layers)
    return BerylHFHandle(
        model,
        sidecar,
        layers,
        attached,
        tokenizer=tokenizer,
        prefill_tail_tokens=prefill_tail_tokens,
        per_request_gate=per_request_gate,
    )
