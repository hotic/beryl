"""Read-only Apple Silicon MLX runtime for Beryl `.bop` (BOP1) overthinking probes."""

from __future__ import annotations

from typing import Any, Callable, Optional, Sequence

import mlx.core as mx
import numpy as np

from beryl.probes import OverthinkProbe, OverthinkTracker


def resolve_mlx_think_token_ids(tokenizer: Any) -> tuple[Optional[int], Optional[int]]:
    """Resolve `(think_start_id, think_end_id)` from an MLX / HuggingFace tokenizer or env overrides."""
    import os

    raw_s = os.environ.get("BERYL_THINK_START_ID", "").strip()
    raw_e = os.environ.get("BERYL_THINK_END_ID", "").strip()
    env_s = int(raw_s) if raw_s else None
    env_e = int(raw_e) if raw_e else None
    if env_e is not None:
        return env_s, env_e
    if tokenizer is None:
        return env_s, None

    inner = getattr(tokenizer, "_tokenizer", tokenizer)

    def _single(tag: str) -> Optional[int]:
        for obj in (tokenizer, inner):
            conv = getattr(obj, "convert_tokens_to_ids", None)
            if callable(conv):
                try:
                    tid = conv(tag)
                    unk = getattr(obj, "unk_token_id", None)
                    if isinstance(tid, int) and tid >= 0 and tid != unk:
                        return tid
                except Exception:
                    pass
            enc = getattr(obj, "encode", None)
            if callable(enc):
                try:
                    ids = enc(tag, add_special_tokens=False)
                except TypeError:
                    try:
                        ids = enc(tag)
                    except Exception:
                        ids = None
                except Exception:
                    ids = None
                if isinstance(ids, (list, tuple)) and len(ids) == 1 and isinstance(ids[0], int):
                    return int(ids[0])
        return None

    return (env_s if env_s is not None else _single("<think>")), _single("</think>")


def infer_mlx_in_think(
    tokens: Any,
    think_start_id: Optional[int],
    think_end_id: Optional[int],
    *,
    assume_in_think: bool = False,
) -> bool:
    """Infer in O(tail) whether `tokens` is inside an unclosed `<think>` block."""
    if think_end_id is None:
        return False
    if tokens is None:
        return assume_in_think
    ids = tokens.tolist() if hasattr(tokens, "tolist") else list(tokens)
    if ids and isinstance(ids[0], list):
        ids = ids[0]
    if think_start_id is not None:
        for idx in range(len(ids) - 1, -1, -1):
            tok = int(ids[idx])
            if tok == think_end_id:
                return False
            if tok == think_start_id:
                return True
        return assume_in_think
    for idx in range(len(ids) - 1, -1, -1):
        if int(ids[idx]) == think_end_id:
            return False
    return assume_in_think


class MLXOverthinkSidecar:
    """Read-only MLX `.bop` (BOP1) observer and reversible `</think>` logit nudger."""

    def __init__(self, probe: OverthinkProbe) -> None:
        self.probe = probe
        self.n_layers = probe.n_layers
        self.n_embd = probe.n_embd
        self.n_sites = 2 * probe.n_layers
        self.cfg = probe.cfg

        self._site_probes: dict[int, tuple[mx.array, float, float]] = {}
        active = [False] * self.n_sites
        for idx, sp in enumerate(probe.specs):
            site = 2 * int(sp.layer) + int(sp.half)
            vec = mx.array(np.ascontiguousarray(probe.vecs[idx], dtype=np.float32))
            self._site_probes[site] = (vec, float(sp.mu), float(sp.inv_sd))
            active[site] = True

        self.active_sites: tuple[bool, ...] = tuple(active)
        self.first_site: int = min(self._site_probes.keys())
        self._scores: Optional[mx.array] = None
        self._trackers: dict[str, OverthinkTracker] = {}

    def site_active(self, site: int) -> bool:
        return 0 <= site < self.n_sites and self.active_sites[site]

    def reset_forward(self) -> None:
        self._scores = None

    def observe_site(self, x: mx.array, site: int) -> None:
        """Read-only probe accumulation at `site`; leaves `x` strictly 0-ULP untouched."""
        entry = self._site_probes.get(site)
        if entry is None or x.shape[-1] != self.n_embd:
            return
        rows = int(x.size // self.n_embd)
        if rows <= 0:
            return
        vec, mu, inv_sd = entry
        x2d = x.reshape((rows, self.n_embd)).astype(mx.float32)
        delta = (mx.sum(x2d * vec[None, :], axis=-1) - mu) * inv_sd
        if site == self.first_site or self._scores is None or self._scores.shape[0] != rows:
            self._scores = delta
        else:
            self._scores = self._scores + delta

    def last_scores(self) -> np.ndarray:
        """Evaluate and return accumulated per-row z-scores as host float32 array."""
        if self._scores is None:
            return np.zeros((0,), dtype=np.float32)
        mx.eval(self._scores)
        return np.asarray(self._scores, dtype=np.float32)

    def step_request(self, req_id: str, z_score: float, *, in_think: bool = True) -> float:
        if not in_think:
            return 0.0
        tr = self._trackers.get(req_id)
        if tr is None:
            tr = OverthinkTracker()
            self._trackers[req_id] = tr
        return tr.step(float(z_score), self.cfg)

    def finish_request(self, req_id: str) -> None:
        self._trackers.pop(req_id, None)

    def active_request_ids(self) -> set[str]:
        return set(self._trackers.keys())

    @staticmethod
    def apply_logit_bias(
        logits: mx.array,
        biases: Sequence[float] | float,
        think_end_id: int,
    ) -> mx.array:
        """Add soft bias ONLY to the last-token `</think>` logit; strict 0-ULP elsewhere."""
        vocab = int(logits.shape[-1])
        if think_end_id < 0 or think_end_id >= vocab:
            return logits
        col_nz = mx.arange(vocab, dtype=mx.int32) == think_end_id

        if isinstance(biases, (int, float)):
            b = float(biases)
            if b == 0.0:
                return logits
            b_val = mx.array(b, dtype=logits.dtype)
            if logits.ndim == 3:
                seqlen = int(logits.shape[1])
                pos_nz = mx.arange(seqlen, dtype=mx.int32) == (seqlen - 1)
                edit_mask = pos_nz[None, :, None] & col_nz[None, None, :]
                return mx.where(edit_mask, logits + b_val, logits)
            return mx.where(col_nz, logits + b_val, logits)

        if not any(float(b) != 0.0 for b in biases):
            return logits
        rows = int(logits.shape[0])
        b_arr = np.zeros((rows,), dtype=np.float32)
        for i in range(min(rows, len(biases))):
            b_arr[i] = float(biases[i])
        row_nz = mx.array(b_arr != 0.0)
        b_mx = mx.array(b_arr, dtype=logits.dtype)
        if logits.ndim == 2:
            edit_mask = row_nz[:, None] & col_nz[None, :]
            return mx.where(edit_mask, logits + b_mx[:, None], logits)
        if logits.ndim == 3:
            seqlen = int(logits.shape[1])
            pos_nz = mx.arange(seqlen, dtype=mx.int32) == (seqlen - 1)
            edit_mask = row_nz[:, None, None] & pos_nz[None, :, None] & col_nz[None, None, :]
            return mx.where(edit_mask, logits + b_mx[:, None, None], logits)
        return logits

    def make_logits_processor(
        self,
        think_end_id: int,
        *,
        req_id: str = "default",
        think_start_id: Optional[int] = None,
        assume_in_think: bool | Callable[[], bool] = False,
    ):
        """Return an `mlx_lm.generate`-compatible `(tokens, logits) -> logits` processor."""
        def _processor(tokens: Any, logits: mx.array) -> mx.array:
            base_assume = bool(assume_in_think()) if callable(assume_in_think) else bool(assume_in_think)
            in_think = infer_mlx_in_think(
                tokens,
                think_start_id,
                think_end_id,
                assume_in_think=base_assume,
            )
            if not in_think:
                return logits
            scores = self.last_scores()
            if scores.size == 0:
                return logits
            bias = self.step_request(req_id, float(scores[-1]), in_think=True)
            return self.apply_logit_bias(logits, bias, think_end_id)

        return _processor
