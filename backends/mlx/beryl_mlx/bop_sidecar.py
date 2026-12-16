"""Read-only Apple Silicon MLX runtime for Beryl `.bop` (BOP1) overthinking probes."""

from __future__ import annotations

from typing import Any, Optional, Sequence

import mlx.core as mx
import numpy as np

from beryl.probes import OverthinkProbe, OverthinkTracker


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

    @staticmethod
    def apply_logit_bias(
        logits: mx.array,
        biases: Sequence[float] | float,
        think_end_id: int,
    ) -> mx.array:
        """Add soft bias ONLY to `logits[..., think_end_id]`; returns `logits` untouched when 0."""
        vocab = int(logits.shape[-1])
        if think_end_id < 0 or think_end_id >= vocab:
            return logits
        if isinstance(biases, (int, float)):
            b = float(biases)
            if b == 0.0:
                return logits
            mask = (mx.arange(vocab, dtype=mx.int32) == think_end_id).astype(logits.dtype)
            return logits + mask * mx.array(b, dtype=logits.dtype)

        if not any(float(b) != 0.0 for b in biases):
            return logits
        rows = int(logits.shape[0])
        b_arr = np.zeros((rows,), dtype=np.float32)
        for i in range(min(rows, len(biases))):
            b_arr[i] = float(biases[i])
        b_mx = mx.array(b_arr, dtype=logits.dtype)
        col_mask = (mx.arange(vocab, dtype=mx.int32) == think_end_id).astype(logits.dtype)
        if logits.ndim == 2:
            return logits + b_mx[:, None] * col_mask[None, :]
        if logits.ndim == 3:
            return logits + b_mx[:, None, None] * col_mask[None, None, :]
        return logits

    def make_logits_processor(
        self,
        think_end_id: int,
        *,
        req_id: str = "default",
        think_start_id: Optional[int] = None,
        assume_in_think: bool = False,
    ):
        """Return an `mlx_lm.generate`-compatible `(tokens, logits) -> logits` processor."""
        def _processor(tokens: Any, logits: mx.array) -> mx.array:
            in_think = assume_in_think
            if think_start_id is not None and tokens is not None:
                ids = tokens.tolist() if hasattr(tokens, "tolist") else list(tokens)
                if ids and isinstance(ids[0], list):
                    ids = ids[0]
                ls, le = -1, -1
                for pos, tok in enumerate(ids):
                    if tok == think_start_id:
                        ls = pos
                    elif tok == think_end_id:
                        le = pos
                in_think = ls > le

            if not in_think:
                return logits
            scores = self.last_scores()
            if scores.size == 0:
                return logits
            bias = self.step_request(req_id, float(scores[-1]), in_think=True)
            return self.apply_logit_bias(logits, bias, think_end_id)

        return _processor
