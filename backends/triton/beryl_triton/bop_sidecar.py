"""Read-only PyTorch runtime for Beryl `.bop` (BOP1) overthinking probes.

Shared across SGLang, vLLM, and HuggingFace:
- Strictly read-only at tapped sublayer sites (`0-ULP` bitwise identical hidden states).
- Accumulates mean z-score `sum_i (dot(y, w_i) - mu_i) * inv_sd_i` per token row.
- Advances deterministic per-request `OverthinkTracker` strictly inside `<think>` and
  applies a bounded soft logit nudge ONLY to the `</think>` closing token ID.
"""

from __future__ import annotations

import os
from typing import Any, Sequence

import numpy as np
import torch

from beryl.probes import OverthinkProbe, OverthinkTracker


def resolve_think_token_ids(tokenizer: Any = None) -> tuple[int | None, int | None]:
    """Resolve `(<think>, </think>)` token IDs from env override or tokenizer vocab."""
    start_env = os.environ.get("BERYL_THINK_START_ID", "").strip()
    end_env = os.environ.get("BERYL_THINK_END_ID", "").strip()
    start_id = int(start_env) if start_env.isdigit() else None
    end_id = int(end_env) if end_env.isdigit() else None

    if tokenizer is not None and (start_id is None or end_id is None):
        def _lookup(tok_str: str) -> int | None:
            conv = getattr(tokenizer, "convert_tokens_to_ids", None)
            if callable(conv):
                tid = conv(tok_str)
                unk = getattr(tokenizer, "unk_token_id", None)
                if isinstance(tid, int) and tid >= 0 and tid != unk:
                    return tid
            enc = getattr(tokenizer, "encode", None)
            if callable(enc):
                try:
                    ids = enc(tok_str, add_special_tokens=False)
                except TypeError:
                    ids = enc(tok_str)
                if isinstance(ids, (list, tuple)) and len(ids) == 1:
                    return int(ids[0])
            return None

        if start_id is None:
            start_id = _lookup("<think>")
        if end_id is None:
            end_id = _lookup("</think>")
    return start_id, end_id


class OverthinkRuntimeSidecar:
    """Device-resident read-only `.bop` (BOP1) observer and soft `</think>` logit nudger."""

    def __init__(
        self,
        probe: OverthinkProbe,
        device: torch.device | str = "cuda",
        *,
        max_tokens: int = 65536,
    ) -> None:
        self.probe = probe
        self.device = torch.device(device)
        self.n_layers = probe.n_layers
        self.n_embd = probe.n_embd
        self.n_sites = 2 * probe.n_layers
        self.cfg = probe.cfg
        self.max_tokens = max(1024, int(max_tokens))

        self._site_probes: dict[int, tuple[torch.Tensor, float, float]] = {}
        active = [False] * self.n_sites
        for idx, sp in enumerate(probe.specs):
            site = 2 * int(sp.layer) + int(sp.half)
            vec = torch.from_numpy(probe.vecs[idx].copy()).to(device=self.device, dtype=torch.float32)
            self._site_probes[site] = (vec, float(sp.mu), float(sp.inv_sd))
            active[site] = True

        self.active_sites: list[bool] = active
        self.first_site: int = min(self._site_probes.keys())
        self.last_site: int = max(self._site_probes.keys())

        # Fixed-address device accumulator (CUDA Graph safe: zero allocations on hot path).
        self._scores = torch.zeros((self.max_tokens,), dtype=torch.float32, device=self.device)
        self._last_rows: int = 0
        self._trackers: dict[str, OverthinkTracker] = {}

    def site_active(self, site: int) -> bool:
        return 0 <= site < self.n_sites and self.active_sites[site]

    def validate_capacity(self, n_rows: int) -> None:
        """Fail closed if a batch exceeds the fixed-address GPU probe buffer capacity."""
        if int(n_rows) > self.max_tokens:
            raise RuntimeError(
                f"Beryl BOP1 batch rows ({n_rows}) exceed fixed probe capacity max_tokens={self.max_tokens}"
            )

    @torch.no_grad()
    def observe_site(self, y: torch.Tensor, site: int) -> None:
        """Read-only probe evaluation at `site`; guarantees `y` is 0-ULP untouched."""
        entry = self._site_probes.get(site)
        if entry is None:
            return
        if y.shape[-1] != self.n_embd:
            return
        y2d = y.reshape(-1, self.n_embd)
        rows = int(y2d.shape[0])
        if rows <= 0:
            return
        self.validate_capacity(rows)
        take = rows
        vec, mu, inv_sd = entry
        if vec.device != y2d.device:
            vec = vec.to(y2d.device)
        if self._scores.device != y2d.device:
            self._scores = self._scores.to(y2d.device)

        if site == self.first_site:
            self._scores[:take].zero_()
            self._last_rows = take
        else:
            self._last_rows = max(self._last_rows, take)

        dots = torch.matmul(y2d[:take].to(torch.float32), vec)
        self._scores[:take].add_((dots - mu) * inv_sd)

    def last_scores(self, n_rows: int | None = None) -> np.ndarray:
        """Return latest accumulated per-row z-scores as a host float32 array."""
        count = self._last_rows if n_rows is None else min(int(n_rows), self.max_tokens)
        if count <= 0:
            return np.zeros((0,), dtype=np.float32)
        return self._scores[:count].detach().to("cpu").numpy()

    def step_request(self, req_id: str, z_score: float, *, in_think: bool = True) -> float:
        """Advance per-request EMA tracker (strictly inside `<think>`) and return soft bias >= 0."""
        if not in_think:
            return 0.0
        tr = self._trackers.get(req_id)
        if tr is None:
            tr = OverthinkTracker()
            self._trackers[req_id] = tr
        return tr.step(float(z_score), self.cfg)

    def finish_request(self, req_id: str) -> None:
        """Release per-request tracker state upon completion to prevent slot leakage."""
        self._trackers.pop(req_id, None)

    def reset_all_trackers(self) -> None:
        self._trackers.clear()

    @staticmethod
    @torch.no_grad()
    def apply_logit_bias(
        logits: torch.Tensor,
        biases: Sequence[float] | float,
        think_end_id: int,
    ) -> torch.Tensor:
        """Add bounded soft bias ONLY to `logits[..., think_end_id]`; 0-ULP no-op when bias == 0."""
        if think_end_id < 0 or think_end_id >= logits.shape[-1]:
            return logits
        if isinstance(biases, (int, float)):
            b = float(biases)
            if b == 0.0:
                return logits
            logits[..., think_end_id] = logits[..., think_end_id] + b
            return logits

        if not any(float(b) != 0.0 for b in biases):
            return logits
        rows = min(len(biases), int(logits.shape[0]))
        for idx in range(rows):
            b = float(biases[idx])
            if b != 0.0:
                logits[idx, think_end_id] = logits[idx, think_end_id] + b
        return logits

    def make_logits_processor(
        self,
        think_end_id: int,
        *,
        req_id: str = "default",
        think_start_id: int | None = None,
        assume_in_think: bool = False,
    ):
        """Return a HuggingFace / vLLM compatible callable logits processor `(input_ids, logits) -> logits`."""
        def _processor(input_ids: Any, logits: torch.Tensor) -> torch.Tensor:
            in_think = assume_in_think
            if think_start_id is not None and input_ids is not None:
                ids = input_ids.tolist() if isinstance(input_ids, torch.Tensor) else list(input_ids)
                if ids and isinstance(ids[0], list):
                    ids = ids[0]
                last_start = -1
                last_end = -1
                for pos, tok in enumerate(ids):
                    if tok == think_start_id:
                        last_start = pos
                    elif tok == think_end_id:
                        last_end = pos
                in_think = last_start > last_end

            if not in_think or self._last_rows <= 0:
                return logits
            scores = self.last_scores()
            if scores.size == 0:
                return logits
            # Use the final position's accumulated z-score for autoregressive single-sequence generation.
            bias = self.step_request(req_id, float(scores[-1]), in_think=True)
            return self.apply_logit_bias(logits, bias, think_end_id)

        return _processor
