"""MLX runtime sidecar state for Beryl BGA v1-v3 (BGX3)."""

from __future__ import annotations

from contextvars import ContextVar
import hashlib
import os
from pathlib import Path
from typing import Optional

import mlx.core as mx
import numpy as np

from beryl.format import (
    BGA_FLAG_HAS_DET,
    BGASidecar,
    TokenGate,
    load_bga,
    pack_axis_modes,
    pack_stage_masks,
)

from .kernel import apply_site

# Per-request gate override (None = use sidecar default; 0 = 0-ULP bypass; 1 = enable).
_REQUEST_GATE: ContextVar[Optional[int]] = ContextVar("beryl_mlx_request_gate", default=None)
# Optional per-batch-row gate list for continuous batching (length B, entries 0 or 1).
_BATCH_ROW_GATES: ContextVar[Optional[tuple[int, ...]]] = ContextVar("beryl_mlx_batch_row_gates", default=None)
# Optional per-request stage override (e.g. IN_THINK when streaming inside <think>).
_REQUEST_IN_THINK: ContextVar[bool] = ContextVar("beryl_mlx_request_in_think", default=False)


def set_request_gate(gate: Optional[int]):
    """Set per-request Beryl gate (0 = bypass, 1 = active, None = default) in current context."""
    return _REQUEST_GATE.set(gate)


def reset_request_gate(token) -> None:
    _REQUEST_GATE.reset(token)


def get_request_gate() -> Optional[int]:
    return _REQUEST_GATE.get()


def set_batch_row_gates(gates: Optional[tuple[int, ...]]):
    """Set per-batch-row gates for continuous batching (each element 0 or 1)."""
    return _BATCH_ROW_GATES.set(gates)


def reset_batch_row_gates(token) -> None:
    _BATCH_ROW_GATES.reset(token)


def set_request_in_think(in_think: bool):
    return _REQUEST_IN_THINK.set(bool(in_think))


def reset_request_in_think(token) -> None:
    _REQUEST_IN_THINK.reset(token)


def build_agg_cfg_array(sidecar: BGASidecar) -> tuple[np.ndarray, bool]:
    """Compile BGX3 AggGateSpec list into dense [n_sites, n_axes, 4] float32 table."""
    n_sites = sidecar.n_sites
    n_axes = sidecar.n_axes
    cfg = np.zeros((n_sites, n_axes, 4), dtype=np.float32)
    if not sidecar.agg_gates:
        return cfg, False

    for g in sidecar.agg_gates:
        a = int(g.axis_id)
        taps = [int(s) for s in g.tap_sites.tolist()]
        first_tap = min(taps)
        for idx, s in enumerate(taps):
            f = 1 | (2 if s == first_tap else 0)
            cfg[s, a, 0] = float(f)
            cfg[s, a, 1] = float(g.tap_mu[idx])
            cfg[s, a, 2] = float(g.tap_inv_sd[idx])
        for s in range(first_tap, n_sites):
            f_prev = int(cfg[s, a, 0])
            cfg[s, a, 0] = float(f_prev | 4)
            cfg[s, a, 3] = float(g.agg_thresh)
    return cfg, True


class MLXBgaSidecar:
    """In-memory MLX sidecar holding GPU-resident BGA v1-v3 (BGX3) tables."""

    def __init__(
        self,
        sidecar: BGASidecar,
        *,
        path: Optional[str | Path] = None,
        default_enabled: bool = True,
        per_request: bool = False,
        force_pure: bool = False,
    ) -> None:
        self.path = Path(path) if path is not None else None
        self.default_enabled = bool(default_enabled)
        self.per_request = bool(per_request)
        self.force_pure = bool(force_pure)
        self._mtime: Optional[float] = None
        self._agg_state: Optional[mx.array] = None
        self._agg_rows: int = 0
        self._digest: str = ""
        self._load_sidecar_obj(sidecar)
        if self.path is not None and self.path.exists():
            self._mtime = self.path.stat().st_mtime

    @classmethod
    def from_file(
        cls,
        path: str | Path,
        *,
        default_enabled: bool = True,
        per_request: bool = False,
        force_pure: bool = False,
    ) -> "MLXBgaSidecar":
        p = Path(path)
        sidecar = load_bga(p)
        return cls(
            sidecar,
            path=p,
            default_enabled=default_enabled,
            per_request=per_request,
            force_pure=force_pure,
        )

    def _load_sidecar_obj(self, sidecar: BGASidecar) -> None:
        self.sidecar = sidecar
        self.version = sidecar.version
        self.n_layers = sidecar.n_layers
        self.n_embd = sidecar.n_embd
        self.n_axes = sidecar.n_axes
        self.n_sites = sidecar.n_sites
        self.flags = int(sidecar.flags or 0)
        self.axis_modes = pack_axis_modes(sidecar.axis_modes) if sidecar.version >= 3 else 0
        self.stage_masks = pack_stage_masks(sidecar.axis_stage_masks, self.n_axes)

        has_det = bool(self.flags & BGA_FLAG_HAS_DET) and sidecar.det_v is not None
        det_np = sidecar.det_v if has_det else sidecar.dir_v
        agg_cfg_np, use_agg = build_agg_cfg_array(sidecar)
        self.use_agg = use_agg

        self.params4 = mx.array(np.ascontiguousarray(sidecar.params4, dtype=np.float32))
        self.dir_v = mx.array(np.ascontiguousarray(sidecar.dir_v, dtype=np.float32))
        self.det_v = mx.array(np.ascontiguousarray(det_np, dtype=np.float32))
        self.agg_cfg = mx.array(np.ascontiguousarray(agg_cfg_np, dtype=np.float32))
        self.meta = mx.array(
            np.array(
                [
                    self.n_axes,
                    self.flags,
                    self.axis_modes,
                    self.stage_masks,
                    1 if self.use_agg else 0,
                    self.n_embd,
                ],
                dtype=np.uint32,
            )
        )

        # Precompute active sites (any axis with w != 0 OR BGX3 tap flag set).
        active = []
        for s in range(self.n_sites):
            w_act = bool(np.any(sidecar.params4[s, :, 0] != 0.0))
            t_act = bool(use_agg and np.any((agg_cfg_np[s, :, 0].astype(np.int32) & 1) != 0))
            active.append(w_act or t_act)
        self.active_sites = tuple(active)

        # Compact deterministic digest for KV/prefix cache salt isolation.
        h = hashlib.sha256()
        h.update(sidecar.params4.tobytes())
        h.update(sidecar.dir_v.tobytes())
        if det_np is not None:
            h.update(det_np.tobytes())
        h.update(agg_cfg_np.tobytes())
        h.update(f"{self.version}:{self.flags}:{self.axis_modes}:{self.stage_masks}".encode())
        self._digest = h.hexdigest()[:12]
        self._agg_state = None
        self._agg_rows = 0

    @property
    def digest(self) -> str:
        return self._digest

    def maybe_reload(self) -> bool:
        """Hot-reload the backing .bga file if mtime changed."""
        if self.path is None or not self.path.exists():
            return False
        mt = self.path.stat().st_mtime
        if self._mtime is not None and mt == self._mtime:
            return False
        sc = load_bga(self.path)
        if sc.n_layers != self.n_layers or sc.n_embd != self.n_embd:
            raise ValueError(
                f"Hot-reload shape mismatch: expected ({self.n_layers}, {self.n_embd}), "
                f"got ({sc.n_layers}, {sc.n_embd})"
            )
        self._load_sidecar_obj(sc)
        self._mtime = mt
        return True

    def effective_gate(self) -> int:
        if self.per_request:
            req = _REQUEST_GATE.get()
            if req is not None:
                return 1 if req else 0
        return 1 if self.default_enabled else 0

    def cache_salt(self, gate: Optional[int] = None) -> str:
        """Return deterministic KV/prefix cache isolation salt for current sidecar and gate."""
        g = self.effective_gate() if gate is None else (1 if gate else 0)
        if g == 0:
            return "__beryl_gate:0__"
        return f"__beryl_gate:1:{self._digest}__"

    def site_active(self, site: int) -> bool:
        return 0 <= site < self.n_sites and self.active_sites[site]

    def reset_forward(self) -> None:
        """Clear per-forward cross-layer BGX3 consensus accumulator before layer 0."""
        self._agg_state = None
        self._agg_rows = 0

    def _build_default_token_gate(self, shape: tuple[int, ...]) -> mx.array:
        """Build [rows] uint8 TokenGate for standard [B, T, N] or [T, N] MLX activations."""
        rows = int(np.prod(shape[:-1]))
        in_think = _REQUEST_IN_THINK.get()
        row_gates = _BATCH_ROW_GATES.get() if self.per_request else None
        if len(shape) == 3:
            bsz, seqlen, _ = shape
            if seqlen == 1:
                flag = int(TokenGate.ENABLE | (TokenGate.IN_THINK if in_think else TokenGate.IN_ANSWER))
                if row_gates is not None and len(row_gates) == bsz:
                    arr = np.array([flag if g else 0 for g in row_gates], dtype=np.uint8)
                    return mx.array(arr)
                return mx.full((rows,), flag, dtype=mx.uint8)
            # Prefill prompt: positions [0..T-2] are PREFILL; final position T-1 is the decision token.
            row_flags = np.full((bsz, seqlen), int(TokenGate.ENABLE | TokenGate.IN_PREFILL), dtype=np.uint8)
            last_flag = int(TokenGate.ENABLE | (TokenGate.IN_THINK if in_think else TokenGate.IN_ANSWER))
            row_flags[:, -1] = last_flag
            if row_gates is not None and len(row_gates) == bsz:
                for bi, g in enumerate(row_gates):
                    if not g:
                        row_flags[bi, :] = 0
            return mx.array(row_flags.reshape(-1))
        if rows == 1:
            flag = int(TokenGate.ENABLE | (TokenGate.IN_THINK if in_think else TokenGate.IN_ANSWER))
            return mx.full((1,), flag, dtype=mx.uint8)
        row_flags = np.full((rows,), int(TokenGate.ENABLE | TokenGate.IN_PREFILL), dtype=np.uint8)
        row_flags[-1] = int(TokenGate.ENABLE | (TokenGate.IN_THINK if in_think else TokenGate.IN_ANSWER))
        return mx.array(row_flags)

    def apply(
        self,
        x: mx.array,
        site: int,
        *,
        token_gate: Optional[mx.array] = None,
    ) -> mx.array:
        """Apply BGA/BGX3 steering at `site`, returning `x` untouched on 0-ULP bypass."""
        if not self.site_active(site):
            return x
        if token_gate is None:
            row_gates = _BATCH_ROW_GATES.get() if self.per_request else None
            if row_gates is not None:
                if not any(row_gates):
                    return x
            elif self.effective_gate() == 0:
                return x
        if x.shape[-1] != self.n_embd:
            return x

        rows = int(x.size // self.n_embd)
        if rows == 0:
            return x

        if token_gate is None:
            tg = self._build_default_token_gate(x.shape)
        else:
            tg = token_gate.astype(mx.uint8).reshape((rows,))

        if self._agg_state is None or self._agg_rows != rows:
            self._agg_state = mx.zeros((rows, self.n_axes), dtype=mx.float32)
            self._agg_rows = rows

        out, new_agg = apply_site(
            x,
            self.params4[site],
            self.dir_v[site],
            self.det_v[site],
            tg,
            self.agg_cfg[site],
            self._agg_state,
            self.meta,
            flags=self.flags,
            axis_modes=self.axis_modes,
            stage_masks=self.stage_masks,
            use_agg=self.use_agg,
            force_pure=self.force_pure,
        )
        if self.use_agg:
            self._agg_state = new_agg
        return out


def env_bool(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")
