"""Engine-agnostic `.bga` runtime sidecar for PyTorch, SGLang, and vLLM.

Key properties:
- Zero mutation of base model weights: loads a single `.bga` file via `beryl.load_bundle`.
- Exact mathematical parity with the Beryl FP32 oracle (`beryl.ops`) and CUDA/Metal backends:
  - Strict 0-ULP bitwise pass-through on disabled, stage-mismatched, or benign tokens.
  - Supports BGA1 (1 axis), BGA2 (1..4 linear axes), BGA3 (1..8 axes with per-axis
    linear projection or norm-preserving spherical geodesic rotation + stage gating +
    stateless cross-layer consensus + `BGA_FLAG_GATE_RELU` parity).
  - Supports embedded `BOP1` read-only overthinking probe observation with 0-ULP hidden states.
- CUDA Graph pointer invariance: `state_buf` and `token_gate_mask` reside in fixed-address
  GPU buffers updated in-place before replay with automatic padding tail zeroing.
- Tensor-parallel safety (`tp_size > 1`): rank-0 coefficient authority broadcast with full
  BGX3 cross-layer consensus support prevents threshold-boundary divergence across TP ranks.
"""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import threading
from typing import Any, Sequence

import numpy as np
import torch

from beryl.bundle import BerylBundle, load_bundle
from beryl.format import (
    BGA_FLAG_GATE_RELU,
    BGA_FLAG_HAS_DET,
    BGA_MAX_AXES_V3,
    AggGateSpec,
    AxisMode,
    BGASidecar,
    StageMask,
    TokenGate,
    compile_agg_cfg,
    load_bga,
    pack_axis_modes,
    pack_stage_masks,
)
from beryl_triton.bop_sidecar import OverthinkRuntimeSidecar
from beryl_triton.kernels import (
    _HAS_TRITON,
    _next_pow2,
    _spherical_coeffs_torch,
)
from beryl_triton.lowrank import BatchLowRankExecutor, resolve_decoder_sublayers

if _HAS_TRITON:
    from beryl_triton.kernels import (
        _bga3_apply_coeffs_inplace_kernel,
        _bga3_fused_inplace_kernel,
        _bga3_probe_coeffs_kernel,
    )


def _canonical_device(device: torch.device | str) -> torch.device:
    dev = torch.device(device)
    if dev.type == "cuda" and dev.index is None and torch.cuda.is_available():
        return torch.device("cuda", torch.cuda.current_device())
    return dev


def _is_cuda_graph_capturing(device: torch.device) -> bool:
    if device.type != "cuda":
        return False
    try:
        return bool(torch.cuda.is_current_stream_capturing())
    except Exception:
        return False


@dataclass
class BGATable:
    """Device-resident BGA v1/v2/v3 tensor table."""

    version: int
    n_layers: int
    n_embd: int
    n_axes: int
    flags: int
    gen: int
    axis_modes: list[AxisMode]
    axis_stage_masks: list[StageMask]
    agg_gates: list[AggGateSpec]
    params4: torch.Tensor       # [2*L, A, 4] float32
    dir_v: torch.Tensor         # [2*L, A, N] float32
    det_v: torch.Tensor | None  # [2*L, A, N] float32 or None
    agg_cfg: torch.Tensor       # [2*L, A, 4] float32: (flags_f, tap_mu, tap_inv_sd, agg_thresh)
    active_sites: list[bool]    # [2*L]
    residual_digest: str = ""

    @property
    def has_det(self) -> bool:
        return bool(self.flags & BGA_FLAG_HAS_DET) and self.det_v is not None

    @property
    def gate_relu(self) -> bool:
        return bool(self.flags & BGA_FLAG_GATE_RELU)

    @property
    def has_agg(self) -> bool:
        return len(self.agg_gates) > 0


def _table_from_sidecar(
    sc: BGASidecar,
    device: torch.device,
    *,
    cap_axes: int | None = None,
    allocate_det: bool = False,
) -> BGATable:
    stage_masks = (
        list(sc.axis_stage_masks)
        if sc.axis_stage_masks is not None
        else [StageMask.ALL] * sc.n_axes
    )
    agg_cfg_np, _ = compile_agg_cfg(sc, require_stateless=True)
    # A site is active if any axis steers (w != 0) OR serves as a read-only cross-layer tap.
    active = [
        bool(sc.active_sites[s] or np.any((agg_cfg_np[s, :, 0].astype(np.int32) & 1) != 0))
        for s in range(sc.n_sites)
    ]
    alloc_axes = max(sc.n_axes, int(cap_axes)) if cap_axes is not None else sc.n_axes
    if alloc_axes == sc.n_axes and (not allocate_det or sc.det_v is not None):
        params4_t = torch.from_numpy(sc.params4).to(device).contiguous()
        dir_t = torch.from_numpy(sc.dir_v).to(device).contiguous()
        det_t = torch.from_numpy(sc.det_v).to(device).contiguous() if sc.det_v is not None else None
        agg_t = torch.from_numpy(agg_cfg_np).to(device).contiguous()
    else:
        params4_t = torch.zeros((sc.n_sites, alloc_axes, 4), dtype=torch.float32, device=device)
        params4_t[:, : sc.n_axes, :].copy_(torch.from_numpy(sc.params4).to(device))
        dir_t = torch.zeros((sc.n_sites, alloc_axes, sc.n_embd), dtype=torch.float32, device=device)
        dir_t[:, : sc.n_axes, :].copy_(torch.from_numpy(sc.dir_v).to(device))
        det_t = torch.zeros((sc.n_sites, alloc_axes, sc.n_embd), dtype=torch.float32, device=device)
        det_src = sc.det_v if (sc.has_det and sc.det_v is not None) else sc.dir_v
        det_t[:, : sc.n_axes, :].copy_(torch.from_numpy(det_src).to(device))
        agg_t = torch.zeros((sc.n_sites, alloc_axes, 4), dtype=torch.float32, device=device)
        agg_t[:, : sc.n_axes, :].copy_(torch.from_numpy(agg_cfg_np).to(device))

    return BGATable(
        version=sc.version,
        n_layers=sc.n_layers,
        n_embd=sc.n_embd,
        n_axes=sc.n_axes,
        flags=int(sc.flags or 0),
        gen=sc.gen,
        axis_modes=list(sc.axis_modes),
        axis_stage_masks=stage_masks,
        agg_gates=list(sc.agg_gates),
        params4=params4_t,
        dir_v=dir_t,
        det_v=det_t,
        agg_cfg=agg_t,
        active_sites=active,
        residual_digest=sc.residual_digest(),
    )


def _empty_hot_reload_table(n_layers: int, n_embd: int, device: torch.device, cap_axes: int) -> BGATable:
    """Pre-allocate fixed-address device buffers for a tail-only `.bga` under `hot_reload=True`."""
    n_sites = 2 * n_layers
    return BGATable(
        version=3,
        n_layers=n_layers,
        n_embd=n_embd,
        n_axes=0,
        flags=0,
        gen=0,
        axis_modes=[],
        axis_stage_masks=[],
        agg_gates=[],
        params4=torch.zeros((n_sites, cap_axes, 4), dtype=torch.float32, device=device),
        dir_v=torch.zeros((n_sites, cap_axes, n_embd), dtype=torch.float32, device=device),
        det_v=torch.zeros((n_sites, cap_axes, n_embd), dtype=torch.float32, device=device),
        agg_cfg=torch.zeros((n_sites, cap_axes, 4), dtype=torch.float32, device=device),
        active_sites=[False] * n_sites,
        residual_digest="",
    )


def load_bga_tensor(path: str | Path, device: torch.device | str = "cuda") -> BGATable:
    """Load any BGA v1/v2/v3 file (including stateless BGX3 extensions) onto the target device."""
    sc = load_bga(path)
    dev = _canonical_device(device)
    return _table_from_sidecar(sc, dev)


class BGARuntimeSidecar:
    """Zero-weight-mutation BGA v1-v3 + BOP1 runtime sidecar with per-request gating and CUDA Graph safety."""

    def __init__(
        self,
        bga_path: str | Path,
        device: torch.device | str = "cuda",
        cuda_graph_safe: bool = True,
        *,
        per_request_gate: bool = False,
        default_gate: int = int(TokenGate.ENABLE),
        max_gate_tokens: int = 65536,
        telemetry: bool | None = None,
        hot_reload: bool | None = None,
    ) -> None:
        self.path = str(bga_path)
        self.device = _canonical_device(device)
        if hot_reload is None:
            hot_reload = os.environ.get("BERYL_BGA_HOT_RELOAD", "0").strip().lower() in (
                "1",
                "true",
                "yes",
                "on",
            )
        self.hot_reload = bool(hot_reload)
        self.bundle: BerylBundle = load_bundle(
            bga_path,
            require_stateless=True,
        )
        self.n_layers = self.bundle.n_layers
        self.n_embd = self.bundle.n_embd
        self.n_sites = 2 * self.n_layers
        self.max_gate_tokens = max(1024, int(max_gate_tokens))

        if self.hot_reload:
            self._cap_axes = BGA_MAX_AXES_V3
            self.table: BGATable | None = (
                _table_from_sidecar(
                    self.bundle.sidecar,
                    self.device,
                    cap_axes=self._cap_axes,
                    allocate_det=True,
                )
                if self.bundle.sidecar is not None
                else _empty_hot_reload_table(self.n_layers, self.n_embd, self.device, self._cap_axes)
            )
        else:
            self.table = (
                _table_from_sidecar(self.bundle.sidecar, self.device)
                if self.bundle.sidecar is not None
                else None
            )
            self._cap_axes = self.table.n_axes if self.table is not None else 0

        self.bop: OverthinkRuntimeSidecar | None = (
            OverthinkRuntimeSidecar(self.bundle.bop, device=self.device, max_tokens=self.max_gate_tokens)
            if self.bundle.bop is not None
            else None
        )
        self.lowrank: BatchLowRankExecutor | None = (
            BatchLowRankExecutor(self.bundle.lowrank, device=self.device, max_tokens=self.max_gate_tokens)
            if self.bundle.lowrank is not None
            else None
        )
        self.enabled = True
        self.cuda_graph_safe = cuda_graph_safe
        self.per_request_gate = bool(per_request_gate)
        self.default_gate = int(default_gate)
        if telemetry is None:
            telemetry = os.environ.get("BERYL_TELEMETRY", "0").strip().lower() in ("1", "true", "yes", "on")
        self.telemetry_enabled = bool(telemetry)

        self._block_n = _next_pow2(self.n_embd)
        self._num_warps = 8 if self._block_n >= 4096 else 4
        self.use_triton = (
            self.table is not None
            and _HAS_TRITON
            and self.device.type == "cuda"
            and os.environ.get("BERYL_USE_TRITON", "1") != "0"
            and 1 <= self._cap_axes <= BGA_MAX_AXES_V3
        )

        if self.hot_reload:
            # Expose all 2*L sites as hookable so CUDA Graphs remain stable across reloads.
            self.active_sites: list[bool] = [True] * self.n_sites
        else:
            self.active_sites = [
                bool(
                    (self.table is not None and self.table.active_sites[s])
                    or (self.bop is not None and self.bop.site_active(s))
                    or (self.lowrank is not None and self.lowrank.site_active(s))
                )
                for s in range(self.n_sites)
            ]

        if self.table is not None:
            self._p4_sites = [self.table.params4[s] for s in range(self.n_sites)]
            self._dir_sites = [self.table.dir_v[s] for s in range(self.n_sites)]
            self._det_sites = (
                [self.table.det_v[s] for s in range(self.n_sites)]
                if self.table.det_v is not None and (self.hot_reload or self.table.has_det)
                else None
            )
            self._agg_cfg_sites = [self.table.agg_cfg[s] for s in range(self.n_sites)]
            self.agg_accum_buf = torch.zeros(
                (self.max_gate_tokens, self._cap_axes), dtype=torch.float32, device=self.device
            )
            self.telemetry_buf = torch.zeros(
                (self.n_sites, self._cap_axes + 2), dtype=torch.int64, device=self.device
            )
            self._tel_sites = [self.telemetry_buf[s] for s in range(self.n_sites)]
            self._coeff_scratch = torch.zeros(
                (4096, self._cap_axes * 2), dtype=torch.float32, device=self.device
            )
        else:
            self._p4_sites = []
            self._dir_sites = []
            self._det_sites = None
            self._agg_cfg_sites = []
            self.agg_accum_buf = torch.zeros((1, 1), dtype=torch.float32, device=self.device)
            self.telemetry_buf = torch.zeros((self.n_sites, 2), dtype=torch.int64, device=self.device)
            self._tel_sites = [self.telemetry_buf[s] for s in range(self.n_sites)]
            self._coeff_scratch = torch.zeros((1, 1), dtype=torch.float32, device=self.device)

        # Fixed-address GPU state and token_gate buffers.
        self.state_buf = torch.zeros((2,), dtype=torch.int32, device=self.device)
        self.token_gate_mask = torch.zeros((self.max_gate_tokens,), dtype=torch.int32, device=self.device)
        self._last_gate_dirty = 0
        self._sync_state_buf()
        self._handles: list[Any] = []
        self._reload_lock = threading.RLock()
        self._file_stat: tuple[int, int] | None = self._stat_file()
        self._last_failed_stat: tuple[int, int] | None = None

    def _stat_file(self) -> tuple[int, int] | None:
        try:
            st = os.stat(self.path)
            return int(st.st_mtime_ns), int(st.st_size)
        except OSError:
            return None

    def _warn_reload(self, cur_stat: tuple[int, int] | None, reason: str) -> None:
        if cur_stat is None or cur_stat != self._last_failed_stat:
            print(f"[beryl-triton] hot-reload skipped for {self.path}: {reason}", flush=True)
            self._last_failed_stat = cur_stat

    def _stage_table_tensors(
        self,
        sc: BGASidecar,
        agg_cfg_np: np.ndarray,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        p4_t = torch.from_numpy(sc.params4).to(self.device)
        dir_t = torch.from_numpy(sc.dir_v).to(self.device)
        det_src = sc.det_v if (sc.has_det and sc.det_v is not None) else sc.dir_v
        det_t = torch.from_numpy(det_src).to(self.device)
        agg_t = torch.from_numpy(agg_cfg_np).to(self.device)
        return p4_t, dir_t, det_t, agg_t

    def _apply_table_inplace(
        self,
        sc: BGASidecar | None,
        staged: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None,
        agg_cfg_np: np.ndarray | None,
    ) -> None:
        if self.table is None:
            return
        if sc is not None:
            assert staged is not None and agg_cfg_np is not None
            p4_t, dir_t, det_t, agg_t = staged
            n_ax = sc.n_axes
            self.table.params4[:, :n_ax, :].copy_(p4_t)
            if n_ax < self._cap_axes:
                self.table.params4[:, n_ax:, :].zero_()
            self.table.dir_v[:, :n_ax, :].copy_(dir_t)
            if n_ax < self._cap_axes:
                self.table.dir_v[:, n_ax:, :].zero_()
            if self.table.det_v is not None:
                self.table.det_v[:, :n_ax, :].copy_(det_t)
                if n_ax < self._cap_axes:
                    self.table.det_v[:, n_ax:, :].zero_()
            self.table.agg_cfg[:, :n_ax, :].copy_(agg_t)
            if n_ax < self._cap_axes:
                self.table.agg_cfg[:, n_ax:, :].zero_()

            stage_masks = (
                list(sc.axis_stage_masks)
                if sc.axis_stage_masks is not None
                else [StageMask.ALL] * n_ax
            )
            self.table.version = sc.version
            self.table.n_axes = n_ax
            self.table.flags = int(sc.flags or 0)
            self.table.gen = sc.gen
            self.table.axis_modes = list(sc.axis_modes)
            self.table.axis_stage_masks = stage_masks
            self.table.agg_gates = list(sc.agg_gates)
            self.table.active_sites = [
                bool(sc.active_sites[s] or np.any((agg_cfg_np[s, :, 0].astype(np.int32) & 1) != 0))
                for s in range(self.n_sites)
            ]
            self.table.residual_digest = sc.residual_digest()
        else:
            self.table.params4.zero_()
            self.table.dir_v.zero_()
            if self.table.det_v is not None:
                self.table.det_v.zero_()
            self.table.agg_cfg.zero_()
            self.table.n_axes = 0
            self.table.flags = 0
            self.table.axis_modes = []
            self.table.axis_stage_masks = []
            self.table.agg_gates = []
            self.table.active_sites = [False] * self.n_sites
            self.table.residual_digest = ""

    @torch.no_grad()
    def maybe_reload(self, *, allow_residual_change: bool = True) -> bool:
        """CUDA-Graph-safe atomic in-place reload when the backing `.bga` file changes on disk.

        Preserves every fixed-address device tensor `.data_ptr()` (`params4`, `dir_v`, `det_v`,
        `agg_cfg`, `agg_accum_buf`, `telemetry_buf`, `_coeff_scratch`, `state_buf`, `bop`, `lowrank`).
        When `allow_residual_change=False`, defers residual-mutating reloads while requests remain
        in flight, while permitting read-only `BOP1` updates when `residual_digest` is unchanged.
        Fails closed with full rollback on corrupt files, geometry/topology changes, or partial errors.
        """
        if not self.hot_reload or _is_cuda_graph_capturing(self.device):
            return False

        with self._reload_lock:
            cur_stat = self._stat_file()
            if cur_stat is None or cur_stat == self._file_stat:
                return False

            try:
                new_bundle = load_bundle(self.path, require_stateless=True)
            except Exception as exc:
                self._warn_reload(cur_stat, str(exc))
                return False

            if new_bundle.n_layers != self.n_layers or new_bundle.n_embd != self.n_embd:
                self._warn_reload(
                    cur_stat,
                    f"geometry mismatch: got ({new_bundle.n_layers}, {new_bundle.n_embd}), "
                    f"expected ({self.n_layers}, {self.n_embd})",
                )
                return False

            if not allow_residual_change and (
                new_bundle.residual_digest != self.bundle.residual_digest
                or new_bundle.is_stage_sensitive != self.bundle.is_stage_sensitive
            ):
                # Defer residual reload until in-flight requests drain so KV/stage semantics stay coherent.
                return False

            # Atomic pre-validation before mutating any device tensor.
            new_sc = new_bundle.sidecar
            new_agg_cfg_np: np.ndarray | None = None
            staged_new: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None
            if new_sc is not None:
                if self.table is None or new_sc.n_axes > self._cap_axes:
                    self._warn_reload(
                        cur_stat,
                        f"axes={new_sc.n_axes} exceeds pre-allocated capacity {self._cap_axes}",
                    )
                    return False
                try:
                    new_agg_cfg_np, _ = compile_agg_cfg(new_sc, require_stateless=True)
                    staged_new = self._stage_table_tensors(new_sc, new_agg_cfg_np)
                except Exception as exc:
                    self._warn_reload(cur_stat, f"table staging failed: {exc}")
                    return False

            if (self.bop is None) != (new_bundle.bop is None):
                self._warn_reload(
                    cur_stat,
                    "cannot add or remove BOP1 component in-place without reallocating buffers",
                )
                return False
            if self.bop is not None and new_bundle.bop is not None:
                ok_bop, bop_reason = self.bop.can_update_inplace(new_bundle.bop)
                if not ok_bop:
                    self._warn_reload(cur_stat, bop_reason)
                    return False

            if (self.lowrank is None) != (new_bundle.lowrank is None):
                self._warn_reload(
                    cur_stat,
                    "cannot add or remove BRL1 component in-place without reallocating buffers",
                )
                return False
            if self.lowrank is not None and new_bundle.lowrank is not None:
                ok_lr, lr_reason = self.lowrank.can_update_inplace(new_bundle.lowrank)
                if not ok_lr:
                    self._warn_reload(cur_stat, lr_reason)
                    return False

            old_bundle = self.bundle
            try:
                self._apply_table_inplace(new_sc, staged_new, new_agg_cfg_np)
                if self.bop is not None and new_bundle.bop is not None:
                    if not self.bop.update_inplace(new_bundle.bop):
                        raise RuntimeError("BOP1 update_inplace rejected update")
                if self.lowrank is not None and new_bundle.lowrank is not None:
                    if not self.lowrank.update_inplace(new_bundle.lowrank):
                        raise RuntimeError("BRL1 update_inplace rejected update")
                self.bundle = new_bundle
                self._sync_state_buf()
            except Exception as exc:
                # Full atomic rollback from `old_bundle` so device tensors and metadata never diverge.
                old_sc = old_bundle.sidecar
                if old_sc is not None:
                    old_agg_np, _ = compile_agg_cfg(old_sc, require_stateless=True)
                    staged_old = self._stage_table_tensors(old_sc, old_agg_np)
                    self._apply_table_inplace(old_sc, staged_old, old_agg_np)
                else:
                    self._apply_table_inplace(None, None, None)
                if self.bop is not None and old_bundle.bop is not None:
                    self.bop.update_inplace(old_bundle.bop)
                if self.lowrank is not None and old_bundle.lowrank is not None:
                    self.lowrank.update_inplace(old_bundle.lowrank)
                self.bundle = old_bundle
                self._sync_state_buf()
                self._warn_reload(cur_stat, f"atomic reload rolled back: {exc}")
                return False

            self._file_stat = cur_stat
            self._last_failed_stat = None
            return True

    @property
    def has_residual(self) -> bool:
        return self.table is not None and self.table.n_axes > 0

    @property
    def has_bop(self) -> bool:
        return self.bop is not None

    @property
    def has_lowrank(self) -> bool:
        return self.lowrank is not None

    @property
    def is_stage_sensitive(self) -> bool:
        return self.bundle.is_stage_sensitive

    @property
    def residual_digest(self) -> str | None:
        return self.bundle.residual_digest

    def site_active(self, site: int) -> bool:
        return 0 <= site < self.n_sites and self.active_sites[site]

    def _encode_state(self) -> int:
        if self.table is None or self.table.n_axes <= 0:
            return 0
        val = 1 if self.enabled else 0
        if self.table.has_det:
            val |= 1 << 1
        if self.per_request_gate:
            val |= 1 << 2
        if self.table.gate_relu:
            val |= 1 << 3
        val |= (int(self.table.n_axes) & 0xFF) << 8
        val |= (pack_axis_modes(self.table.axis_modes) & 0xFFFF) << 16
        # Pack as signed 32-bit int for torch.int32 fill_.
        if val >= 0x80000000:
            val -= 0x100000000
        return val

    def _encode_stage_masks(self) -> int:
        if self.table is None or self.table.n_axes <= 0:
            return 0x77777777
        val = pack_stage_masks(self.table.axis_stage_masks, self.table.n_axes)
        if val >= 0x80000000:
            val -= 0x100000000
        return val

    def _sync_state_buf(self) -> None:
        if _is_cuda_graph_capturing(self.device):
            return
        self.state_buf[0] = self._encode_state()
        self.state_buf[1] = self._encode_stage_masks()

    def set_enabled(self, on: bool) -> None:
        self.enabled = bool(on)
        self._sync_state_buf()

    def set_per_request(self, on: bool) -> None:
        self.per_request_gate = bool(on)
        self._sync_state_buf()

    def reset_telemetry(self) -> None:
        """Zero all fixed-address per-site / per-axis firing counters."""
        self.telemetry_buf.zero_()

    def get_telemetry(self, *, top_k: int = 16) -> dict[str, Any]:
        """Snapshot exact runtime token/site/axis firing counts from device memory."""
        counts = self.telemetry_buf.detach().to("cpu").numpy()
        n_sites = counts.shape[0]
        n_axes = self.table.n_axes if self.table is not None else 0
        total_evals = int(counts[:, 0].sum())
        total_fired = int(counts[:, 1].sum())
        axis_totals = [int(counts[:, 2 + a].sum()) for a in range(n_axes)]
        site_rows: list[dict[str, Any]] = []
        for s in range(n_sites):
            ev = int(counts[s, 0])
            fd = int(counts[s, 1])
            if ev == 0 and fd == 0:
                continue
            site_rows.append(
                {
                    "site": s,
                    "layer": s // 2,
                    "sublayer": "attn" if (s % 2 == 0) else "ffn",
                    "evaluated_tokens": ev,
                    "fired_tokens": fd,
                    "fire_rate": (fd / ev) if ev > 0 else 0.0,
                    "axis_fired": [int(counts[s, 2 + a]) for a in range(n_axes)],
                }
            )
        hot_sites = sorted(site_rows, key=lambda r: (r["fire_rate"], r["fired_tokens"]), reverse=True)[:top_k]
        return {
            "telemetry_enabled": self.telemetry_enabled,
            "n_layers": self.n_layers,
            "n_axes": n_axes,
            "has_bop": self.has_bop,
            "residual_digest": self.residual_digest,
            "active_sites": sum(1 for x in self.active_sites if x),
            "total_token_site_evals": total_evals,
            "total_token_site_fires": total_fired,
            "token_site_fire_rate": (total_fired / total_evals) if total_evals > 0 else 0.0,
            "axis_fires": axis_totals,
            "axis_fire_rates": [(c / total_evals) if total_evals > 0 else 0.0 for c in axis_totals],
            "top_sites": hot_sites,
        }

    def update_token_gate(
        self,
        gate_values: Sequence[int],
        *,
        total_rows: int | None = None,
    ) -> int:
        """Update fixed-address `token_gate_mask` in-place and zero CUDA Graph padding tail.

        Each entry is a bitmask: bit 0 = GATE_ENABLE, bit 1 = GATE_IN_THINK.
        Plain 0/1 values remain fully valid (1 == GATE_ENABLE).
        """
        if _is_cuda_graph_capturing(self.device):
            return 0
        if len(gate_values) > self.max_gate_tokens:
            raise RuntimeError(
                f"Beryl token_gate batch size ({len(gate_values)}) exceeds max_gate_tokens={self.max_gate_tokens}"
            )
        n = len(gate_values)
        clear_to = min(max(n, int(total_rows or 0), self._last_gate_dirty), self.max_gate_tokens)
        if clear_to <= 0:
            return 0
        vals = [int(gate_values[i]) & 0xFF for i in range(n)]
        if clear_to > n:
            vals.extend([0] * (clear_to - n))
        # Synchronous copy_ uses PyTorch's stream-tracked staging allocator so subsequent
        # CPU updates never overwrite an in-flight H2D DMA buffer.
        self.token_gate_mask[:clear_to].copy_(torch.tensor(vals, dtype=torch.int32))
        self._last_gate_dirty = n
        return n

    def _apply_torch_fallback(
        self,
        y2d: torch.Tensor,
        site: int,
        *,
        gate_offset: int = 0,
        tp_size: int = 1,
        tp_rank: int = 0,
        tp_group: Any = None,
        all_reduce_fn: Any = None,
        tp_sync_mode: str = "rank0_coeff",
        is_sp: bool = False,
    ) -> torch.Tensor:
        if self.table is None or self.table.n_axes <= 0:
            return y2d
        t_rows = y2d.shape[0]
        if t_rows == 0 or not self.enabled:
            return y2d
        dev = y2d.device
        p4 = self._p4_sites[site].to(dev) if self._p4_sites[site].device != dev else self._p4_sites[site]
        dv = self._dir_sites[site].to(dev) if self._dir_sites[site].device != dev else self._dir_sites[site]
        detv = (
            (self._det_sites[site].to(dev) if self._det_sites[site].device != dev else self._det_sites[site])
            if (self.table.has_det and self._det_sites is not None)
            else None
        )

        gate_vals: torch.Tensor | None = None
        if self.per_request_gate:
            g_mask = self.token_gate_mask.to(dev) if self.token_gate_mask.device != dev else self.token_gate_mask
            gate_vals = torch.zeros((t_rows,), dtype=torch.int32, device=dev)
            if gate_offset < g_mask.shape[0]:
                take = min(t_rows, int(g_mask.shape[0]) - gate_offset)
                gate_vals[:take] = g_mask[gate_offset : gate_offset + take]

        n_axes = self.table.n_axes
        gate_relu = self.table.gate_relu
        need_sync = (not is_sp) and tp_size > 1 and tp_sync_mode not in ("none", "sp_local")
        if need_sync and tp_sync_mode != "rank0_coeff":
            raise ValueError(
                f"Unsupported tp_sync_mode {tp_sync_mode!r}; signed steering coefficients "
                "require 'rank0_coeff' (all-reduce MAX drops negative linear/spherical updates)."
            )
        is_authority = (not need_sync) or (tp_rank == 0)

        agg_cfg = self._agg_cfg_sites[site].to(dev) if self._agg_cfg_sites[site].device != dev else self._agg_cfg_sites[site]
        has_agg = self.table.has_agg
        agg_acc = self.agg_accum_buf.to(dev) if (has_agg and self.agg_accum_buf.device != dev) else self.agg_accum_buf

        coeffs = torch.zeros((t_rows, n_axes * 2), dtype=torch.float32, device=dev)
        any_enabled = gate_vals is None or bool(torch.any((gate_vals & 1) != 0).item())
        if is_authority and any_enabled:
            y_mod = y2d.to(torch.float32).clone()
            g_eff = gate_vals if gate_vals is not None else torch.ones((t_rows,), dtype=torch.int32, device=dev)
            in_prefill = (g_eff & int(TokenGate.IN_PREFILL)) != 0
            in_think = (g_eff & int(TokenGate.IN_THINK)) != 0
            in_answer = ((g_eff & int(TokenGate.IN_ANSWER)) != 0) | (~in_prefill & ~in_think)
            for a in range(n_axes):
                w = float(p4[a, 0].item())
                agg_flags = int(agg_cfg[a, 0].item()) if has_agg else 0
                is_tap = (agg_flags & 1) != 0
                if w == 0.0 and not is_tap:
                    continue
                mode = self.table.axis_modes[a]
                smask = int(self.table.axis_stage_masks[a])
                c_mean = p4[a, 1]
                fl = p4[a, 2]
                th = p4[a, 3]

                stage_ok = (g_eff & int(TokenGate.ENABLE)) != 0
                if mode.think_only:
                    stage_ok = stage_ok & in_think
                if smask != int(StageMask.ALL):
                    st_ext = torch.zeros((t_rows,), dtype=torch.bool, device=dev)
                    if smask & int(StageMask.PREFILL):
                        st_ext = st_ext | in_prefill
                    if smask & int(StageMask.THINK):
                        st_ext = st_ext | in_think
                    if smask & int(StageMask.ANSWER):
                        st_ext = st_ext | in_answer
                    stage_ok = stage_ok & st_ext

                if not bool(torch.any(stage_ok).item()):
                    continue

                probe_v = detv[a] if detv is not None else dv[a]
                if detv is not None or is_tap:
                    dot_d = torch.matmul(y_mod, probe_v)
                else:
                    dot_d = torch.zeros((t_rows,), dtype=torch.float32, device=dev)

                fired = (
                    ((dot_d > th) & stage_ok)
                    if (detv is not None and w != 0.0)
                    else (stage_ok if w != 0.0 else torch.zeros((t_rows,), dtype=torch.bool, device=dev))
                )

                if has_agg:
                    take_acc = min(t_rows, self.max_gate_tokens)
                    if is_tap:
                        is_first = (agg_flags & 2) != 0
                        prev_acc = (
                            torch.zeros((take_acc,), dtype=torch.float32, device=dev)
                            if is_first
                            else agg_acc[:take_acc, a].clone()
                        )
                        tap_mu = agg_cfg[a, 1]
                        tap_inv_sd = agg_cfg[a, 2]
                        if float(tap_inv_sd.item()) < 0.0:
                            delta = (dot_d[:take_acc] > tap_mu).to(torch.float32)
                        else:
                            delta = (dot_d[:take_acc] - tap_mu) * tap_inv_sd
                        new_acc = torch.where(stage_ok[:take_acc], prev_acc + delta, prev_acc)
                        agg_acc[:take_acc, a] = new_acc
                    if (agg_flags & 4) != 0:
                        agg_th = agg_cfg[a, 3]
                        acc_cur = torch.zeros((t_rows,), dtype=torch.float32, device=dev)
                        acc_cur[:take_acc] = agg_acc[:take_acc, a]
                        fired = fired & (acc_cur > agg_th)

                if w == 0.0 or not bool(torch.any(fired).item()):
                    continue

                dot_r = torch.matmul(y_mod, dv[a])
                if mode.is_spherical:
                    tot_y2 = torch.sum(y_mod * y_mod, dim=-1)
                    sig = dot_d if detv is not None else dot_r
                    excess = torch.maximum(sig - c_mean, fl) if gate_relu else (sig - c_mean)
                    raw_theta = w * excess
                    valid, alpha, gamma = _spherical_coeffs_torch(dot_r, tot_y2, raw_theta)
                    active = fired & valid
                    da = torch.where(active, alpha - 1.0, torch.zeros_like(alpha))
                    dg = torch.where(active, gamma, torch.zeros_like(gamma))
                    coeffs[:, 2 * a + 0] = da
                    coeffs[:, 2 * a + 1] = dg
                    if bool(torch.any(active).item()):
                        y_mod[active] = (
                            alpha[active].unsqueeze(-1) * y_mod[active]
                            + gamma[active].unsqueeze(-1) * dv[a].unsqueeze(0)
                        )
                else:
                    excess = torch.maximum(dot_r - c_mean, fl) if gate_relu else (dot_r - c_mean)
                    c_vec = torch.where(fired, w * excess, torch.zeros_like(excess))
                    nz = c_vec != 0.0
                    coeffs[:, 2 * a + 1] = -c_vec
                    if bool(torch.any(nz).item()):
                        y_mod[nz] = y_mod[nz] - c_vec[nz].unsqueeze(-1) * dv[a].unsqueeze(0)

        if need_sync:
            if all_reduce_fn is not None:
                all_reduce_fn(coeffs, op="sum")
            else:
                import torch.distributed as dist

                dist.all_reduce(coeffs, op=dist.ReduceOp.SUM, group=tp_group)

        row_nz = torch.any(coeffs != 0.0, dim=1)
        if self.telemetry_enabled:
            gated_rows = (
                int(torch.sum((gate_vals & 1) != 0).item())
                if gate_vals is not None
                else int(t_rows)
            )
            self.telemetry_buf[site, 0] += gated_rows
            self.telemetry_buf[site, 1] += int(torch.sum(row_nz).item())
            for a in range(n_axes):
                a_nz = (coeffs[:, 2 * a + 0] != 0.0) | (coeffs[:, 2 * a + 1] != 0.0)
                self.telemetry_buf[site, 2 + a] += int(torch.sum(a_nz).item())
        if not bool(torch.any(row_nz).item()):
            return y2d
        idx = torch.nonzero(row_nz, as_tuple=False).squeeze(1)
        y_sub = y2d.index_select(0, idx).to(torch.float32)
        c_sub = coeffs.index_select(0, idx)
        for a in range(n_axes):
            da = c_sub[:, 2 * a + 0]
            dg = c_sub[:, 2 * a + 1]
            ma = (da != 0.0) | (dg != 0.0)
            if bool(torch.any(ma).item()):
                y_sub[ma] = (1.0 + da[ma]).unsqueeze(-1) * y_sub[ma] + dg[ma].unsqueeze(-1) * dv[a].unsqueeze(0)
        y2d.index_copy_(0, idx, y_sub.to(y2d.dtype))
        return y2d

    def configure_lowrank_batch(
        self,
        row_req_ids: Sequence[str | None],
        row_is_prompt_boundary: Sequence[bool],
        *,
        total_rows: int | None = None,
    ) -> None:
        """Configure per-row request slot and prompt-boundary flags for embedded `BRL1` execution."""
        if self.lowrank is None or _is_cuda_graph_capturing(self.device):
            return
        self.lowrank.configure_batch(row_req_ids, row_is_prompt_boundary, total_rows=total_rows)

    def finish_request(self, req_id: str) -> None:
        """Release all per-request state (`BOP1` tracker and `BRL1` route latch) upon request completion."""
        if self.bop is not None:
            self.bop.finish_request(req_id)
        if self.lowrank is not None:
            self.lowrank.finish_request(req_id)

    def apply_site(
        self,
        y: torch.Tensor,
        site: int,
        *,
        gate_offset: int = 0,
        tp_size: int = 1,
        tp_rank: int = 0,
        tp_group: Any = None,
        all_reduce_fn: Any = None,
        tp_sync_mode: str = "rank0_coeff",
        is_sp: bool = False,
    ) -> torch.Tensor:
        """Observe read-only `.bop` probe and apply BGA v1-v3 / BRL1 steering at `site` (0-ULP on bypass)."""
        if not self.enabled:
            return y

        # Read-only `.bop` observation NEVER mutates `y`.
        if self.bop is not None and self.bop.site_active(site):
            self.bop.observe_site(y, site)

        has_bga_site = self.table is not None and (
            self.table.active_sites[site] or (self.hot_reload and self.use_triton and y.is_cuda)
        )
        has_brl_site = self.lowrank is not None and self.lowrank.site_active(site)
        if not has_bga_site and not has_brl_site:
            return y

        orig_shape = y.shape
        n_embd = orig_shape[-1]
        if n_embd != self.n_embd:
            return y

        # Guarantee a shared-storage 2D view when possible; if outer dims are non-contiguous,
        # stage into a contiguous workspace and copy back ONLY so updates are never silently lost.
        needs_copy_back = False
        if y.ndim == 2 and y.stride(-1) == 1:
            y2d = y
        else:
            try:
                y2d = y.view(-1, n_embd)
                if y2d.data_ptr() != y.data_ptr() or y2d.stride(-1) != 1:
                    raise RuntimeError("non-aliasing or strided view")
            except RuntimeError:
                y2d = y.contiguous().view(-1, n_embd)
                needs_copy_back = True

        t_rows = y2d.shape[0]
        if t_rows == 0:
            return y
        if (has_bga_site and self.table is not None and self.table.has_agg) and t_rows > self.max_gate_tokens:
            raise RuntimeError(
                f"Beryl BGX3 batch rows ({t_rows}) exceed fixed consensus buffer max_gate_tokens={self.max_gate_tokens}"
            )

        if has_bga_site and self.table is not None:
            if self.use_triton and y2d.is_cuda and y2d.stride(-1) == 1 and y2d.device == self.device:
                det_ptr = self._det_sites[site] if self._det_sites is not None else self._dir_sites[site]
                has_agg_kernel = True if self.hot_reload else self.table.has_agg
                need_sync = (not is_sp) and tp_size > 1 and tp_sync_mode not in ("none", "sp_local")
                if not need_sync:
                    _bga3_fused_inplace_kernel[(t_rows,)](
                        y2d,
                        self._p4_sites[site],
                        self._dir_sites[site],
                        det_ptr,
                        self.state_buf,
                        self.token_gate_mask,
                        self._tel_sites[site],
                        self._agg_cfg_sites[site],
                        self.agg_accum_buf,
                        y2d.stride(0),
                        int(gate_offset),
                        self.max_gate_tokens,
                        HIDDEN_SIZE=n_embd,
                        MAX_AXES=self._cap_axes,
                        BLOCK_N=self._block_n,
                        TRACK_TELEMETRY=self.telemetry_enabled,
                        HAS_AGG=has_agg_kernel,
                        num_warps=self._num_warps,
                    )
                else:
                    cols = self._cap_axes * 2
                    if t_rows <= self._coeff_scratch.shape[0]:
                        coeffs = self._coeff_scratch[:t_rows, :cols]
                    else:
                        coeffs = torch.empty((t_rows, cols), dtype=torch.float32, device=self.device)

                    if tp_sync_mode != "rank0_coeff":
                        raise ValueError(
                            f"Unsupported tp_sync_mode {tp_sync_mode!r}; signed steering coefficients "
                            "require 'rank0_coeff' (all-reduce MAX drops negative linear/spherical updates)."
                        )
                    is_auth = tp_rank == 0
                    _bga3_probe_coeffs_kernel[(t_rows,)](
                        y2d,
                        self._p4_sites[site],
                        self._dir_sites[site],
                        det_ptr,
                        self.state_buf,
                        self.token_gate_mask,
                        coeffs,
                        self._agg_cfg_sites[site],
                        self.agg_accum_buf,
                        y2d.stride(0),
                        coeffs.stride(0),
                        int(gate_offset),
                        self.max_gate_tokens,
                        HIDDEN_SIZE=n_embd,
                        MAX_AXES=self._cap_axes,
                        BLOCK_N=self._block_n,
                        IS_AUTHORITY=is_auth,
                        HAS_AGG=has_agg_kernel,
                        num_warps=self._num_warps,
                    )
                    if all_reduce_fn is not None:
                        all_reduce_fn(coeffs, op="sum")
                    else:
                        import torch.distributed as dist

                        dist.all_reduce(coeffs, op=dist.ReduceOp.SUM, group=tp_group)

                    _bga3_apply_coeffs_inplace_kernel[(t_rows,)](
                        y2d,
                        self._dir_sites[site],
                        self.state_buf,
                        coeffs,
                        self._tel_sites[site],
                        y2d.stride(0),
                        coeffs.stride(0),
                        HIDDEN_SIZE=n_embd,
                        MAX_AXES=self._cap_axes,
                        BLOCK_N=self._block_n,
                        TRACK_TELEMETRY=self.telemetry_enabled,
                        num_warps=self._num_warps,
                    )
            else:
                y2d = self._apply_torch_fallback(
                    y2d,
                    site,
                    gate_offset=gate_offset,
                    tp_size=tp_size,
                    tp_rank=tp_rank,
                    tp_group=tp_group,
                    all_reduce_fn=all_reduce_fn,
                    tp_sync_mode=tp_sync_mode,
                    is_sp=is_sp,
                )

        if has_brl_site and self.lowrank is not None:
            need_lr_sync = (not is_sp) and tp_size > 1 and tp_sync_mode not in ("none", "sp_local")
            y2d = self.lowrank.apply_site(
                y2d,
                site,
                default_token_gate=self.token_gate_mask[int(gate_offset) : int(gate_offset) + t_rows],
                per_request_gate=self.per_request_gate,
                tp_size=(tp_size if need_lr_sync else 1),
                tp_rank=tp_rank,
                tp_group=tp_group,
                all_reduce_fn=all_reduce_fn,
            )

        if needs_copy_back:
            y_view = y2d.view(orig_shape)
            if _is_cuda_graph_capturing(y.device):
                y.copy_(y_view)
            else:
                int_dt = (
                    torch.int16
                    if y.element_size() == 2
                    else (torch.int32 if y.element_size() == 4 else None)
                )
                changed = (
                    not torch.equal(y_view.view(int_dt), y.view(int_dt))
                    if int_dt is not None
                    else not torch.equal(y_view, y)
                )
                if changed:
                    y.copy_(y_view)
            return y
        return y2d.view(orig_shape) if y2d.data_ptr() != y.data_ptr() else y

    def attach_hf_layers(self, layers: Sequence[Any]) -> int:
        """Attach BGA / BOP / BRL1 forward hooks to any list of HuggingFace decoder layers.

        Inspects Gemma 2/3/4 `post_attention_layernorm` / `post_feedforward_layernorm` first so
        interventions always sit right before residual addition, falling back to `linear_attn` /
        `self_attn` for half=0 and `mlp` / `block_sparse_moe` for half=1.
        """
        if len(layers) != self.n_layers:
            raise ValueError(f"Layer mismatch: model has {len(layers)}, sidecar has {self.n_layers}")
        attached = 0
        for l_idx, layer in enumerate(layers):
            attn_mod, mlp_mod = resolve_decoder_sublayers(layer)
            if attn_mod is not None and self.site_active(2 * l_idx):
                site0 = 2 * l_idx

                def _make_attn_hook(s: int):
                    def _hook(_mod, _inp, out):
                        if isinstance(out, tuple):
                            return (self.apply_site(out[0], s),) + out[1:]
                        return self.apply_site(out, s)
                    return _hook

                self._handles.append(attn_mod.register_forward_hook(_make_attn_hook(site0)))
                attached += 1

            if mlp_mod is not None and self.site_active(2 * l_idx + 1):
                site1 = 2 * l_idx + 1

                def _make_mlp_hook(s: int):
                    def _hook(_mod, _inp, out):
                        if isinstance(out, tuple):
                            return (self.apply_site(out[0], s),) + out[1:]
                        return self.apply_site(out, s)
                    return _hook

                self._handles.append(mlp_mod.register_forward_hook(_make_mlp_hook(site1)))
                attached += 1
        return attached

    def remove(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()
