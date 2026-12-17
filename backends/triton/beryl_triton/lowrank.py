"""PyTorch & Triton fused runtime for `.bga` embedded `BRL1` low-rank residual blocks.

Implements:
- `LowRankSiteModule` & `LowRankRuntime`: eager, single-request (`batch_size == 1`), unpadded,
  fail-closed reference runtime with explicit `request_scope()` / `step_scope(phase, is_prompt_boundary)`
  lifecycle (never guesses phase from `seq_len > 1`), frozen inference-only baked `OP_ORTHO_ROT`
  buffers, FP32 accumulation with outer AMP autocast disabled, and `model_fingerprint` verification.
- Fused Triton in-place kernels (`OP_LOWRANK_SILU` and `OP_ORTHO_ROT`) with strict zero-copy
  `view(-1, D)` assertions and `torch.library.custom_op` registrations (`torch.ops.beryl.lowrank_silu_inplace`
  and `torch.ops.beryl.lowrank_orthorot_inplace`) for `torch.compile` and CUDA Graph capture.
"""

from __future__ import annotations

from contextlib import contextmanager
import math
from pathlib import Path
from typing import Iterator, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from beryl.bundle import load_bundle
from beryl.lowrank import (
    BRL_DTYPE_FP16,
    BRL_OP_LOWRANK_SILU,
    BRL_OP_ORTHO_ROT,
    BRL_UNVERIFIED_FINGERPRINT,
    LowRankAdapter,
    LowRankRouteProbe,
    LowRankWriteBlock,
    make_model_fingerprint,
    validate_lowrank_adapter,
)

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False

_ALLOWED_ACT_DTYPES = (torch.float16, torch.bfloat16, torch.float32)


def _next_pow2(n: int) -> int:
    p = 1
    while p < n:
        p <<= 1
    return p


if _HAS_TRITON:

    @triton.jit
    def _lowrank_silu_inplace_kernel(
        Y_ptr,       # [T, D] bf16/fp16/fp32
        B_ptr,       # [R, D] fp16/bf16/fp32
        BIAS_ptr,    # [R] fp32
        UT_ptr,      # [R, D] fp16/bf16/fp32
        GATE_ptr,    # [T] int32 (bit 0 = ENABLE)
        stride_yt,
        stride_bd,
        stride_ud,
        HIDDEN_SIZE: tl.constexpr,
        RANK: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        if (tl.load(GATE_ptr + row) & 1) == 0:
            return  # strict 0-ULP: zero adapter reads, zero Y writes

        offs = tl.arange(0, BLOCK_N)
        d_mask = offs < HIDDEN_SIZE
        row_ptr = Y_ptr + row * stride_yt + offs
        yf = tl.load(row_ptr, mask=d_mask, other=0.0).to(tl.float32)

        delta = tl.zeros((BLOCK_N,), dtype=tl.float32)
        for r in tl.static_range(RANK):
            b_row = tl.load(B_ptr + r * stride_bd + offs, mask=d_mask, other=0.0).to(tl.float32)
            bias_r = tl.load(BIAS_ptr + r)
            z_r = tl.sum(yf * b_row, axis=0) + bias_r
            z_r = z_r * tl.sigmoid(z_r)
            u_row = tl.load(UT_ptr + r * stride_ud + offs, mask=d_mask, other=0.0).to(tl.float32)
            delta += z_r * u_row

        tl.store(row_ptr, (yf + delta).to(Y_ptr.dtype.element_ty), mask=d_mask)

    @triton.jit
    def _lowrank_orthorot_inplace_kernel(
        Y_ptr,       # [T, D] bf16/fp16/fp32
        QT_ptr,      # [R, D] orthonormal rows (2-pass tiled kernel)
        M_ptr,       # [R, R] fp32 baked (R - I)
        GATE_ptr,    # [T] int32 (bit 0 = ENABLE)
        stride_yt,
        stride_qd,
        stride_mr,
        HIDDEN_SIZE: tl.constexpr,
        RANK: tl.constexpr,
        BLOCK_R: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        if (tl.load(GATE_ptr + row) & 1) == 0:
            return  # strict 0-ULP: zero adapter reads, zero Y writes

        r_offs = tl.arange(0, BLOCK_R)
        r_mask = r_offs < RANK

        p = tl.zeros((BLOCK_R,), dtype=tl.float32)
        for d0 in range(0, HIDDEN_SIZE, BLOCK_D):
            d_offs = d0 + tl.arange(0, BLOCK_D)
            d_mask = d_offs < HIDDEN_SIZE
            y_chunk = tl.load(Y_ptr + row * stride_yt + d_offs, mask=d_mask, other=0.0).to(tl.float32)
            q_chunk = tl.load(
                QT_ptr + r_offs[:, None] * stride_qd + d_offs[None, :],
                mask=r_mask[:, None] & d_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            p += tl.sum(q_chunk * y_chunk[None, :], axis=1)

        m_mat = tl.load(
            M_ptr + r_offs[:, None] * stride_mr + r_offs[None, :],
            mask=r_mask[:, None] & r_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        c = tl.sum(m_mat * p[None, :], axis=1)

        for d0 in range(0, HIDDEN_SIZE, BLOCK_D):
            d_offs = d0 + tl.arange(0, BLOCK_D)
            d_mask = d_offs < HIDDEN_SIZE
            y_ptr_chunk = Y_ptr + row * stride_yt + d_offs
            y_chunk = tl.load(y_ptr_chunk, mask=d_mask, other=0.0).to(tl.float32)
            q_chunk = tl.load(
                QT_ptr + r_offs[:, None] * stride_qd + d_offs[None, :],
                mask=r_mask[:, None] & d_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            delta_chunk = tl.sum(c[:, None] * q_chunk, axis=0)
            tl.store(y_ptr_chunk, (y_chunk + delta_chunk).to(Y_ptr.dtype.element_ty), mask=d_mask)


def _validate_inplace_y_and_gate(y: torch.Tensor, gate_buf: torch.Tensor) -> tuple[torch.Tensor, int, int]:
    """Fail-closed validation guaranteeing a shared-storage 2D view (never silently copies `y`)."""
    if not y.is_cuda:
        raise ValueError(f"y must be a CUDA tensor, got device={y.device}")
    if y.dtype not in _ALLOWED_ACT_DTYPES:
        raise ValueError(f"Unsupported activation dtype {y.dtype}; expected one of {_ALLOWED_ACT_DTYPES}")
    if y.ndim < 2:
        raise ValueError(f"y must have ndim >= 2 ([..., D]), got shape {tuple(y.shape)}")
    if y.stride(-1) != 1:
        raise ValueError(f"y must be contiguous along the last dimension (stride(-1) == 1), got strides={y.stride()}")
    d = int(y.shape[-1])
    if d <= 0:
        raise ValueError(f"Invalid hidden dimension D={d}")

    if y.ndim == 2:
        y2d = y
    else:
        try:
            y2d = y.view(-1, d)
        except RuntimeError as exc:
            raise ValueError(
                f"Cannot obtain zero-copy 2D view of y with shape={tuple(y.shape)}, strides={y.stride()}; "
                "in-place kernel refuses silent copies."
            ) from exc
        if y2d.data_ptr() != y.data_ptr() or y2d.stride(-1) != 1:
            raise ValueError("Zero-copy view invariant violated for y")

    t_rows = int(y2d.shape[0])
    if not gate_buf.is_cuda or gate_buf.device != y.device:
        raise ValueError(f"gate_buf must be on same CUDA device {y.device}, got {gate_buf.device}")
    if gate_buf.dtype != torch.int32:
        raise ValueError(f"gate_buf must have dtype torch.int32, got {gate_buf.dtype}")
    if gate_buf.ndim != 1 or int(gate_buf.shape[0]) != t_rows:
        raise ValueError(f"gate_buf shape must be ({t_rows},), got {tuple(gate_buf.shape)}")
    if not gate_buf.is_contiguous():
        raise ValueError("gate_buf must be contiguous")
    return y2d, t_rows, d


def _validate_2d_param(
    name: str,
    t: torch.Tensor,
    expected_shape: tuple[int, int],
    device: torch.device,
    allowed_dtypes: tuple[torch.dtype, ...],
) -> None:
    if not t.is_cuda or t.device != device:
        raise ValueError(f"{name} must be on CUDA device {device}, got {t.device}")
    if t.dtype not in allowed_dtypes:
        raise ValueError(f"{name} dtype {t.dtype} not in {allowed_dtypes}")
    if tuple(t.shape) != expected_shape:
        raise ValueError(f"{name} shape {tuple(t.shape)} != expected {expected_shape}")
    if t.stride(-1) != 1:
        raise ValueError(f"{name} must have contiguous last dim (stride(-1) == 1), got strides={t.stride()}")


def _validate_1d_param(name: str, t: torch.Tensor, expected_len: int, device: torch.device, dtype: torch.dtype) -> None:
    if not t.is_cuda or t.device != device:
        raise ValueError(f"{name} must be on CUDA device {device}, got {t.device}")
    if t.dtype != dtype:
        raise ValueError(f"{name} dtype {t.dtype} != {dtype}")
    if tuple(t.shape) != (expected_len,):
        raise ValueError(f"{name} shape {tuple(t.shape)} != ({expected_len},)")
    if not t.is_contiguous():
        raise ValueError(f"{name} must be contiguous")


_CUSTOM_OPS_REGISTERED = False


def _ensure_lowrank_custom_ops() -> None:
    global _CUSTOM_OPS_REGISTERED
    if _CUSTOM_OPS_REGISTERED:
        return
    if hasattr(torch.ops, "beryl") and hasattr(torch.ops.beryl, "lowrank_silu_inplace"):
        _CUSTOM_OPS_REGISTERED = True
        return

    @torch.library.custom_op("beryl::lowrank_silu_inplace", mutates_args=("y",))
    def _silu_inplace_op(
        y: torch.Tensor, B: torch.Tensor, b: torch.Tensor, U_T: torch.Tensor, gate_buf: torch.Tensor
    ) -> None:
        if not _HAS_TRITON:
            raise RuntimeError("Triton is required for torch.ops.beryl.lowrank_silu_inplace")
        y2d, t_rows, d = _validate_inplace_y_and_gate(y, gate_buf)
        if B.ndim != 2 or int(B.shape[0]) < 1:
            raise ValueError(f"B must be 2D [R, D] with R >= 1, got {tuple(B.shape)}")
        r = int(B.shape[0])
        _validate_2d_param("B", B, (r, d), y.device, _ALLOWED_ACT_DTYPES)
        _validate_1d_param("b", b, r, y.device, torch.float32)
        _validate_2d_param("U_T", U_T, (r, d), y.device, _ALLOWED_ACT_DTYPES)
        if t_rows == 0:
            return
        _lowrank_silu_inplace_kernel[(t_rows,)](
            y2d,
            B,
            b,
            U_T,
            gate_buf,
            y2d.stride(0),
            B.stride(0),
            U_T.stride(0),
            HIDDEN_SIZE=d,
            RANK=r,
            BLOCK_N=_next_pow2(d),
            num_warps=8,
        )

    @_silu_inplace_op.register_fake
    def _silu_inplace_fake(
        y: torch.Tensor, B: torch.Tensor, b: torch.Tensor, U_T: torch.Tensor, gate_buf: torch.Tensor
    ) -> None:
        return None

    @torch.library.custom_op("beryl::lowrank_orthorot_inplace", mutates_args=("y",))
    def _orthorot_inplace_op(
        y: torch.Tensor, Q_T: torch.Tensor, M: torch.Tensor, gate_buf: torch.Tensor
    ) -> None:
        if not _HAS_TRITON:
            raise RuntimeError("Triton is required for torch.ops.beryl.lowrank_orthorot_inplace")
        y2d, t_rows, d = _validate_inplace_y_and_gate(y, gate_buf)
        if Q_T.ndim != 2 or int(Q_T.shape[0]) < 2:
            raise ValueError(f"Q_T must be 2D [R, D] with R >= 2, got {tuple(Q_T.shape)}")
        r = int(Q_T.shape[0])
        _validate_2d_param("Q_T", Q_T, (r, d), y.device, _ALLOWED_ACT_DTYPES)
        _validate_2d_param("M", M, (r, r), y.device, (torch.float32,))
        if t_rows == 0:
            return
        _lowrank_orthorot_inplace_kernel[(t_rows,)](
            y2d,
            Q_T,
            M,
            gate_buf,
            y2d.stride(0),
            Q_T.stride(0),
            M.stride(0),
            HIDDEN_SIZE=d,
            RANK=r,
            BLOCK_R=max(2, _next_pow2(r)),
            BLOCK_D=512,
            num_warps=4,
        )

    @_orthorot_inplace_op.register_fake
    def _orthorot_inplace_fake(
        y: torch.Tensor, Q_T: torch.Tensor, M: torch.Tensor, gate_buf: torch.Tensor
    ) -> None:
        return None

    _CUSTOM_OPS_REGISTERED = True


def launch_lowrank_silu_inplace(
    y: torch.Tensor, B: torch.Tensor, b: torch.Tensor, U_T: torch.Tensor, gate_buf: torch.Tensor
) -> None:
    """Invoke registered `torch.ops.beryl.lowrank_silu_inplace` (compile & CUDA Graph safe)."""
    _ensure_lowrank_custom_ops()
    torch.ops.beryl.lowrank_silu_inplace(y, B, b, U_T, gate_buf)


def launch_lowrank_orthorot_inplace(
    y: torch.Tensor, Q_T: torch.Tensor, M: torch.Tensor, gate_buf: torch.Tensor
) -> None:
    """Invoke registered `torch.ops.beryl.lowrank_orthorot_inplace` (compile & CUDA Graph safe)."""
    _ensure_lowrank_custom_ops()
    torch.ops.beryl.lowrank_orthorot_inplace(y, Q_T, M, gate_buf)


def _cayley_so_r(skew_raw: torch.Tensor) -> torch.Tensor:
    """Map an unconstrained `[r, r]` matrix to an exact rotation `R in SO(r)` via Cayley transform."""
    k = 0.5 * (skew_raw - skew_raw.transpose(-1, -2))
    eye = torch.eye(k.shape[-1], device=k.device, dtype=k.dtype)
    return torch.linalg.solve(eye + k, eye - k)


class LowRankSiteModule(nn.Module):
    """Single-site `BRL1` module supporting either training parameterization or frozen baked inference."""

    def __init__(
        self,
        site: int,
        hidden_size: int,
        rank: int,
        op_kind: int = BRL_OP_LOWRANK_SILU,
        *,
        _baked_inference: bool = False,
    ) -> None:
        super().__init__()
        self.site = int(site)
        self.hidden_size = int(hidden_size)
        self.rank = int(rank)
        self.op_kind = int(op_kind)
        self._baked_ortho = bool(_baked_inference and op_kind == BRL_OP_ORTHO_ROT)

        if op_kind == BRL_OP_LOWRANK_SILU:
            if rank < 1 or rank > hidden_size:
                raise ValueError(f"Invalid OP_LOWRANK_SILU rank={rank} for D={hidden_size}")
            self.B = nn.Parameter(torch.randn(rank, hidden_size, dtype=torch.float32) * (1.0 / math.sqrt(hidden_size)))
            self.b = nn.Parameter(torch.zeros(rank, dtype=torch.float32))
            self.U_T = nn.Parameter(torch.zeros(rank, hidden_size, dtype=torch.float32))
            self.register_parameter("Q_raw", None)
            self.register_parameter("K_raw", None)
            self.register_buffer("Q_baked", None)
            self.register_buffer("M_baked", None)
        elif op_kind == BRL_OP_ORTHO_ROT:
            if rank < 2 or rank > hidden_size:
                raise ValueError(f"Invalid OP_ORTHO_ROT rank={rank} for D={hidden_size} (requires >= 2)")
            self.register_parameter("B", None)
            self.register_parameter("b", None)
            self.register_parameter("U_T", None)
            if self._baked_ortho:
                self.register_parameter("Q_raw", None)
                self.register_parameter("K_raw", None)
                self.register_buffer("Q_baked", torch.zeros(rank, hidden_size, dtype=torch.float32))
                self.register_buffer("M_baked", torch.zeros(rank, rank, dtype=torch.float32))
                super().train(False)
            else:
                self.Q_raw = nn.Parameter(
                    torch.randn(rank, hidden_size, dtype=torch.float32) * (1.0 / math.sqrt(hidden_size))
                )
                self.K_raw = nn.Parameter(torch.zeros(rank, rank, dtype=torch.float32))
                self.register_buffer("Q_baked", None)
                self.register_buffer("M_baked", None)
        else:
            raise ValueError(f"Unsupported op_kind={op_kind}")

    def train(self, mode: bool = True) -> LowRankSiteModule:
        if mode and self._baked_ortho:
            raise RuntimeError(
                f"Site {self.site}: baked OP_ORTHO_ROT module is frozen inference-only; "
                "re-training baked Q_T/M would break orthogonality and SO(r) invariants."
            )
        return super().train(mode)

    @classmethod
    def from_block(cls, blk: LowRankWriteBlock) -> LowRankSiteModule:
        d = blk.B.shape[1] if blk.B is not None else blk.Q_T.shape[1]  # type: ignore[union-attr]
        mod = cls(blk.site, d, blk.rank, blk.op_kind, _baked_inference=(blk.op_kind == BRL_OP_ORTHO_ROT))
        with torch.no_grad():
            if blk.op_kind == BRL_OP_LOWRANK_SILU:
                assert blk.B is not None and blk.b is not None and blk.U_T is not None
                mod.B.copy_(torch.from_numpy(blk.B))
                mod.b.copy_(torch.from_numpy(blk.b))
                mod.U_T.copy_(torch.from_numpy(blk.U_T))
            elif blk.op_kind == BRL_OP_ORTHO_ROT:
                assert blk.Q_T is not None and blk.M is not None
                mod.Q_baked.copy_(torch.from_numpy(blk.Q_T))
                mod.M_baked.copy_(torch.from_numpy(blk.M))
        return mod

    @torch.no_grad()
    def to_block(self) -> LowRankWriteBlock:
        if self.op_kind == BRL_OP_LOWRANK_SILU:
            return LowRankWriteBlock(
                site=self.site,
                rank=self.rank,
                op_kind=BRL_OP_LOWRANK_SILU,
                B=self.B.detach().cpu().float().numpy().copy(),
                b=self.b.detach().cpu().float().numpy().copy(),
                U_T=self.U_T.detach().cpu().float().numpy().copy(),
            )
        if self._baked_ortho:
            assert self.Q_baked is not None and self.M_baked is not None
            return LowRankWriteBlock(
                site=self.site,
                rank=self.rank,
                op_kind=BRL_OP_ORTHO_ROT,
                Q_T=self.Q_baked.detach().cpu().float().numpy().copy(),
                M=self.M_baked.detach().cpu().float().numpy().copy(),
            )
        assert self.Q_raw is not None and self.K_raw is not None
        q_col, _ = torch.linalg.qr(self.Q_raw.detach().float().T, mode="reduced")
        r_mat = _cayley_so_r(self.K_raw.detach().float())
        eye = torch.eye(self.rank, device=r_mat.device, dtype=torch.float32)
        return LowRankWriteBlock(
            site=self.site,
            rank=self.rank,
            op_kind=BRL_OP_ORTHO_ROT,
            Q_T=q_col.T.cpu().numpy().copy(),
            M=(r_mat - eye).cpu().numpy().copy(),
        )

    def compute_delta(self, yf: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast(device_type=yf.device.type, enabled=False):
            yf32 = yf.to(torch.float32)
            if self.op_kind == BRL_OP_LOWRANK_SILU:
                z = F.silu(F.linear(yf32, self.B, self.b))
                return z @ self.U_T
            if self._baked_ortho:
                assert self.Q_baked is not None and self.M_baked is not None
                proj = yf32 @ self.Q_baked.T
                return (proj @ self.M_baked.T) @ self.Q_baked
            assert self.Q_raw is not None and self.K_raw is not None
            q_col, _ = torch.linalg.qr(self.Q_raw.T, mode="reduced")
            r_mat = _cayley_so_r(self.K_raw)
            eye = torch.eye(self.rank, device=yf32.device, dtype=torch.float32)
            proj = yf32 @ q_col
            return (proj @ (r_mat - eye).T) @ q_col.T

    def forward(self, y: torch.Tensor, *, req_enabled: bool = True) -> torch.Tensor:
        if not req_enabled or y.numel() == 0:
            return y
        orig_shape = y.shape
        yf = y.reshape(-1, self.hidden_size).to(torch.float32)
        delta = self.compute_delta(yf)
        return (yf + delta).to(y.dtype).reshape(orig_shape)


class LowRankRuntime(nn.Module):
    """Fail-closed, single-request (`batch_size == 1`), eager reference runtime for `.bga` `BRL1` chunks."""

    def __init__(
        self,
        n_layers: int,
        n_embd: int,
        site_modules: Sequence[LowRankSiteModule],
        *,
        route_probe: LowRankRouteProbe | None = None,
        dtype_code: int = BRL_DTYPE_FP16,
        model_fingerprint: bytes = BRL_UNVERIFIED_FINGERPRINT,
    ) -> None:
        super().__init__()
        self.n_layers = int(n_layers)
        self.hidden_size = int(n_embd)
        self.dtype_code = int(dtype_code)
        self.model_fingerprint = bytes(model_fingerprint)
        if len(self.model_fingerprint) != 24:
            raise ValueError(f"model_fingerprint must be 24 bytes, got {len(self.model_fingerprint)}")

        ordered = sorted(site_modules, key=lambda m: m.site)
        if not ordered:
            raise ValueError("LowRankRuntime requires at least one write site module")
        self.write_sites = tuple(m.site for m in ordered)
        self.blocks = nn.ModuleDict({str(m.site): m for m in ordered})
        self.route_probe = route_probe

        if route_probe is not None:
            if route_probe.boundary_k != 1:
                raise ValueError(f"BRL1 v1 AutoRoute requires boundary_k == 1, got {route_probe.boundary_k}")
            if route_probe.sites[-1] >= self.write_sites[0]:
                raise ValueError(
                    f"Causality violation: max(route_sites)={route_probe.sites[-1]} >= min(write_sites)={self.write_sites[0]}"
                )
            self.register_buffer("_r_vecs", torch.from_numpy(route_probe.vecs.copy()))
            self.register_buffer("_r_mus", torch.from_numpy(route_probe.mus.copy()))
            self.register_buffer("_r_inv_sds", torch.from_numpy(route_probe.inv_sds.copy()))
            self._r_thresh = float(route_probe.thresh)
            self._r_sites = route_probe.sites
        else:
            self.register_buffer("_r_vecs", None)
            self.register_buffer("_r_mus", None)
            self.register_buffer("_r_inv_sds", None)
            self._r_thresh = 0.0
            self._r_sites = ()

        self._handles: list[torch.utils.hooks.RemovableHandle] = []
        self._enabled = True

        self._req_active = False
        self._gate_latched = False
        self._req_enabled = False
        self._step_phase: str | None = None
        self._step_is_boundary = False
        self._prefill_buf: dict[int, torch.Tensor] = {}
        self._train_token_mask: torch.Tensor | None = None
        self._track_delta_reg: bool = False
        self._delta_regs: list[torch.Tensor] = []
        self.last_route_score: float | None = None

    @classmethod
    def from_adapter(cls, adapter: LowRankAdapter) -> LowRankRuntime:
        validate_lowrank_adapter(adapter)
        mods = [LowRankSiteModule.from_block(b) for b in adapter.blocks]
        rt = cls(
            n_layers=adapter.n_layers,
            n_embd=adapter.n_embd,
            site_modules=mods,
            route_probe=adapter.route_probe,
            dtype_code=adapter.dtype_code,
            model_fingerprint=adapter.model_fingerprint,
        )
        return rt.eval()

    @classmethod
    def from_bga(cls, path: str | Path) -> LowRankRuntime:
        """Load the embedded `BRL1` low-rank block from a `.bga` container."""
        bundle = load_bundle(path)
        if bundle.lowrank is None:
            raise ValueError(f"No embedded BRL1 low-rank chunk found in {path}")
        return cls.from_adapter(bundle.lowrank)

    def set_train_state(
        self,
        token_mask: torch.Tensor | None = None,
        *,
        track_delta_reg: bool = False,
    ) -> None:
        """Configure optional `[B, T]` causal token mask and relative delta regularization for training."""
        self._train_token_mask = token_mask
        self._track_delta_reg = bool(track_delta_reg)
        self._delta_regs.clear()

    def pop_delta_regs(self) -> list[torch.Tensor]:
        """Return and clear accumulated per-site relative delta L2 regularizers from the last forward."""
        regs = list(self._delta_regs)
        self._delta_regs.clear()
        return regs

    def to_adapter(
        self,
        *,
        model_id: str | None = None,
        route_probe: LowRankRouteProbe | None = None,
    ) -> LowRankAdapter:
        fp = (
            make_model_fingerprint(model_id, self.n_layers, self.hidden_size)
            if model_id is not None
            else self.model_fingerprint
        )
        rp = self.route_probe if route_probe is None else route_probe
        blocks = tuple(self.blocks[str(s)].to_block() for s in self.write_sites)
        adapter = LowRankAdapter(
            n_layers=self.n_layers,
            n_embd=self.hidden_size,
            blocks=blocks,
            route_probe=rp,
            dtype_code=self.dtype_code,
            model_fingerprint=fp,
        )
        validate_lowrank_adapter(adapter)
        return adapter

    def begin_request(self, *, enabled: bool | None = None) -> None:
        self._prefill_buf.clear()
        self.last_route_score = None
        self._step_phase = None
        self._step_is_boundary = False
        self._req_active = True

        if self.route_probe is None:
            if enabled is None:
                self._req_active = False
                raise ValueError("Explicit-routing low-rank adapter requires `enabled=True|False` in begin_request()")
            self._req_enabled = bool(enabled)
            self._gate_latched = True
        else:
            if enabled is not None:
                self._req_active = False
                raise ValueError("AutoRoute low-rank adapter latches gate at prompt boundary; do not pass `enabled`")
            self._req_enabled = False
            self._gate_latched = False

    def end_request(self) -> None:
        self._req_active = False
        self._gate_latched = False
        self._req_enabled = False
        self._step_phase = None
        self._step_is_boundary = False
        self._prefill_buf.clear()

    @contextmanager
    def request_scope(self, *, enabled: bool | None = None) -> Iterator[LowRankRuntime]:
        self.begin_request(enabled=enabled)
        try:
            yield self
        finally:
            self.end_request()

    @contextmanager
    def step_scope(self, phase: str, *, is_prompt_boundary: bool = False) -> Iterator[None]:
        if not self._req_active:
            raise RuntimeError("No active LowRank request; call begin_request() or use request_scope()")
        if phase not in ("prefill", "decode"):
            raise ValueError(f"Invalid step phase {phase!r}; expected 'prefill' or 'decode'")
        if phase == "decode":
            if is_prompt_boundary:
                raise ValueError("is_prompt_boundary=True is only valid when phase='prefill'")
            if not self._gate_latched:
                raise RuntimeError("Cannot execute 'decode' step before prompt boundary has latched the gate")
        elif phase == "prefill" and is_prompt_boundary and self.route_probe is not None and self._gate_latched:
            raise RuntimeError("Prompt boundary already latched for this AutoRoute request; start a new request")

        self._step_phase = phase
        self._step_is_boundary = bool(is_prompt_boundary)
        try:
            yield
        finally:
            self._step_phase = None
            self._step_is_boundary = False
            self._prefill_buf.clear()

    def _validate_single_request_tensor(self, h: torch.Tensor) -> None:
        if h.ndim != 3:
            raise ValueError(f"LowRankRuntime expects 3D [B, T, D] hidden states, got shape {tuple(h.shape)}")
        if h.shape[0] != 1:
            raise ValueError(f"LowRankRuntime is single-request (batch_size=1), got batch_size={h.shape[0]}")
        if h.shape[2] != self.hidden_size:
            raise ValueError(f"Hidden size mismatch: tensor D={h.shape[2]} != adapter D={self.hidden_size}")
        if h.shape[1] == 0:
            raise ValueError("Empty sequence (T=0) passed to LowRankRuntime")
        if self._step_phase == "decode" and h.shape[1] != 1:
            raise ValueError(f"Decode phase requires seq_len == 1, got seq_len={h.shape[1]}")

    def attach(
        self,
        model: nn.Module,
        *,
        model_id: str | None = None,
        model_fingerprint: bytes | None = None,
        allow_unverified_fingerprint: bool = False,
    ) -> None:
        self.detach()
        layers = model.model.layers
        if len(layers) != self.n_layers:
            raise ValueError(f"Layer count mismatch: model has {len(layers)}, adapter expects {self.n_layers}")
        cfg = getattr(model, "config", None)
        if cfg is not None and hasattr(cfg, "hidden_size") and int(cfg.hidden_size) != self.hidden_size:
            raise ValueError(f"Hidden size mismatch: model D={cfg.hidden_size}, adapter D={self.hidden_size}")

        if not allow_unverified_fingerprint:
            if self.model_fingerprint == BRL_UNVERIFIED_FINGERPRINT:
                raise ValueError(
                    "Adapter has unverified all-zero model_fingerprint; pass allow_unverified_fingerprint=True to opt out"
                )
            expected_fp = model_fingerprint
            if expected_fp is None and model_id is not None:
                expected_fp = make_model_fingerprint(model_id, self.n_layers, self.hidden_size)
            if expected_fp is None:
                raise ValueError(
                    "Adapter specifies model_fingerprint; pass `model_id` or `model_fingerprint` to attach()"
                )
            if bytes(expected_fp) != self.model_fingerprint:
                raise ValueError(
                    f"Model fingerprint mismatch: target={bytes(expected_fp).hex()} != adapter={self.model_fingerprint.hex()}"
                )

        if self.route_probe is not None:
            last_rs = self._r_sites[-1]
            for idx, rs in enumerate(self._r_sites):
                mod = layers[rs // 2].self_attn if (rs % 2 == 0) else layers[rs // 2].mlp

                def _mk_r(r_site: int, r_idx: int):
                    def _rh(_m, _in, out):
                        if not self._enabled or self.training:
                            return out
                        if not self._req_active or self._step_phase is None:
                            raise RuntimeError("LowRank forward invoked outside request_scope() / step_scope()")
                        h = out[0] if isinstance(out, tuple) else out
                        self._validate_single_request_tensor(h)
                        if self._step_phase != "prefill" or not self._step_is_boundary:
                            return out
                        with torch.amp.autocast(device_type=h.device.type, enabled=False):
                            vec = h[0, -1, :].detach().to(torch.float32)
                            self._prefill_buf[r_idx] = vec
                            if r_site == last_rs:
                                sc = 0.0
                                for j in range(len(self._r_sites)):
                                    v = self._r_vecs[j].to(vec.device, dtype=torch.float32)
                                    dot = float(torch.dot(self._prefill_buf[j], v).item())
                                    sc += (dot - float(self._r_mus[j].item())) * float(self._r_inv_sds[j].item())
                                self.last_route_score = sc
                                self._req_enabled = sc > self._r_thresh
                                self._gate_latched = True
                                self._prefill_buf.clear()
                        return out

                    return _rh

                self._handles.append(mod.register_forward_hook(_mk_r(rs, idx)))

        for site in self.write_sites:
            mod = layers[site // 2].self_attn if (site % 2 == 0) else layers[site // 2].mlp
            blk: LowRankSiteModule = self.blocks[str(site)]

            def _mk_w(b_mod: LowRankSiteModule):
                def _wh(_m, _in, out):
                    if not self._enabled:
                        return out
                    is_tup = isinstance(out, tuple)
                    h = out[0] if is_tup else out
                    if self.training:
                        h_full = b_mod(h, req_enabled=True)
                        if self._train_token_mask is not None and h.ndim == 3:
                            mask = self._train_token_mask.to(device=h.device, dtype=torch.bool)
                            if self._track_delta_reg:
                                with torch.amp.autocast(device_type=h.device.type, enabled=False):
                                    hf = h.to(torch.float32)
                                    df = h_full.to(torch.float32) - hf
                                    rel_sq = df.pow(2).sum(dim=-1) / (hf.pow(2).sum(dim=-1) + 1e-6)
                                    mf = mask.to(torch.float32)
                                    self._delta_regs.append((rel_sq * mf).sum() / mf.sum().clamp(min=1.0))
                            h_new = torch.where(mask.unsqueeze(-1), h_full, h)
                        else:
                            if self._track_delta_reg:
                                with torch.amp.autocast(device_type=h.device.type, enabled=False):
                                    hf = h.to(torch.float32)
                                    df = h_full.to(torch.float32) - hf
                                    rel_sq = df.pow(2).sum(dim=-1) / (hf.pow(2).sum(dim=-1) + 1e-6)
                                    self._delta_regs.append(rel_sq.mean())
                            h_new = h_full
                        return (h_new,) + out[1:] if is_tup else h_new

                    if not self._req_active or self._step_phase is None:
                        raise RuntimeError("LowRank forward invoked outside request_scope() / step_scope()")
                    self._validate_single_request_tensor(h)

                    if self._step_phase == "prefill" and not self._step_is_boundary:
                        return out
                    if not self._gate_latched:
                        raise RuntimeError("Write site reached before low-rank gate was latched")
                    if not self._req_enabled:
                        return out

                    if self._step_phase == "prefill":
                        h_new = h.clone()
                        h_new[:, -1:, :] = b_mod(h[:, -1:, :], req_enabled=True)
                        return (h_new,) + out[1:] if is_tup else h_new

                    h_new = b_mod(h, req_enabled=True)
                    return (h_new,) + out[1:] if is_tup else h_new

                return _wh

            self._handles.append(mod.register_forward_hook(_mk_w(blk)))

    def detach(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()
