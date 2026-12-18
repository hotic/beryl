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
from typing import Any, Iterator, Sequence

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

_HF_ATTN_ATTRS = ("linear_attn", "self_attn", "attn", "mixer", "attention")
_HF_MLP_ATTRS = ("mlp", "block_sparse_moe", "feed_forward", "ffn")
_NON_DECODER_PATH_TOKENS = frozenset({
    "encoder",
    "vision_tower",
    "vision_model",
    "visual",
    "audio_tower",
    "projector",
    "multi_modal_projector",
})


def _is_encoder_decoder_model(model: Any) -> bool:
    cfg = getattr(model, "config", None)
    if cfg is not None and bool(getattr(cfg, "is_encoder_decoder", False)):
        return True
    # Reject bare seq2seq models exposing both `encoder` and `decoder` without a causal `language_model`.
    if getattr(model, "language_model", None) is None:
        if getattr(model, "encoder", None) is not None and getattr(model, "decoder", None) is not None:
            return True
        inner = getattr(model, "model", None)
        if (
            inner is not None
            and getattr(inner, "encoder", None) is not None
            and getattr(inner, "decoder", None) is not None
        ):
            return True
    return False


def discover_hf_decoder_layers(model: Any) -> list[Any]:
    """Locate ordered transformer decoder layers across common HF / vLLM / SGLang layouts."""
    if _is_encoder_decoder_model(model):
        raise ValueError(
            f"Encoder-decoder architecture {type(model).__name__} is unsupported by Beryl decoder-only hooks"
        )
    candidates = (
        ("model", "layers"),
        ("language_model", "model", "layers"),
        ("language_model", "layers"),
        ("transformer", "h"),
        ("transformer", "layers"),
        ("gpt_neox", "layers"),
        ("layers",),
    )
    for path in candidates:
        cur: Any = model
        ok = True
        for attr in path:
            cur = getattr(cur, attr, None)
            if cur is None:
                ok = False
                break
        if ok and isinstance(cur, (nn.ModuleList, list, tuple)) and len(cur) > 0:
            return list(cur)

    best: list[Any] = []
    if hasattr(model, "named_modules"):
        for mod_name, mod in model.named_modules():
            parts = {p.lower() for p in mod_name.split(".") if p}
            if parts & _NON_DECODER_PATH_TOKENS:
                continue
            if isinstance(mod, nn.ModuleList) and len(mod) > len(best):
                first = mod[0]
                if (
                    any(hasattr(first, a) for a in _HF_ATTN_ATTRS)
                    or any(hasattr(first, m) for m in _HF_MLP_ATTRS)
                    or hasattr(first, "post_attention_layernorm")
                ):
                    best = list(mod)
    return best


def resolve_decoder_sublayers(layer: Any) -> tuple[Any | None, Any | None]:
    """Resolve `(attn_mod, mlp_mod)` prioritizing Gemma 2/3/4 sandwich post-norms."""
    is_sandwich = (
        getattr(layer, "post_attention_layernorm", None) is not None
        and getattr(layer, "pre_feedforward_layernorm", None) is not None
    )
    if is_sandwich:
        attn_mod = getattr(layer, "post_attention_layernorm", None)
    else:
        attn_mod = None
        for attr in _HF_ATTN_ATTRS:
            cand = getattr(layer, attr, None)
            if cand is not None:
                attn_mod = cand
                break

    post_ffn = getattr(layer, "post_feedforward_layernorm", None)
    if is_sandwich and post_ffn is not None:
        mlp_mod = post_ffn
    else:
        mlp_mod = None
        for attr in _HF_MLP_ATTRS:
            cand = getattr(layer, attr, None)
            if cand is not None:
                mlp_mod = cand
                break

    return attn_mod, mlp_mod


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
        BLOCK_R: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        if (tl.load(GATE_ptr + row) & 1) == 0:
            return  # strict 0-ULP: zero adapter reads, zero Y writes

        r_offs = tl.arange(0, BLOCK_R)
        r_mask = r_offs < RANK

        # Pass 1: tiled projection z = SiLU(B @ y + b) with bounded register footprint for arbitrary D.
        z = tl.zeros((BLOCK_R,), dtype=tl.float32)
        for d0 in range(0, HIDDEN_SIZE, BLOCK_D):
            d_offs = d0 + tl.arange(0, BLOCK_D)
            d_mask = d_offs < HIDDEN_SIZE
            y_chunk = tl.load(Y_ptr + row * stride_yt + d_offs, mask=d_mask, other=0.0).to(tl.float32)
            b_chunk = tl.load(
                B_ptr + r_offs[:, None] * stride_bd + d_offs[None, :],
                mask=r_mask[:, None] & d_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            z += tl.sum(b_chunk * y_chunk[None, :], axis=1)

        bias = tl.load(BIAS_ptr + r_offs, mask=r_mask, other=0.0).to(tl.float32)
        z = tl.where(r_mask, z + bias, 0.0)
        z = z * tl.sigmoid(z)
        if tl.max(tl.abs(z), axis=0) == 0.0:
            return  # zero-delta guard preserves -0.0 / 0-ULP

        # Pass 2: tiled update y <- y + U_T^T @ z (skipping chunks whose delta is identically zero).
        for d0 in range(0, HIDDEN_SIZE, BLOCK_D):
            d_offs = d0 + tl.arange(0, BLOCK_D)
            d_mask = d_offs < HIDDEN_SIZE
            u_chunk = tl.load(
                UT_ptr + r_offs[:, None] * stride_ud + d_offs[None, :],
                mask=r_mask[:, None] & d_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            delta_chunk = tl.sum(z[:, None] * u_chunk, axis=0)
            if tl.max(tl.abs(delta_chunk), axis=0) != 0.0:
                y_ptr_chunk = Y_ptr + row * stride_yt + d_offs
                y_chunk = tl.load(y_ptr_chunk, mask=d_mask, other=0.0).to(tl.float32)
                tl.store(
                    y_ptr_chunk,
                    (y_chunk + delta_chunk).to(Y_ptr.dtype.element_ty),
                    mask=d_mask & (delta_chunk != 0.0),
                )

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
        if tl.max(tl.abs(c), axis=0) == 0.0:
            return  # identity rotation M == 0 preserves -0.0 / 0-ULP

        for d0 in range(0, HIDDEN_SIZE, BLOCK_D):
            d_offs = d0 + tl.arange(0, BLOCK_D)
            d_mask = d_offs < HIDDEN_SIZE
            q_chunk = tl.load(
                QT_ptr + r_offs[:, None] * stride_qd + d_offs[None, :],
                mask=r_mask[:, None] & d_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            delta_chunk = tl.sum(c[:, None] * q_chunk, axis=0)
            if tl.max(tl.abs(delta_chunk), axis=0) != 0.0:
                y_ptr_chunk = Y_ptr + row * stride_yt + d_offs
                y_chunk = tl.load(y_ptr_chunk, mask=d_mask, other=0.0).to(tl.float32)
                tl.store(
                    y_ptr_chunk,
                    (y_chunk + delta_chunk).to(Y_ptr.dtype.element_ty),
                    mask=d_mask & (delta_chunk != 0.0),
                )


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
            BLOCK_R=max(2, _next_pow2(r)),
            BLOCK_D=512,
            num_warps=4,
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
        if (
            not self.training
            and _HAS_TRITON
            and y.is_cuda
            and y.dtype in _ALLOWED_ACT_DTYPES
            and y.stride(-1) == 1
        ):
            out = y.clone().contiguous()
            y2d = out.view(-1, self.hidden_size)
            gate_ones = torch.ones((y2d.shape[0],), dtype=torch.int32, device=y.device)
            if self.op_kind == BRL_OP_LOWRANK_SILU:
                launch_lowrank_silu_inplace(y2d, self.B, self.b, self.U_T, gate_ones)
                return out.view(orig_shape)
            if self._baked_ortho and self.Q_baked is not None and self.M_baked is not None:
                launch_lowrank_orthorot_inplace(y2d, self.Q_baked, self.M_baked, gate_ones)
                return out.view(orig_shape)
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
        layers = discover_hf_decoder_layers(model)
        if not layers:
            raise ValueError(f"Could not discover decoder layers on {type(model).__name__}")
        if len(layers) != self.n_layers:
            raise ValueError(f"Layer count mismatch: model has {len(layers)}, adapter expects {self.n_layers}")
        cfg = getattr(model, "config", None)
        text_cfg = getattr(cfg, "text_config", None) if cfg is not None else None
        model_hidden = getattr(cfg, "hidden_size", None) if cfg is not None else None
        if model_hidden is None and text_cfg is not None:
            model_hidden = getattr(text_cfg, "hidden_size", None)
        if model_hidden is not None and int(model_hidden) != self.hidden_size:
            raise ValueError(f"Hidden size mismatch: model D={model_hidden}, adapter D={self.hidden_size}")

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
                layer = layers[rs // 2]
                attn_mod, mlp_mod = resolve_decoder_sublayers(layer)
                mod = attn_mod if (rs % 2 == 0) else mlp_mod
                if mod is None:
                    raise ValueError(
                        f"Could not resolve sublayer for route site {rs} on {type(layer).__name__}"
                    )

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
            layer = layers[site // 2]
            attn_mod, mlp_mod = resolve_decoder_sublayers(layer)
            mod = attn_mod if (site % 2 == 0) else mlp_mod
            if mod is None:
                raise ValueError(
                    f"Could not resolve sublayer for write site {site} on {type(layer).__name__}"
                )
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


class BatchLowRankExecutor:
    """Continuous-batching, CUDA-Graph-safe, zero-sync `BRL1` executor for SGLang & vLLM.

    - Preserves strict `0-ULP` on disabled requests and on prompt prefix body `[0 .. len(P)-2]`.
    - Evaluates optional read-only upstream `AutoRoute` probes on boundary rows `pos == len(P)-1`
      and latches per-request slot state directly in fixed-address device buffers (zero `.item()`).
    - Dispatches fused Triton in-place custom ops (`torch.ops.beryl.lowrank_*_inplace`) on CUDA,
      with an exact masked PyTorch tensor fallback for CPU / non-Triton environments.
    """

    def __init__(
        self,
        adapter: LowRankAdapter,
        device: torch.device | str = "cuda",
        *,
        max_tokens: int = 65536,
        max_slots: int = 4096,
    ) -> None:
        validate_lowrank_adapter(adapter)
        self.adapter = adapter
        self.device = torch.device(device)
        self.n_layers = adapter.n_layers
        self.n_embd = adapter.n_embd
        self.n_sites = 2 * adapter.n_layers
        self.max_tokens = max(1024, int(max_tokens))
        self.max_slots = max(64, int(max_slots))

        wire_dt = {
            0: torch.float16,
            1: torch.bfloat16,
            2: torch.float32,
        }.get(adapter.dtype_code, torch.float32)

        self._write_blocks: dict[int, dict[str, torch.Tensor | int]] = {}
        active = [False] * self.n_sites
        for blk in adapter.blocks:
            active[blk.site] = True
            if blk.op_kind == BRL_OP_LOWRANK_SILU:
                assert blk.B is not None and blk.b is not None and blk.U_T is not None
                self._write_blocks[blk.site] = {
                    "op_kind": BRL_OP_LOWRANK_SILU,
                    "B": torch.from_numpy(blk.B.copy()).to(device=self.device, dtype=wire_dt).contiguous(),
                    "b": torch.from_numpy(blk.b.copy()).to(device=self.device, dtype=torch.float32).contiguous(),
                    "U_T": torch.from_numpy(blk.U_T.copy()).to(device=self.device, dtype=wire_dt).contiguous(),
                }
            else:
                assert blk.Q_T is not None and blk.M is not None
                self._write_blocks[blk.site] = {
                    "op_kind": BRL_OP_ORTHO_ROT,
                    "Q_T": torch.from_numpy(blk.Q_T.copy()).to(device=self.device, dtype=wire_dt).contiguous(),
                    "M": torch.from_numpy(blk.M.copy()).to(device=self.device, dtype=torch.float32).contiguous(),
                }

        self._route_sites: dict[int, tuple[torch.Tensor, float, float]] = {}
        self.first_route_site: int = -1
        self.last_route_site: int = -1
        self.route_thresh: float = 0.0
        if adapter.route_probe is not None:
            rp = adapter.route_probe
            self.route_thresh = float(rp.thresh)
            self.first_route_site = int(rp.sites[0])
            self.last_route_site = int(rp.sites[-1])
            for idx, rs in enumerate(rp.sites):
                active[rs] = True
                vec = torch.from_numpy(rp.vecs[idx].copy()).to(device=self.device, dtype=torch.float32).contiguous()
                self._route_sites[int(rs)] = (vec, float(rp.mus[idx]), float(rp.inv_sds[idx]))

        self.active_sites: list[bool] = active

        # Fixed-address device buffers (never reallocated during CUDA Graph capture/replay).
        # Extra sentinel slot at index `max_slots` absorbs non-boundary scatter writes race-free.
        self.route_scores = torch.zeros((self.max_tokens,), dtype=torch.float32, device=self.device)
        self.slot_latched = torch.zeros((self.max_slots + 1,), dtype=torch.int32, device=self.device)
        self.row_slots = torch.full((self.max_tokens,), -1, dtype=torch.int32, device=self.device)
        self.row_is_boundary = torch.zeros((self.max_tokens,), dtype=torch.int32, device=self.device)
        self.row_gate_buf = torch.zeros((self.max_tokens,), dtype=torch.int32, device=self.device)

        self._last_dirty: int = 0
        self._batch_configured: bool = False

        self._req_to_slot: dict[str, int] = {}
        self._free_slots: list[int] = list(range(self.max_slots - 1, -1, -1))

        self.use_triton = (
            _HAS_TRITON
            and self.device.type == "cuda"
            and __import__("os").environ.get("BERYL_USE_TRITON", "1") != "0"
        )
        if self.use_triton:
            _ensure_lowrank_custom_ops()

    @property
    def has_autoroute(self) -> bool:
        return len(self._route_sites) > 0

    def site_active(self, site: int) -> bool:
        return 0 <= site < self.n_sites and self.active_sites[site]

    def can_update_inplace(self, new_adapter: LowRankAdapter) -> tuple[bool, str]:
        """Return `(ok, reason)` verifying whether `new_adapter` can be copied in-place."""
        if new_adapter.n_layers != self.n_layers or new_adapter.n_embd != self.n_embd:
            return False, (
                f"BRL1 geometry mismatch: ({new_adapter.n_layers}, {new_adapter.n_embd}) != "
                f"({self.n_layers}, {self.n_embd})"
            )
        new_by_site = {int(blk.site): blk for blk in new_adapter.blocks}
        if set(new_by_site.keys()) != set(self._write_blocks.keys()):
            return False, "BRL1 write site set changed"
        for site, entry in self._write_blocks.items():
            blk = new_by_site[site]
            if int(blk.op_kind) != int(entry["op_kind"]):
                return False, f"BRL1 op_kind changed at site {site}"
            if blk.op_kind == BRL_OP_LOWRANK_SILU:
                dst_b = entry["B"]
                assert isinstance(dst_b, torch.Tensor)
                if blk.B is None or tuple(blk.B.shape) != tuple(dst_b.shape):
                    return False, f"BRL1 rank/shape changed at site {site}"
            else:
                dst_q = entry["Q_T"]
                assert isinstance(dst_q, torch.Tensor)
                if blk.Q_T is None or tuple(blk.Q_T.shape) != tuple(dst_q.shape):
                    return False, f"BRL1 rank/shape changed at site {site}"

        if (new_adapter.route_probe is None) != (not self._route_sites):
            return False, "BRL1 route_probe presence changed"
        if new_adapter.route_probe is not None:
            new_r_sites = {int(s) for s in new_adapter.route_probe.sites}
            if new_r_sites != set(self._route_sites.keys()):
                return False, "BRL1 route_probe sites changed"
        return True, ""

    @torch.no_grad()
    def update_inplace(self, new_adapter: LowRankAdapter) -> bool:
        """Atomically copy updated `BRL1` weights in-place without changing any `.data_ptr()`."""
        validate_lowrank_adapter(new_adapter)
        ok, _ = self.can_update_inplace(new_adapter)
        if not ok:
            return False

        # Stage all device tensor conversions before mutating any live buffer.
        staged_writes: list[tuple[torch.Tensor, torch.Tensor]] = []
        for blk in new_adapter.blocks:
            entry = self._write_blocks[int(blk.site)]
            if blk.op_kind == BRL_OP_LOWRANK_SILU:
                assert blk.B is not None and blk.b is not None and blk.U_T is not None
                dst_b = entry["B"]
                dst_bias = entry["b"]
                dst_u = entry["U_T"]
                assert isinstance(dst_b, torch.Tensor)
                assert isinstance(dst_bias, torch.Tensor)
                assert isinstance(dst_u, torch.Tensor)
                staged_writes.append((dst_b, torch.from_numpy(blk.B).to(device=dst_b.device, dtype=dst_b.dtype)))
                staged_writes.append((dst_bias, torch.from_numpy(blk.b).to(device=dst_bias.device, dtype=dst_bias.dtype)))
                staged_writes.append((dst_u, torch.from_numpy(blk.U_T).to(device=dst_u.device, dtype=dst_u.dtype)))
            else:
                assert blk.Q_T is not None and blk.M is not None
                dst_q = entry["Q_T"]
                dst_m = entry["M"]
                assert isinstance(dst_q, torch.Tensor)
                assert isinstance(dst_m, torch.Tensor)
                staged_writes.append((dst_q, torch.from_numpy(blk.Q_T).to(device=dst_q.device, dtype=dst_q.dtype)))
                staged_writes.append((dst_m, torch.from_numpy(blk.M).to(device=dst_m.device, dtype=dst_m.dtype)))

        staged_routes: list[tuple[int, torch.Tensor, torch.Tensor, float, float]] = []
        if new_adapter.route_probe is not None:
            rp = new_adapter.route_probe
            for idx, rs in enumerate(rp.sites):
                old_vec, _, _ = self._route_sites[int(rs)]
                src_vec = torch.from_numpy(rp.vecs[idx]).to(device=old_vec.device, dtype=old_vec.dtype)
                staged_routes.append((int(rs), old_vec, src_vec, float(rp.mus[idx]), float(rp.inv_sds[idx])))

        for dst_t, src_t in staged_writes:
            dst_t.copy_(src_t)

        if new_adapter.route_probe is not None:
            self.route_thresh = float(new_adapter.route_probe.thresh)
            for rs_int, old_vec, src_vec, mu_v, inv_sd_v in staged_routes:
                old_vec.copy_(src_vec)
                self._route_sites[rs_int] = (old_vec, mu_v, inv_sd_v)

        self.adapter = new_adapter
        return True

    @torch.no_grad()
    def reorder_requests(
        self,
        old_req_ids: Sequence[str],
        beam_indices: Sequence[int],
        new_req_ids: Sequence[str],
    ) -> None:
        """Clone and remap latched `BRL1` AutoRoute slot states across beam reorder indices."""
        default_latch = 0 if self.has_autoroute else 1
        snap_vals: list[int] = []
        for dst_i, src_beam in enumerate(beam_indices):
            if dst_i >= len(new_req_ids):
                break
            src_idx = int(src_beam)
            src_slot = (
                self._req_to_slot.get(old_req_ids[src_idx])
                if 0 <= src_idx < len(old_req_ids)
                else None
            )
            val = int(self.slot_latched[src_slot].item()) if src_slot is not None else default_latch
            snap_vals.append(val)

        for dst_i, val in enumerate(snap_vals):
            slot = self._alloc_slot(new_req_ids[dst_i])
            self.slot_latched[slot] = val

    def _alloc_slot(self, req_id: str) -> int:
        slot = self._req_to_slot.get(req_id)
        if slot is not None:
            return slot
        if not self._free_slots:
            raise RuntimeError(
                f"Beryl BRL1 active concurrent requests exceed max_slots={self.max_slots}"
            )
        slot = self._free_slots.pop()
        self._req_to_slot[req_id] = slot
        init_val = 0 if self.has_autoroute else 1
        self.slot_latched[slot] = init_val
        return slot

    def finish_request(self, req_id: str) -> None:
        slot = self._req_to_slot.pop(req_id, None)
        if slot is not None:
            self.slot_latched[slot] = 0
            self._free_slots.append(slot)

    def reset_all_requests(self) -> None:
        self._req_to_slot.clear()
        self._free_slots = list(range(self.max_slots - 1, -1, -1))
        self.slot_latched.zero_()
        self._batch_configured = False

    def configure_batch(
        self,
        row_req_ids: Sequence[str | None],
        row_is_prompt_boundary: Sequence[bool],
        *,
        total_rows: int | None = None,
    ) -> None:
        """Populate fixed-address `row_slots` and `row_is_boundary` for the upcoming forward step.

        Entries with `req_id is None` (disabled requests or prompt body `[0 .. len(P)-2]`) receive
        `slot = -1` and are guaranteed strict `0-ULP` pass-through.
        """
        n = len(row_req_ids)
        if n != len(row_is_prompt_boundary):
            raise ValueError("row_req_ids and row_is_prompt_boundary must have identical length")
        if n > self.max_tokens:
            raise RuntimeError(f"Beryl BRL1 batch tokens ({n}) exceed max_tokens={self.max_tokens}")

        clear_to = min(max(n, int(total_rows or 0), self._last_dirty), self.max_tokens)
        if clear_to > 0:
            slots_list = [-1] * clear_to
            bnd_list = [0] * clear_to
            for i in range(n):
                rid = row_req_ids[i]
                if rid is not None:
                    slots_list[i] = self._alloc_slot(rid)
                    bnd_list[i] = 1 if row_is_prompt_boundary[i] else 0
            # Synchronous copy_ stages through PyTorch's stream-tracked pinned allocator so
            # subsequent CPU calls never clobber an in-flight asynchronous H2D DMA transfer.
            self.row_slots[:clear_to].copy_(torch.tensor(slots_list, dtype=torch.int32))
            self.row_is_boundary[:clear_to].copy_(torch.tensor(bnd_list, dtype=torch.int32))
            if not self.has_autoroute:
                valid = self.row_slots[:clear_to] >= 0
                self.row_gate_buf[:clear_to] = torch.where(valid, 1, 0).to(torch.int32)
        self._last_dirty = n
        self._batch_configured = True

    def apply_site(
        self,
        y2d: torch.Tensor,
        site: int,
        *,
        default_token_gate: torch.Tensor | None = None,
        per_request_gate: bool = False,
        tp_size: int = 1,
        tp_rank: int = 0,
        tp_group: Any = None,
        all_reduce_fn: Any = None,
    ) -> torch.Tensor:
        """Execute read-only AutoRoute probing and/or fused low-rank write at `site`."""
        t_rows = int(y2d.shape[0])
        if t_rows <= 0:
            return y2d
        if t_rows > self.max_tokens:
            raise RuntimeError(f"Beryl BRL1 forward rows ({t_rows}) exceed max_tokens={self.max_tokens}")

        is_capturing = bool(y2d.is_cuda and torch.cuda.is_current_stream_capturing())

        # Direct-call convenience fallback ONLY when NOT capturing a CUDA Graph (never bake
        # synthetic single-call slot writes into a captured serving CUDA Graph!).
        if not self._batch_configured and not is_capturing:
            if not self.has_autoroute:
                if per_request_gate and default_token_gate is not None:
                    self.row_gate_buf[:t_rows] = (default_token_gate[:t_rows] & 1).to(torch.int32)
                else:
                    self.row_gate_buf[:t_rows].fill_(1)
            else:
                if site == self.first_route_site:
                    self.row_slots[:t_rows].fill_(0)
                    self.row_is_boundary[:t_rows].zero_()
                    self.row_is_boundary[t_rows - 1] = 1
                    if t_rows > 1:
                        self.row_slots[: t_rows - 1].fill_(-1)
                    if per_request_gate and default_token_gate is not None:
                        en = (default_token_gate[:t_rows] & 1) != 0
                        self.row_slots[:t_rows] = torch.where(en, self.row_slots[:t_rows], -1)

        r_entry = self._route_sites.get(site)
        if r_entry is not None:
            vec, mu, inv_sd = r_entry
            if site == self.first_route_site:
                self.route_scores[:t_rows].zero_()
            with torch.no_grad():
                dots = torch.matmul(y2d.to(torch.float32), vec)
                self.route_scores[:t_rows].add_((dots - mu) * inv_sd)

                if site == self.last_route_site:
                    slots = self.row_slots[:t_rows]
                    is_bnd = (self.row_is_boundary[:t_rows] != 0) & (slots >= 0)
                    fired = (self.route_scores[:t_rows] > self.route_thresh).to(torch.int32)
                    if tp_size > 1:
                        auth_fired = fired if tp_rank == 0 else torch.zeros_like(fired)
                        if all_reduce_fn is not None:
                            all_reduce_fn(auth_fired, op="sum")
                        else:
                            import torch.distributed as dist

                            if not (dist.is_available() and dist.is_initialized()):
                                raise RuntimeError(
                                    "Beryl BRL1 tp_size > 1 requires all_reduce_fn or initialized torch.distributed"
                                )
                            dist.all_reduce(auth_fired, op=dist.ReduceOp.SUM, group=tp_group)
                        fired = auth_fired

                    # Race-free device latch update (zero `.item()` sync): each active request has at most
                    # one boundary row (`pos == len(P)-1`), while all non-boundary rows target sentinel
                    # `max_slots`, guaranteeing zero index collisions with real request slots `0..max_slots-1`.
                    safe_slots = slots.clamp(min=0, max=self.max_slots - 1).to(torch.long)
                    sentinel = torch.full_like(safe_slots, self.max_slots)
                    write_slots = torch.where(is_bnd, safe_slots, sentinel)
                    write_vals = torch.where(is_bnd, fired, torch.zeros_like(fired))
                    self.slot_latched.scatter_(0, write_slots, write_vals)

                    latched_now = self.slot_latched.index_select(0, safe_slots)
                    self.row_gate_buf[:t_rows] = torch.where(slots >= 0, latched_now, 0)

        blk = self._write_blocks.get(site)
        if blk is None:
            return y2d

        if self.has_autoroute and (self._batch_configured or is_capturing):
            slots = self.row_slots[:t_rows]
            safe_slots = slots.clamp(min=0, max=self.max_slots - 1).to(torch.long)
            latched_now = self.slot_latched.index_select(0, safe_slots)
            self.row_gate_buf[:t_rows] = torch.where(slots >= 0, latched_now, 0)

        gate_slice = self.row_gate_buf[:t_rows]
        if self.use_triton and y2d.is_cuda and y2d.stride(-1) == 1:
            if blk["op_kind"] == BRL_OP_LOWRANK_SILU:
                launch_lowrank_silu_inplace(
                    y2d,
                    blk["B"],    # type: ignore[arg-type]
                    blk["b"],    # type: ignore[arg-type]
                    blk["U_T"],  # type: ignore[arg-type]
                    gate_slice,
                )
            else:
                launch_lowrank_orthorot_inplace(
                    y2d,
                    blk["Q_T"],  # type: ignore[arg-type]
                    blk["M"],    # type: ignore[arg-type]
                    gate_slice,
                )
            return y2d

        if is_capturing:
            raise RuntimeError(
                "Beryl BRL1 CUDA Graph capture requires Triton custom ops (BERYL_USE_TRITON=1)"
            )

        # Exact CPU / non-Triton tensor fallback preserving per-element 0-ULP on zero-delta coordinates.
        with torch.no_grad():
            active_mask = (gate_slice & 1) != 0
            if not bool(torch.any(active_mask).item()):
                return y2d
            idx = torch.nonzero(active_mask, as_tuple=False).squeeze(1)
            y_orig_sub = y2d.index_select(0, idx)
            ys = y_orig_sub.to(torch.float32)
            if blk["op_kind"] == BRL_OP_LOWRANK_SILU:
                b_mat = blk["B"].to(torch.float32)    # type: ignore[union-attr]
                bias = blk["b"].to(torch.float32)     # type: ignore[union-attr]
                u_t = blk["U_T"].to(torch.float32)    # type: ignore[union-attr]
                z = F.silu(F.linear(ys, b_mat, bias))
                delta = z @ u_t
            else:
                q_t = blk["Q_T"].to(torch.float32)    # type: ignore[union-attr]
                m_mat = blk["M"].to(torch.float32)    # type: ignore[union-attr]
                delta = ((ys @ q_t.T) @ m_mat.T) @ q_t
            nz = torch.any(delta != 0.0, dim=-1)
            if bool(torch.any(nz).item()):
                sub_idx = idx[nz]
                updated = torch.where(
                    delta[nz] != 0.0,
                    (ys[nz] + delta[nz]).to(y2d.dtype),
                    y_orig_sub[nz],
                )
                y2d.index_copy_(0, sub_idx, updated)
        return y2d
