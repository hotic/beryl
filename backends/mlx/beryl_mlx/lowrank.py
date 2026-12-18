"""Fused Apple Silicon Metal and pure-MLX runtime for `.bga` embedded `BRL1` low-rank chunks."""

from __future__ import annotations

from typing import Any, Optional, Sequence

import mlx.core as mx
import numpy as np

from beryl.lowrank import (
    BRL_OP_LOWRANK_SILU,
    BRL_OP_ORTHO_ROT,
    LowRankAdapter,
    validate_lowrank_adapter,
)

_MAX_METAL_RANK = 512
_U8_ZERO = mx.array(0, dtype=mx.uint8)
_U8_ONE = mx.array(1, dtype=mx.uint8)
_I32_NEG1 = mx.array(-1, dtype=mx.int32)

_LR_KERNEL_HEADER = r"""
constant constexpr uint kLrThreads = 256u;
constant constexpr uint kLrSimdgroups = kLrThreads / 32u;
constant constexpr uint kLrMaxRank = 512u;

inline float beryl_lr_reduce_sum(float v, threadgroup float *scratch, uint lane, uint sg) {
  const float s = simd_sum(v);
  if (lane == 0u) scratch[sg] = s;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float total = 0.0f;
  for (uint g = 0u; g < kLrSimdgroups; ++g) total += scratch[g];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return total;
}

inline void beryl_lr_reduce_sum4(
    float v0,
    float v1,
    float v2,
    float v3,
    threadgroup float *scratch,
    uint lane,
    uint sg,
    thread float &o0,
    thread float &o1,
    thread float &o2,
    thread float &o3) {
  const float s0 = simd_sum(v0);
  const float s1 = simd_sum(v1);
  const float s2 = simd_sum(v2);
  const float s3 = simd_sum(v3);
  if (lane == 0u) {
    scratch[0u * kLrSimdgroups + sg] = s0;
    scratch[1u * kLrSimdgroups + sg] = s1;
    scratch[2u * kLrSimdgroups + sg] = s2;
    scratch[3u * kLrSimdgroups + sg] = s3;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float t0 = 0.0f;
  float t1 = 0.0f;
  float t2 = 0.0f;
  float t3 = 0.0f;
  for (uint g = 0u; g < kLrSimdgroups; ++g) {
    t0 += scratch[0u * kLrSimdgroups + g];
    t1 += scratch[1u * kLrSimdgroups + g];
    t2 += scratch[2u * kLrSimdgroups + g];
    t3 += scratch[3u * kLrSimdgroups + g];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  o0 = t0;
  o1 = t1;
  o2 = t2;
  o3 = t3;
}

inline float beryl_lr_silu(float u) {
  const float clamped = clamp(u, -60.0f, 60.0f);
  return u / (1.0f + exp(-clamped));
}
"""

_SILU_KERNEL_SOURCE = r"""
  const uint row = threadgroup_position_in_grid.x;
  const uint tid = thread_index_in_threadgroup;
  const uint lane = thread_index_in_simdgroup;
  const uint sg = simdgroup_index_in_threadgroup;

  const uint rank = min(meta[0], kLrMaxRank);
  const uint hidden = meta[1];
  const ulong row_off = ulong(row) * ulong(hidden);

  if ((uint(gate[row]) & 1u) == 0u || rank == 0u) {
    for (uint c = tid; c < hidden; c += kLrThreads) {
      out[row_off + c] = x[row_off + c];
    }
    return;
  }

  threadgroup float scratch[4u * kLrSimdgroups];
  threadgroup float z_buf[kLrMaxRank];
  threadgroup uint tg_any_nz;

  if (tid == 0u) tg_any_nz = 0u;

  for (uint r0 = 0u; r0 < rank; r0 += 4u) {
    const uint r_cnt = min(4u, rank - r0);
    const ulong off0 = ulong(r0 + 0u) * ulong(hidden);
    const ulong off1 = ulong(r0 + 1u) * ulong(hidden);
    const ulong off2 = ulong(r0 + 2u) * ulong(hidden);
    const ulong off3 = ulong(r0 + 3u) * ulong(hidden);

    float d0 = 0.0f;
    float d1 = 0.0f;
    float d2 = 0.0f;
    float d3 = 0.0f;
    for (uint c = tid; c < hidden; c += kLrThreads) {
      const float vx = float(x[row_off + c]);
      d0 = fma(vx, b_mat[off0 + c], d0);
      if (r_cnt > 1u) d1 = fma(vx, b_mat[off1 + c], d1);
      if (r_cnt > 2u) d2 = fma(vx, b_mat[off2 + c], d2);
      if (r_cnt > 3u) d3 = fma(vx, b_mat[off3 + c], d3);
    }

    float s0 = 0.0f;
    float s1 = 0.0f;
    float s2 = 0.0f;
    float s3 = 0.0f;
    beryl_lr_reduce_sum4(d0, d1, d2, d3, scratch, lane, sg, s0, s1, s2, s3);

    if (tid == 0u) {
      const float z0 = beryl_lr_silu(s0 + bias[r0 + 0u]);
      z_buf[r0 + 0u] = z0;
      if (z0 != 0.0f) tg_any_nz = 1u;
      if (r_cnt > 1u) {
        const float z1 = beryl_lr_silu(s1 + bias[r0 + 1u]);
        z_buf[r0 + 1u] = z1;
        if (z1 != 0.0f) tg_any_nz = 1u;
      }
      if (r_cnt > 2u) {
        const float z2 = beryl_lr_silu(s2 + bias[r0 + 2u]);
        z_buf[r0 + 2u] = z2;
        if (z2 != 0.0f) tg_any_nz = 1u;
      }
      if (r_cnt > 3u) {
        const float z3 = beryl_lr_silu(s3 + bias[r0 + 3u]);
        z_buf[r0 + 3u] = z3;
        if (z3 != 0.0f) tg_any_nz = 1u;
      }
    }
  }

  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tg_any_nz == 0u) {
    for (uint c = tid; c < hidden; c += kLrThreads) {
      out[row_off + c] = x[row_off + c];
    }
    return;
  }

  for (uint c = tid; c < hidden; c += kLrThreads) {
    float delta = 0.0f;
    for (uint r = 0u; r < rank; ++r) {
      delta = fma(z_buf[r], u_t[ulong(r) * ulong(hidden) + c], delta);
    }
    if (delta == 0.0f) {
      out[row_off + c] = x[row_off + c];
    } else {
      out[row_off + c] = T(float(x[row_off + c]) + delta);
    }
  }
"""

_ORTHO_KERNEL_SOURCE = r"""
  const uint row = threadgroup_position_in_grid.x;
  const uint tid = thread_index_in_threadgroup;
  const uint lane = thread_index_in_simdgroup;
  const uint sg = simdgroup_index_in_threadgroup;

  const uint rank = min(meta[0], kLrMaxRank);
  const uint hidden = meta[1];
  const ulong row_off = ulong(row) * ulong(hidden);

  if ((uint(gate[row]) & 1u) == 0u || rank == 0u) {
    for (uint c = tid; c < hidden; c += kLrThreads) {
      out[row_off + c] = x[row_off + c];
    }
    return;
  }

  threadgroup float scratch[4u * kLrSimdgroups];
  threadgroup float p_buf[kLrMaxRank];
  threadgroup float c_buf[kLrMaxRank];

  for (uint r0 = 0u; r0 < rank; r0 += 4u) {
    const uint r_cnt = min(4u, rank - r0);
    const ulong off0 = ulong(r0 + 0u) * ulong(hidden);
    const ulong off1 = ulong(r0 + 1u) * ulong(hidden);
    const ulong off2 = ulong(r0 + 2u) * ulong(hidden);
    const ulong off3 = ulong(r0 + 3u) * ulong(hidden);

    float d0 = 0.0f;
    float d1 = 0.0f;
    float d2 = 0.0f;
    float d3 = 0.0f;
    for (uint c = tid; c < hidden; c += kLrThreads) {
      const float vx = float(x[row_off + c]);
      d0 = fma(vx, q_t[off0 + c], d0);
      if (r_cnt > 1u) d1 = fma(vx, q_t[off1 + c], d1);
      if (r_cnt > 2u) d2 = fma(vx, q_t[off2 + c], d2);
      if (r_cnt > 3u) d3 = fma(vx, q_t[off3 + c], d3);
    }

    float s0 = 0.0f;
    float s1 = 0.0f;
    float s2 = 0.0f;
    float s3 = 0.0f;
    beryl_lr_reduce_sum4(d0, d1, d2, d3, scratch, lane, sg, s0, s1, s2, s3);

    if (tid == 0u) {
      p_buf[r0 + 0u] = s0;
      if (r_cnt > 1u) p_buf[r0 + 1u] = s1;
      if (r_cnt > 2u) p_buf[r0 + 2u] = s2;
      if (r_cnt > 3u) p_buf[r0 + 3u] = s3;
    }
  }

  threadgroup_barrier(mem_flags::mem_threadgroup);

  float local_nz = 0.0f;
  for (uint r = tid; r < rank; r += kLrThreads) {
    const ulong m_off = ulong(r) * ulong(rank);
    float ci = 0.0f;
    for (uint j = 0u; j < rank; ++j) {
      ci = fma(m_mat[m_off + j], p_buf[j], ci);
    }
    c_buf[r] = ci;
    if (ci != 0.0f) local_nz = 1.0f;
  }

  const float tot_nz = beryl_lr_reduce_sum(local_nz, scratch, lane, sg);
  if (tot_nz == 0.0f) {
    for (uint c = tid; c < hidden; c += kLrThreads) {
      out[row_off + c] = x[row_off + c];
    }
    return;
  }

  for (uint c = tid; c < hidden; c += kLrThreads) {
    float delta = 0.0f;
    for (uint r = 0u; r < rank; ++r) {
      delta = fma(c_buf[r], q_t[ulong(r) * ulong(hidden) + c], delta);
    }
    if (delta == 0.0f) {
      out[row_off + c] = x[row_off + c];
    } else {
      out[row_off + c] = T(float(x[row_off + c]) + delta);
    }
  }
"""

_SILU_METAL_KERNEL = None
_ORTHO_METAL_KERNEL = None


def _get_silu_metal_kernel():
    global _SILU_METAL_KERNEL
    if _SILU_METAL_KERNEL is None:
        _SILU_METAL_KERNEL = mx.fast.metal_kernel(
            name="beryl_brl1_silu_mlx",
            input_names=["x", "b_mat", "bias", "u_t", "gate", "meta"],
            output_names=["out"],
            source=_SILU_KERNEL_SOURCE,
            header=_LR_KERNEL_HEADER,
            ensure_row_contiguous=True,
        )
    return _SILU_METAL_KERNEL


def _get_ortho_metal_kernel():
    global _ORTHO_METAL_KERNEL
    if _ORTHO_METAL_KERNEL is None:
        _ORTHO_METAL_KERNEL = mx.fast.metal_kernel(
            name="beryl_brl1_ortho_mlx",
            input_names=["x", "q_t", "m_mat", "gate", "meta"],
            output_names=["out"],
            source=_ORTHO_KERNEL_SOURCE,
            header=_LR_KERNEL_HEADER,
            ensure_row_contiguous=True,
        )
    return _ORTHO_METAL_KERNEL


def _metal_available() -> bool:
    try:
        return mx.metal.is_available() and mx.default_device() == mx.gpu
    except Exception:
        return False


def apply_lowrank_silu_metal(
    x_2d: mx.array,
    b_mat: mx.array,
    bias: mx.array,
    u_t: mx.array,
    gate: mx.array,
    meta: mx.array,
) -> mx.array:
    """Execute fused Metal `OP_LOWRANK_SILU` kernel on 2D `[rows, hidden]` tensor.

    Automatically falls back to pure MLX when `rank > _MAX_METAL_RANK` (512) or Metal GPU
    is unavailable so threadgroup buffers are never written out of bounds.
    """
    rows, hidden = int(x_2d.shape[0]), int(x_2d.shape[1])
    rank = int(b_mat.shape[0])
    if rank < 1 or int(b_mat.shape[1]) != hidden or int(u_t.shape[0]) != rank or int(u_t.shape[1]) != hidden:
        raise ValueError(
            f"OP_LOWRANK_SILU shape mismatch: x={tuple(x_2d.shape)}, B={tuple(b_mat.shape)}, U_T={tuple(u_t.shape)}"
        )
    if rows == 0:
        return x_2d
    if rank > _MAX_METAL_RANK or not _metal_available() or x_2d.dtype not in (mx.bfloat16, mx.float16, mx.float32):
        return apply_lowrank_silu_pure(x_2d, b_mat, bias, u_t, gate)
    kernel = _get_silu_metal_kernel()
    (out,) = kernel(
        inputs=[x_2d, b_mat, bias, u_t, gate, meta],
        template=[("T", x_2d.dtype)],
        grid=(rows * 256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(rows, hidden)],
        output_dtypes=[x_2d.dtype],
    )
    return out


def apply_lowrank_silu_pure(
    x_2d: mx.array,
    b_mat: mx.array,
    bias: mx.array,
    u_t: mx.array,
    gate: mx.array,
) -> mx.array:
    """Pure `mlx.core` `OP_LOWRANK_SILU` fallback preserving strict 0-ULP on gate=0 or zero-delta."""
    en = (gate.astype(mx.uint32) & 1) != 0
    y_f = x_2d.astype(mx.float32)
    u = y_f @ b_mat.T + bias[None, :]
    z = u / (1.0 + mx.exp(-mx.clip(u, -60.0, 60.0)))
    delta = z @ u_t
    write_mask = en[:, None] & (delta != 0.0)
    return mx.where(write_mask, (y_f + delta).astype(x_2d.dtype), x_2d)


def apply_ortho_rot_metal(
    x_2d: mx.array,
    q_t: mx.array,
    m_mat: mx.array,
    gate: mx.array,
    meta: mx.array,
) -> mx.array:
    """Execute fused Metal `OP_ORTHO_ROT` kernel on 2D `[rows, hidden]` tensor.

    Automatically falls back to pure MLX when `rank > _MAX_METAL_RANK` (512) or Metal GPU
    is unavailable so threadgroup buffers are never written out of bounds.
    """
    rows, hidden = int(x_2d.shape[0]), int(x_2d.shape[1])
    rank = int(q_t.shape[0])
    if rank < 2 or int(q_t.shape[1]) != hidden or tuple(m_mat.shape) != (rank, rank):
        raise ValueError(
            f"OP_ORTHO_ROT shape mismatch: x={tuple(x_2d.shape)}, Q_T={tuple(q_t.shape)}, M={tuple(m_mat.shape)}"
        )
    if rows == 0:
        return x_2d
    if rank > _MAX_METAL_RANK or not _metal_available() or x_2d.dtype not in (mx.bfloat16, mx.float16, mx.float32):
        return apply_ortho_rot_pure(x_2d, q_t, m_mat, gate)
    kernel = _get_ortho_metal_kernel()
    (out,) = kernel(
        inputs=[x_2d, q_t, m_mat, gate, meta],
        template=[("T", x_2d.dtype)],
        grid=(rows * 256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(rows, hidden)],
        output_dtypes=[x_2d.dtype],
    )
    return out


def apply_ortho_rot_pure(
    x_2d: mx.array,
    q_t: mx.array,
    m_mat: mx.array,
    gate: mx.array,
) -> mx.array:
    """Pure `mlx.core` `OP_ORTHO_ROT` fallback preserving strict 0-ULP on gate=0 or zero-delta."""
    en = (gate.astype(mx.uint32) & 1) != 0
    y_f = x_2d.astype(mx.float32)
    proj = y_f @ q_t.T
    rot_delta = proj @ m_mat.T
    delta = rot_delta @ q_t
    write_mask = en[:, None] & (delta != 0.0)
    return mx.where(write_mask, (y_f + delta).astype(x_2d.dtype), x_2d)


class MLXLowRankSidecar:
    """Apple Silicon MLX runtime for `.bga` embedded `BRL1` low-rank subspace adapters.

    Supports:
    - Fused Metal kernels and pure-MLX fallbacks for `OP_LOWRANK_SILU` and `OP_ORTHO_ROT`.
    - Strict `0-ULP` bitwise pass-through on disabled rows, prompt body `[0..len(P)-2]`,
      and zero-delta coordinates.
    - Read-only upstream `AutoRoute` boundary probes (`boundary_k == 1`) with continuous-batching
      per-request `slot_latched` state and automatic single-stream default boundary tracking.
    """

    def __init__(
        self,
        adapter: LowRankAdapter,
        *,
        force_pure: bool = False,
        max_slots: int = 4096,
    ) -> None:
        validate_lowrank_adapter(adapter)
        self.adapter = adapter
        self.n_layers = int(adapter.n_layers)
        self.n_embd = int(adapter.n_embd)
        self.n_sites = 2 * self.n_layers
        self.force_pure = bool(force_pure)
        self.max_slots = max(64, int(max_slots))

        self._write_blocks: dict[int, dict[str, Any]] = {}
        active = [False] * self.n_sites
        for blk in adapter.blocks:
            active[blk.site] = True
            meta = mx.array(np.array([blk.rank, self.n_embd], dtype=np.uint32))
            if blk.op_kind == BRL_OP_LOWRANK_SILU:
                assert blk.B is not None and blk.b is not None and blk.U_T is not None
                self._write_blocks[blk.site] = {
                    "op_kind": BRL_OP_LOWRANK_SILU,
                    "rank": int(blk.rank),
                    "B": mx.array(np.ascontiguousarray(blk.B, dtype=np.float32)),
                    "b": mx.array(np.ascontiguousarray(blk.b, dtype=np.float32)),
                    "U_T": mx.array(np.ascontiguousarray(blk.U_T, dtype=np.float32)),
                    "meta": meta,
                }
            elif blk.op_kind == BRL_OP_ORTHO_ROT:
                assert blk.Q_T is not None and blk.M is not None
                self._write_blocks[blk.site] = {
                    "op_kind": BRL_OP_ORTHO_ROT,
                    "rank": int(blk.rank),
                    "Q_T": mx.array(np.ascontiguousarray(blk.Q_T, dtype=np.float32)),
                    "M": mx.array(np.ascontiguousarray(blk.M, dtype=np.float32)),
                    "meta": meta,
                }
            else:
                raise ValueError(f"Unsupported BRL1 op_kind={blk.op_kind}")

        self._route_sites: dict[int, tuple[mx.array, float, float]] = {}
        self.first_route_site: int = -1
        self.last_route_site: int = -1
        self.route_thresh: float = 0.0
        if adapter.route_probe is not None:
            rp = adapter.route_probe
            self.route_thresh = float(rp.thresh)
            self.first_route_site = int(rp.sites[0])
            self.last_route_site = int(rp.sites[-1])
            for idx, rs in enumerate(rp.sites):
                active[int(rs)] = True
                vec = mx.array(np.ascontiguousarray(rp.vecs[idx], dtype=np.float32))
                self._route_sites[int(rs)] = (vec, float(rp.mus[idx]), float(rp.inv_sds[idx]))

        self.active_sites: tuple[bool, ...] = tuple(active)
        self.write_sites: tuple[int, ...] = tuple(sorted(self._write_blocks.keys()))
        self.route_sites: tuple[int, ...] = tuple(sorted(self._route_sites.keys()))

        # Extra sentinel slot at index `max_slots` absorbs non-boundary scatter writes safely.
        self.slot_latched: mx.array = mx.zeros((self.max_slots + 1,), dtype=mx.uint8)
        self._req_to_slot: dict[str, int] = {}
        self._free_slots: list[int] = list(range(self.max_slots - 1, -1, -1))

        self._route_scores: Optional[mx.array] = None
        self._batch_configured: bool = False
        self._configured_rows: int = 0
        self._row_slots: Optional[mx.array] = None
        self._row_is_boundary: Optional[mx.array] = None
        self._has_any_boundary: bool = False
        self._has_any_active_slot: bool = False
        # Single-stream `(slot, is_boundary)` fallback when VLM vision embeddings expand `T` inside `model(...)`.
        self._single_stream_boundary: Optional[tuple[int, bool]] = None

    @property
    def has_autoroute(self) -> bool:
        return bool(self._route_sites)

    def site_active(self, site: int) -> bool:
        return 0 <= site < self.n_sites and self.active_sites[site]

    def reset_forward(self) -> None:
        """Clear per-forward AutoRoute score accumulator before layer 0."""
        self._route_scores = None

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
        """Release request slot and clear its latched gate on completion or cancellation."""
        slot = self._req_to_slot.pop(req_id, None)
        if slot is not None:
            self.slot_latched[slot] = 0
            self._free_slots.append(slot)

    def reset_all_requests(self) -> None:
        """Reset all allocated slots and clear current batch configuration."""
        self._req_to_slot.clear()
        self._free_slots = list(range(self.max_slots - 1, -1, -1))
        self.slot_latched = mx.zeros((self.max_slots + 1,), dtype=mx.uint8)
        self.clear_batch()

    def clear_batch(self) -> None:
        """Clear explicit per-forward batch configuration so single-stream defaults apply."""
        self._batch_configured = False
        self._configured_rows = 0
        self._row_slots = None
        self._row_is_boundary = None
        self._has_any_boundary = False
        self._has_any_active_slot = False
        self._single_stream_boundary = None

    def active_request_ids(self) -> set[str]:
        return set(self._req_to_slot.keys())

    def get_latched_gate(self, req_id: str) -> Optional[int]:
        slot = self._req_to_slot.get(req_id)
        if slot is None:
            return None
        mx.eval(self.slot_latched)
        return int(self.slot_latched[slot].item())

    def last_route_scores(self) -> np.ndarray:
        if self._route_scores is None:
            return np.zeros((0,), dtype=np.float32)
        mx.eval(self._route_scores)
        return np.asarray(self._route_scores, dtype=np.float32)

    def configure_batch(
        self,
        row_req_ids: Sequence[Optional[str]],
        row_is_prompt_boundary: Sequence[bool],
    ) -> None:
        """Configure per-row request slots and prompt-boundary flags for the upcoming forward.

        Rows with `req_id is None` (disabled requests, intermediate prefill chunks, or prompt
        body `[0..len(P)-2]`) receive `slot = -1` and strict `0-ULP` pass-through.
        """
        n = len(row_req_ids)
        if n != len(row_is_prompt_boundary):
            raise ValueError("row_req_ids and row_is_prompt_boundary must have identical length")
        slots = np.full((n,), -1, dtype=np.int32)
        bnds = np.zeros((n,), dtype=np.uint8)
        any_bnd = False
        any_active = False
        seen_boundary_slots: set[int] = set()
        for i in range(n):
            rid = row_req_ids[i]
            if rid is not None:
                slot = self._alloc_slot(rid)
                slots[i] = slot
                any_active = True
                if row_is_prompt_boundary[i]:
                    if slot in seen_boundary_slots:
                        raise ValueError(
                            f"Duplicate prompt boundary (is_prompt_boundary=True) for request {rid!r} "
                            f"(slot {slot}) in the same batch"
                        )
                    seen_boundary_slots.add(slot)
                    bnds[i] = 1
                    any_bnd = True
        self._row_slots = mx.array(slots)
        self._row_is_boundary = mx.array(bnds)
        self._configured_rows = n
        self._has_any_boundary = any_bnd
        self._has_any_active_slot = any_active
        self._batch_configured = True
        # Detect single-stream prompt boundary pattern `[None, ..., rid]` (for VLM vision-token expansion).
        if (
            n >= 1
            and slots[-1] >= 0
            and bnds[-1] == 1
            and bool(np.all(slots[:-1] < 0))
        ):
            self._single_stream_boundary = (int(slots[-1]), True)
        else:
            self._single_stream_boundary = None

    def _resolve_default_slots_and_boundaries(
        self,
        orig_shape: tuple[int, ...],
        rows: int,
    ) -> tuple[mx.array, mx.array, bool]:
        """Default single-stream boundary plan when `configure_batch` was not called.

        - `T > 1`: final token of each batch stream is the prompt boundary (`is_boundary = True`),
          earlier tokens `0..T-2` have `slot = -1` (0-ULP prompt body).
        - `T == 1`: reuses the previously latched slot state with `is_boundary = False`.
        """
        if len(orig_shape) == 3:
            bsz, seqlen = int(orig_shape[0]), int(orig_shape[1])
        elif len(orig_shape) == 2:
            bsz, seqlen = 1, int(orig_shape[0])
        else:
            bsz, seqlen = 1, 1

        slots_np = np.full((rows,), -1, dtype=np.int32)
        bnds_np = np.zeros((rows,), dtype=np.uint8)
        any_bnd = seqlen > 1
        for bi in range(bsz):
            slot = self._alloc_slot(f"__beryl_default_stream_{bi}")
            if seqlen > 1:
                pos = bi * seqlen + (seqlen - 1)
                slots_np[pos] = slot
                bnds_np[pos] = 1
            else:
                slots_np[bi] = slot
        return mx.array(slots_np), mx.array(bnds_np), any_bnd

    def _apply_write_block(self, x_2d: mx.array, blk: dict[str, Any], gate: mx.array) -> mx.array:
        use_metal = (
            (not self.force_pure)
            and _metal_available()
            and (x_2d.dtype in (mx.bfloat16, mx.float16, mx.float32))
            and (int(blk["rank"]) <= _MAX_METAL_RANK)
        )
        if blk["op_kind"] == BRL_OP_LOWRANK_SILU:
            if use_metal:
                return apply_lowrank_silu_metal(x_2d, blk["B"], blk["b"], blk["U_T"], gate, blk["meta"])
            return apply_lowrank_silu_pure(x_2d, blk["B"], blk["b"], blk["U_T"], gate)
        if use_metal:
            return apply_ortho_rot_metal(x_2d, blk["Q_T"], blk["M"], gate, blk["meta"])
        return apply_ortho_rot_pure(x_2d, blk["Q_T"], blk["M"], gate)

    def apply_site(
        self,
        x: mx.array,
        site: int,
        *,
        token_gate: Optional[mx.array] = None,
        explicit_token_gate: bool = False,
    ) -> mx.array:
        """Execute read-only AutoRoute probing and/or low-rank write at `site`."""
        if not self.site_active(site) or x.shape[-1] != self.n_embd:
            return x
        orig_shape = x.shape
        rows = int(x.size // self.n_embd)
        if rows <= 0:
            return x

        x_2d = x.reshape((rows, self.n_embd))
        tg_u8: Optional[mx.array] = None
        if token_gate is not None:
            tg_u8 = token_gate.astype(mx.uint8).reshape((rows,)) & _U8_ONE

        # Resolve per-row slots and boundary flags.
        slots: Optional[mx.array] = None
        is_bnd: Optional[mx.array] = None
        any_bnd = False

        if self._batch_configured:
            if not self._has_any_active_slot:
                return x
            if self._configured_rows == rows and self._row_slots is not None and self._row_is_boundary is not None:
                slots = self._row_slots
                is_bnd = self._row_is_boundary
                any_bnd = self._has_any_boundary
            elif (
                self._single_stream_boundary is not None
                and (len(orig_shape) == 2 or (len(orig_shape) == 3 and int(orig_shape[0]) == 1))
            ):
                # VLM prefill expanded vision tokens inside `model(...)`: boundary remains final token `rows - 1`.
                s_slot, s_bnd = self._single_stream_boundary
                slots_np = np.full((rows,), -1, dtype=np.int32)
                bnds_np = np.zeros((rows,), dtype=np.uint8)
                slots_np[rows - 1] = s_slot
                bnds_np[rows - 1] = 1 if s_bnd else 0
                slots = mx.array(slots_np)
                is_bnd = mx.array(bnds_np)
                any_bnd = s_bnd
            else:
                # Fail closed on batch-size mismatch so no row is accidentally mutated.
                return x
            if tg_u8 is not None:
                en_mask = tg_u8 != 0
                slots = mx.where(en_mask, slots, _I32_NEG1)
                is_bnd = mx.where(en_mask, is_bnd, _U8_ZERO)
        elif self.has_autoroute:
            slots, is_bnd, any_bnd = self._resolve_default_slots_and_boundaries(orig_shape, rows)
            if tg_u8 is not None:
                en_mask = tg_u8 != 0
                slots = mx.where(en_mask, slots, _I32_NEG1)
                is_bnd = mx.where(en_mask, is_bnd, _U8_ZERO)

        # 1. Read-only upstream AutoRoute probe (never mutates `x`).
        r_entry = self._route_sites.get(site)
        if r_entry is not None and any_bnd and slots is not None and is_bnd is not None:
            vec, mu, inv_sd = r_entry
            dots = x_2d.astype(mx.float32) @ vec
            delta_s = (dots - mu) * inv_sd
            if site == self.first_route_site or self._route_scores is None or self._route_scores.shape[0] != rows:
                self._route_scores = delta_s
            else:
                self._route_scores = self._route_scores + delta_s

            if site == self.last_route_site:
                bnd_active = (is_bnd != 0) & (slots >= 0)
                fired = (self._route_scores > self.route_thresh).astype(mx.uint8)
                safe_slots = mx.clip(slots, 0, self.max_slots - 1)
                sentinel = mx.full((rows,), self.max_slots, dtype=mx.int32)
                write_slots = mx.where(bnd_active, safe_slots, sentinel)
                write_vals = mx.where(bnd_active, fired, _U8_ZERO)
                self.slot_latched[write_slots] = write_vals

        # 2. Sparse low-rank write block.
        blk = self._write_blocks.get(site)
        if blk is None:
            return x

        if slots is not None:
            safe_slots = mx.clip(slots, 0, self.max_slots - 1)
            latched = self.slot_latched[safe_slots]
            row_gate = mx.where(slots >= 0, latched, _U8_ZERO)
        elif explicit_token_gate and tg_u8 is not None:
            row_gate = tg_u8
        else:
            if len(orig_shape) == 3 and int(orig_shape[1]) > 1:
                bsz, seqlen = int(orig_shape[0]), int(orig_shape[1])
                g_np = np.zeros((bsz, seqlen), dtype=np.uint8)
                g_np[:, -1] = 1
                row_gate = mx.array(g_np.reshape(-1))
            else:
                row_gate = mx.ones((rows,), dtype=mx.uint8)
            if tg_u8 is not None:
                row_gate = row_gate & tg_u8

        out_2d = self._apply_write_block(x_2d, blk, row_gate)
        return out_2d.reshape(orig_shape)
