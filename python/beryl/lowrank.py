"""Pure-NumPy codec, validator, and reference operator for `.bga` embedded `BRL1` low-rank chunks.

`BRL1` is an optional trailing chunk inside a `.bga` container (marked by `BGA_FLAG_HAS_BRL`)
carrying end-to-end trained low-rank residual-stream subspace operators (`OP_LOWRANK_SILU` and
`OP_ORTHO_ROT`) with an optional read-only upstream prompt-boundary router (`boundary_k = 1`).

Zero PyTorch dependency: keeps `beryl.lowrank` an independent leaf module.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import struct
from typing import Sequence
import zlib

import numpy as np

BRL_MAGIC = 0x314C5242  # "BRL1"
BRL_VERSION = 1
BRL_HEADER_SIZE = 64
BRL_BLOCK_HEADER_SIZE = 8
BRL_CRC_OFFSET = 32

BRL_DTYPE_FP16 = 0
BRL_DTYPE_BF16 = 1
BRL_DTYPE_FP32 = 2

BRL_OP_LOWRANK_SILU = 0
BRL_OP_ORTHO_ROT = 1

BRL_CAP_LOWRANK_SILU = 1 << 0
BRL_CAP_ORTHO_ROT = 1 << 1
BRL_CAP_AUTO_ROUTE = 1 << 2
BRL_SUPPORTED_CAPS = BRL_CAP_LOWRANK_SILU | BRL_CAP_ORTHO_ROT | BRL_CAP_AUTO_ROUTE

BRL_UNVERIFIED_FINGERPRINT = b"\x00" * 24

_HEADER_FMT = "<IHHIIHHHHQII24s"
_BLOCK_FMT = "<IHBB"
assert struct.calcsize(_HEADER_FMT) == BRL_HEADER_SIZE
assert struct.calcsize(_BLOCK_FMT) == BRL_BLOCK_HEADER_SIZE

_LE_F2 = np.dtype("<f2")
_LE_F4 = np.dtype("<f4")
_LE_U2 = np.dtype("<u2")
_LE_U4 = np.dtype("<u4")


def make_model_fingerprint(model_id: str, n_layers: int, n_embd: int) -> bytes:
    """Compute canonical 24-byte SHA-256 model/geometry fingerprint."""
    if not model_id or not model_id.strip():
        raise ValueError("canonical model_id must be a non-empty string")
    return hashlib.sha256(f"{model_id}:{int(n_layers)}:{int(n_embd)}".encode("utf-8")).digest()[:24]


def _f32_to_bf16_le_u16(arr: np.ndarray) -> np.ndarray:
    """Round-to-nearest-even FP32 -> BF16 raw little-endian uint16 (pure NumPy)."""
    f32 = np.ascontiguousarray(arr, dtype=_LE_F4)
    u32 = f32.view(_LE_U4)
    lsb = (u32 >> np.uint32(16)) & np.uint32(1)
    rounding_bias = np.uint32(0x7FFF) + lsb
    is_nan = np.isnan(f32)
    rounded = ((u32 + rounding_bias) >> np.uint32(16)).astype(_LE_U2)
    if np.any(is_nan):
        rounded = np.where(is_nan, ((u32 >> np.uint32(16)) | np.uint32(0x0040)).astype(_LE_U2), rounded)
    return np.ascontiguousarray(rounded, dtype=_LE_U2)


def _bf16_le_u16_to_f32(raw_u16: np.ndarray) -> np.ndarray:
    u32 = raw_u16.astype(_LE_U4) << np.uint32(16)
    return u32.view(_LE_F4)


def _encode_matrix(arr: np.ndarray, dtype_code: int) -> bytes:
    arr_f32 = np.asarray(arr, dtype=np.float32)
    if not np.all(np.isfinite(arr_f32)):
        raise ValueError("Non-finite (NaN/Inf) value encountered before matrix encoding")
    if dtype_code == BRL_DTYPE_FP16:
        with np.errstate(over="ignore", invalid="ignore"):
            enc = np.ascontiguousarray(arr_f32, dtype=_LE_F2)
        if not np.all(np.isfinite(enc)):
            raise ValueError("Overflow to Inf/NaN when encoding matrix to FP16")
        return enc.tobytes()
    if dtype_code == BRL_DTYPE_BF16:
        enc_u16 = _f32_to_bf16_le_u16(arr_f32)
        if not np.all(np.isfinite(_bf16_le_u16_to_f32(enc_u16))):
            raise ValueError("Overflow to Inf/NaN when encoding matrix to BF16")
        return enc_u16.tobytes()
    if dtype_code == BRL_DTYPE_FP32:
        return np.ascontiguousarray(arr_f32, dtype=_LE_F4).tobytes()
    raise ValueError(f"Unsupported dtype_code={dtype_code}")


def _decode_matrix(
    buf: bytes | memoryview,
    offset: int,
    shape: tuple[int, ...],
    dtype_code: int,
) -> tuple[np.ndarray, int]:
    count = int(np.prod(shape))
    if dtype_code == BRL_DTYPE_FP16:
        nbytes = count * 2
        if offset + nbytes > len(buf):
            raise ValueError("Truncated FP16 matrix payload")
        arr = np.frombuffer(buf, dtype=_LE_F2, count=count, offset=offset).reshape(shape).astype(np.float32)
        return arr, offset + nbytes
    if dtype_code == BRL_DTYPE_BF16:
        nbytes = count * 2
        if offset + nbytes > len(buf):
            raise ValueError("Truncated BF16 matrix payload")
        raw = np.frombuffer(buf, dtype=_LE_U2, count=count, offset=offset).reshape(shape)
        return _bf16_le_u16_to_f32(raw).copy(), offset + nbytes
    if dtype_code == BRL_DTYPE_FP32:
        nbytes = count * 4
        if offset + nbytes > len(buf):
            raise ValueError("Truncated FP32 matrix payload")
        arr = np.frombuffer(buf, dtype=_LE_F4, count=count, offset=offset).reshape(shape).astype(np.float32, copy=True)
        return arr, offset + nbytes
    raise ValueError(f"Unsupported dtype_code={dtype_code}")


def _quantize_roundtrip_matrix(arr: np.ndarray, dtype_code: int) -> np.ndarray:
    """Return the exact float32 values that survive wire encoding at `dtype_code`."""
    raw = _encode_matrix(arr, dtype_code)
    decoded, _ = _decode_matrix(raw, 0, tuple(arr.shape), dtype_code)
    return decoded


def _assert_finite_array(name: str, arr: np.ndarray) -> None:
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains non-finite (NaN/Inf) entries")


def _compute_chunk_crc32(chunk: bytes | bytearray | memoryview) -> int:
    """Compute IEEE CRC-32 over a `BRL1` chunk with bytes [32:36] zeroed."""
    mv = memoryview(chunk)
    header_zero = (
        bytes(mv[:BRL_CRC_OFFSET])
        + b"\x00\x00\x00\x00"
        + bytes(mv[BRL_CRC_OFFSET + 4 : BRL_HEADER_SIZE])
    )
    crc_h = zlib.crc32(header_zero)
    return zlib.crc32(mv[BRL_HEADER_SIZE:], crc_h) & 0xFFFFFFFF


@dataclass(frozen=True)
class LowRankWriteBlock:
    """Single sparse residual write site block (FP32 in-memory canonical form).

    - `BRL_OP_LOWRANK_SILU`: `B` [r, N], `b` [r], `U_T` [r, N]; `delta = SiLU(y @ B.T + b) @ U_T`
    - `BRL_OP_ORTHO_ROT`:    `Q_T` [r, N] (`Q_T @ Q_T.T = I_r`), `M` [r, r] (`R - I_r`, `R in SO(r)`), `r >= 2`
    """

    site: int
    rank: int
    op_kind: int
    B: np.ndarray | None = None
    b: np.ndarray | None = None
    U_T: np.ndarray | None = None
    Q_T: np.ndarray | None = None
    M: np.ndarray | None = None


@dataclass(frozen=True)
class LowRankRouteProbe:
    """Read-only upstream prompt-boundary Fisher-LDA router (`0-ULP` when `score <= thresh`).

    v1 fixes `boundary_k == 1`: `score()` strictly accepts a single 1D boundary vector `[N]`
    per route site and never averages multi-token sequences implicitly.
    """

    sites: tuple[int, ...]
    boundary_k: int
    thresh: float
    vecs: np.ndarray     # [m, N] unit-norm float32
    mus: np.ndarray      # [m] float32
    inv_sds: np.ndarray  # [m] strictly positive float32

    def score(self, site_acts: dict[int, np.ndarray]) -> float:
        d = int(self.vecs.shape[1])
        total = 0.0
        for idx, s in enumerate(self.sites):
            y = np.asarray(site_acts[s], dtype=np.float64)
            if y.ndim != 1 or y.shape != (d,):
                raise ValueError(
                    f"LowRankRouteProbe.score expects pre-sliced 1D boundary vector of shape ({d},) "
                    f"at site {s}, got {y.shape}"
                )
            if not np.all(np.isfinite(y)):
                raise ValueError(f"Non-finite boundary activation at route site {s}")
            dot = float(np.dot(y, self.vecs[idx].astype(np.float64)))
            total += (dot - float(self.mus[idx])) * float(self.inv_sds[idx])
        return total

    def with_threshold_shift(self, delta_mu_neg: float) -> LowRankRouteProbe:
        """Zero-training additive threshold shift for aggressive quantization deployment."""
        if not np.isfinite(delta_mu_neg):
            raise ValueError(f"delta_mu_neg must be finite, got {delta_mu_neg}")
        return LowRankRouteProbe(
            sites=self.sites,
            boundary_k=self.boundary_k,
            thresh=float(self.thresh + delta_mu_neg),
            vecs=self.vecs.copy(),
            mus=self.mus.copy(),
            inv_sds=self.inv_sds.copy(),
        )


@dataclass(frozen=True)
class LowRankAdapter:
    """In-memory representation of a validated `BRL1` low-rank residual-stream chunk."""

    n_layers: int
    n_embd: int
    blocks: tuple[LowRankWriteBlock, ...]
    route_probe: LowRankRouteProbe | None = None
    dtype_code: int = BRL_DTYPE_FP16
    model_fingerprint: bytes = BRL_UNVERIFIED_FINGERPRINT

    @property
    def hidden_size(self) -> int:
        return self.n_embd

    @property
    def n_sites(self) -> int:
        return 2 * self.n_layers

    def required_caps(self) -> int:
        caps = 0
        for blk in self.blocks:
            if blk.op_kind == BRL_OP_LOWRANK_SILU:
                caps |= BRL_CAP_LOWRANK_SILU
            elif blk.op_kind == BRL_OP_ORTHO_ROT:
                caps |= BRL_CAP_ORTHO_ROT
            else:
                raise ValueError(f"Unknown op_kind={blk.op_kind}")
        if self.route_probe is not None:
            caps |= BRL_CAP_AUTO_ROUTE
        return caps

    def residual_digest(self, length: int = 12) -> str:
        """Deterministic content hash over the canonical encoded `BRL1` chunk bytes."""
        return hashlib.sha256(encode_lowrank_bytes(self)).hexdigest()[:length]

    def summary(self) -> dict[str, object]:
        op_names = {BRL_OP_LOWRANK_SILU: "LOWRANK_SILU", BRL_OP_ORTHO_ROT: "ORTHO_ROT"}
        dtype_names = {BRL_DTYPE_FP16: "fp16", BRL_DTYPE_BF16: "bf16", BRL_DTYPE_FP32: "fp32"}
        return {
            "magic": "BRL1",
            "version": BRL_VERSION,
            "n_layers": self.n_layers,
            "n_embd": self.n_embd,
            "dtype": dtype_names.get(self.dtype_code, str(self.dtype_code)),
            "n_write_sites": len(self.blocks),
            "write_sites": [blk.site for blk in self.blocks],
            "ranks": sorted({blk.rank for blk in self.blocks}),
            "ops": sorted({op_names.get(blk.op_kind, str(blk.op_kind)) for blk in self.blocks}),
            "has_autoroute": self.route_probe is not None,
            "route_sites": list(self.route_probe.sites) if self.route_probe is not None else [],
            "route_thresh": float(self.route_probe.thresh) if self.route_probe is not None else None,
            "model_fingerprint": self.model_fingerprint.hex(),
        }


def validate_lowrank_adapter(adapter: LowRankAdapter, *, check_orthogonality: bool = True) -> None:
    """Enforce all `BRL1` structural, causal, dimensional, finiteness, and algebraic invariants."""
    if adapter.n_layers <= 0 or adapter.n_embd <= 0:
        raise ValueError(f"Invalid BRL1 geometry: L={adapter.n_layers}, N={adapter.n_embd}")
    if adapter.dtype_code not in (BRL_DTYPE_FP16, BRL_DTYPE_BF16, BRL_DTYPE_FP32):
        raise ValueError(f"Invalid BRL1 dtype_code={adapter.dtype_code}")
    if not isinstance(adapter.model_fingerprint, (bytes, bytearray)) or len(adapter.model_fingerprint) != 24:
        raise ValueError(f"model_fingerprint must be 24 bytes, got {len(adapter.model_fingerprint)}")
    if not adapter.blocks:
        raise ValueError("BRL1 requires at least one write site block")

    max_site = 2 * adapter.n_layers
    prev_site = -1
    ortho_tol = {BRL_DTYPE_FP32: 1e-3, BRL_DTYPE_FP16: 2e-2, BRL_DTYPE_BF16: 6e-2}[adapter.dtype_code]
    unit_tol = {BRL_DTYPE_FP32: 1e-3, BRL_DTYPE_FP16: 2e-2, BRL_DTYPE_BF16: 5e-2}[adapter.dtype_code]

    for blk in adapter.blocks:
        if not (0 <= blk.site < max_site):
            raise ValueError(f"Write site {blk.site} out of range [0, {max_site})")
        if blk.site <= prev_site:
            raise ValueError("Write sites must be strictly ascending without duplicates")
        prev_site = blk.site
        if not (1 <= blk.rank <= adapter.n_embd):
            raise ValueError(f"Invalid rank {blk.rank} for N={adapter.n_embd}")

        if blk.op_kind == BRL_OP_LOWRANK_SILU:
            if blk.B is None or blk.b is None or blk.U_T is None:
                raise ValueError(f"Site {blk.site}: OP_LOWRANK_SILU requires B, b, U_T")
            if blk.B.shape != (blk.rank, adapter.n_embd):
                raise ValueError(f"Site {blk.site}: B shape {blk.B.shape} != {(blk.rank, adapter.n_embd)}")
            if blk.b.shape != (blk.rank,):
                raise ValueError(f"Site {blk.site}: b shape {blk.b.shape} != {(blk.rank,)}")
            if blk.U_T.shape != (blk.rank, adapter.n_embd):
                raise ValueError(f"Site {blk.site}: U_T shape {blk.U_T.shape} != {(blk.rank, adapter.n_embd)}")
            _assert_finite_array(f"site {blk.site} B", blk.B)
            _assert_finite_array(f"site {blk.site} b", blk.b)
            _assert_finite_array(f"site {blk.site} U_T", blk.U_T)
        elif blk.op_kind == BRL_OP_ORTHO_ROT:
            if blk.rank < 2:
                raise ValueError(f"Site {blk.site}: OP_ORTHO_ROT requires rank >= 2 (SO(1) is trivial identity)")
            if blk.Q_T is None or blk.M is None:
                raise ValueError(f"Site {blk.site}: OP_ORTHO_ROT requires Q_T and M")
            if blk.Q_T.shape != (blk.rank, adapter.n_embd):
                raise ValueError(f"Site {blk.site}: Q_T shape {blk.Q_T.shape} != {(blk.rank, adapter.n_embd)}")
            if blk.M.shape != (blk.rank, blk.rank):
                raise ValueError(f"Site {blk.site}: M shape {blk.M.shape} != {(blk.rank, blk.rank)}")
            _assert_finite_array(f"site {blk.site} Q_T", blk.Q_T)
            _assert_finite_array(f"site {blk.site} M", blk.M)
            if check_orthogonality:
                qt = blk.Q_T.astype(np.float64)
                eye = np.eye(blk.rank, dtype=np.float64)
                q_err = float(np.linalg.norm(qt @ qt.T - eye, ord="fro"))
                r_mat = blk.M.astype(np.float64) + eye
                r_err = float(np.linalg.norm(r_mat.T @ r_mat - eye, ord="fro"))
                det_r = float(np.linalg.det(r_mat))
                if not np.isfinite(q_err) or q_err > ortho_tol:
                    raise ValueError(f"Site {blk.site}: Q_T not orthonormal (||Q^T Q - I||_F={q_err:.4g} > {ortho_tol})")
                if not (np.isfinite(r_err) and np.isfinite(det_r)) or r_err > 1e-2 or abs(det_r - 1.0) > 1e-2:
                    raise ValueError(f"Site {blk.site}: M+I not in SO(r) (err={r_err:.4g}, det={det_r:.4f})")
        else:
            raise ValueError(f"Unknown op_kind={blk.op_kind}")

    if adapter.route_probe is not None:
        rp = adapter.route_probe
        if not rp.sites:
            raise ValueError("AutoRoute probe must specify at least one route site")
        if rp.boundary_k != 1:
            raise ValueError(f"BRL1 v1 requires route_boundary_k == 1 when AutoRoute is present, got {rp.boundary_k}")
        if not np.isfinite(rp.thresh):
            raise ValueError(f"AutoRoute thresh must be finite, got {rp.thresh}")
        prev_r = -1
        for rs in rp.sites:
            if not (0 <= rs < max_site):
                raise ValueError(f"Route site {rs} out of range [0, {max_site})")
            if rs <= prev_r:
                raise ValueError("Route sites must be strictly ascending without duplicates")
            prev_r = rs
        first_write = adapter.blocks[0].site
        if rp.sites[-1] >= first_write:
            raise ValueError(
                f"Causality violation: max(route_sites)={rp.sites[-1]} must be strictly < min(write_sites)={first_write}"
            )
        m = len(rp.sites)
        if rp.vecs.shape != (m, adapter.n_embd):
            raise ValueError(f"route vecs shape {rp.vecs.shape} != {(m, adapter.n_embd)}")
        if rp.mus.shape != (m,) or rp.inv_sds.shape != (m,):
            raise ValueError("route mus/inv_sds shape mismatch")
        _assert_finite_array("route vecs", rp.vecs)
        _assert_finite_array("route mus", rp.mus)
        _assert_finite_array("route inv_sds", rp.inv_sds)
        if not np.all(rp.inv_sds > 0.0):
            raise ValueError("route inv_sds must be strictly positive (> 0)")
        norms = np.linalg.norm(rp.vecs.astype(np.float64), axis=-1)
        if not np.all(np.isfinite(norms)) or np.any(np.abs(norms - 1.0) > unit_tol):
            raise ValueError(f"route vecs must be unit-norm within {unit_tol}, got norms={norms.tolist()}")


def encode_lowrank_bytes(adapter: LowRankAdapter) -> bytes:
    """Serialize a validated `LowRankAdapter` into packed little-endian `BRL1` chunk bytes.

    Re-validates post-quantization payloads (rejecting FP16/BF16 overflow or loss of orthogonality)
    and signs the entire chunk (header + payload with CRC field zeroed) with IEEE CRC-32.
    """
    validate_lowrank_adapter(adapter)
    dt = adapter.dtype_code
    payload_parts: list[bytes] = []

    for blk in adapter.blocks:
        payload_parts.append(struct.pack(_BLOCK_FMT, blk.site, blk.rank, blk.op_kind, 0))
        if blk.op_kind == BRL_OP_LOWRANK_SILU:
            assert blk.B is not None and blk.b is not None and blk.U_T is not None
            payload_parts.append(_encode_matrix(blk.B, dt))
            payload_parts.append(np.ascontiguousarray(blk.b, dtype=_LE_F4).tobytes())
            payload_parts.append(_encode_matrix(blk.U_T, dt))
        elif blk.op_kind == BRL_OP_ORTHO_ROT:
            assert blk.Q_T is not None and blk.M is not None
            payload_parts.append(_encode_matrix(blk.Q_T, dt))
            payload_parts.append(np.ascontiguousarray(blk.M, dtype=_LE_F4).tobytes())

    n_route = 0
    bk = 0
    if adapter.route_probe is not None:
        rp = adapter.route_probe
        n_route = len(rp.sites)
        bk = rp.boundary_k
        payload_parts.append(struct.pack("<f", float(rp.thresh)))
        payload_parts.append(np.ascontiguousarray(rp.sites, dtype=_LE_U4).tobytes())
        payload_parts.append(_encode_matrix(rp.vecs, dt))
        payload_parts.append(np.ascontiguousarray(rp.mus, dtype=_LE_F4).tobytes())
        payload_parts.append(np.ascontiguousarray(rp.inv_sds, dtype=_LE_F4).tobytes())

    payload = b"".join(payload_parts)
    header_zero_crc = struct.pack(
        _HEADER_FMT,
        BRL_MAGIC,
        BRL_VERSION,
        dt,
        adapter.n_layers,
        adapter.n_embd,
        len(adapter.blocks),
        n_route,
        bk,
        0,  # flags
        adapter.required_caps(),
        0,  # chunk_crc32 placeholder
        0,  # reserved
        bytes(adapter.model_fingerprint),
    )
    raw = bytearray(header_zero_crc + payload)
    crc = _compute_chunk_crc32(raw)
    struct.pack_into("<I", raw, BRL_CRC_OFFSET, crc)
    result = bytes(raw)

    # Post-encoding round-trip verification catches FP16/BF16 drift breaking orthogonality/unit-norm.
    decode_lowrank_bytes(result, 0, check_orthogonality=True)
    return result


def decode_lowrank_bytes(
    raw: bytes | memoryview,
    offset: int = 0,
    *,
    expected_layers: int | None = None,
    expected_embd: int | None = None,
    check_orthogonality: bool = True,
    source_label: str = "",
) -> tuple[LowRankAdapter, int]:
    """Decode and fail-closed validate a `BRL1` chunk starting at `offset`, returning `(adapter, next_offset)`."""
    suffix = f" in {source_label}" if source_label else ""
    mv = memoryview(raw)
    if len(mv) - offset < BRL_HEADER_SIZE:
        raise ValueError(f"Truncated BRL1 header ({len(mv) - offset} < {BRL_HEADER_SIZE}){suffix}")
    (
        magic,
        ver,
        dtype_code,
        n_layers,
        n_embd,
        n_write,
        n_route,
        bk,
        flags,
        req_caps,
        crc_expected,
        reserved,
        fp,
    ) = struct.unpack_from(_HEADER_FMT, mv, offset)

    if magic != BRL_MAGIC:
        raise ValueError(f"Invalid BRL1 magic {hex(magic)}{suffix}")
    if ver != BRL_VERSION:
        raise ValueError(f"Unsupported BRL1 version {ver}{suffix}")
    if flags != 0 or reserved != 0:
        raise ValueError(f"Unsupported non-zero BRL1 flags/reserved: flags={hex(flags)} resv={reserved}{suffix}")
    if req_caps & ~BRL_SUPPORTED_CAPS:
        raise ValueError(f"Unsupported must-understand BRL1 capabilities: {hex(req_caps & ~BRL_SUPPORTED_CAPS)}{suffix}")
    if dtype_code not in (BRL_DTYPE_FP16, BRL_DTYPE_BF16, BRL_DTYPE_FP32):
        raise ValueError(f"Unsupported BRL1 dtype_code {dtype_code}{suffix}")
    if expected_layers is not None and n_layers != expected_layers:
        raise ValueError(f"BRL1 layer count mismatch: got {n_layers}, expected {expected_layers}{suffix}")
    if expected_embd is not None and n_embd != expected_embd:
        raise ValueError(f"BRL1 hidden dim mismatch: got {n_embd}, expected {expected_embd}{suffix}")

    off = offset + BRL_HEADER_SIZE
    blocks: list[LowRankWriteBlock] = []
    seen_caps = 0
    for _ in range(n_write):
        if off + BRL_BLOCK_HEADER_SIZE > len(mv):
            raise ValueError(f"Truncated BRL1 block header{suffix}")
        site, rank, op_kind, blk_resv = struct.unpack_from(_BLOCK_FMT, mv, off)
        off += BRL_BLOCK_HEADER_SIZE
        if blk_resv != 0:
            raise ValueError(f"Unsupported non-zero BRL1 block reserved byte {blk_resv}{suffix}")
        if op_kind == BRL_OP_LOWRANK_SILU:
            seen_caps |= BRL_CAP_LOWRANK_SILU
            b_mat, off = _decode_matrix(mv, off, (rank, n_embd), dtype_code)
            bias, off = _decode_matrix(mv, off, (rank,), BRL_DTYPE_FP32)
            u_t, off = _decode_matrix(mv, off, (rank, n_embd), dtype_code)
            blocks.append(LowRankWriteBlock(site=site, rank=rank, op_kind=op_kind, B=b_mat, b=bias, U_T=u_t))
        elif op_kind == BRL_OP_ORTHO_ROT:
            seen_caps |= BRL_CAP_ORTHO_ROT
            q_t, off = _decode_matrix(mv, off, (rank, n_embd), dtype_code)
            m_mat, off = _decode_matrix(mv, off, (rank, rank), BRL_DTYPE_FP32)
            blocks.append(LowRankWriteBlock(site=site, rank=rank, op_kind=op_kind, Q_T=q_t, M=m_mat))
        else:
            raise ValueError(f"Unsupported BRL1 op_kind={op_kind}{suffix}")

    route_probe: LowRankRouteProbe | None = None
    if n_route > 0:
        if bk != 1:
            raise ValueError(f"BRL1 v1 requires route_boundary_k == 1 when n_route_sites > 0, got {bk}{suffix}")
        seen_caps |= BRL_CAP_AUTO_ROUTE
        if off + 4 + n_route * 4 > len(mv):
            raise ValueError(f"Truncated BRL1 AutoRoute header{suffix}")
        (r_thresh,) = struct.unpack_from("<f", mv, off)
        off += 4
        r_sites = tuple(int(x) for x in np.frombuffer(mv, dtype=_LE_U4, count=n_route, offset=off).tolist())
        off += n_route * 4
        r_vecs, off = _decode_matrix(mv, off, (n_route, n_embd), dtype_code)
        r_mus, off = _decode_matrix(mv, off, (n_route,), BRL_DTYPE_FP32)
        r_inv_sds, off = _decode_matrix(mv, off, (n_route,), BRL_DTYPE_FP32)
        route_probe = LowRankRouteProbe(
            sites=r_sites,
            boundary_k=bk,
            thresh=float(r_thresh),
            vecs=r_vecs,
            mus=r_mus,
            inv_sds=r_inv_sds,
        )
    elif bk != 0:
        raise ValueError(f"route_boundary_k must be 0 when n_route_sites == 0, got {bk}{suffix}")

    crc_actual = _compute_chunk_crc32(mv[offset:off])
    if crc_actual != crc_expected:
        raise ValueError(f"BRL1 CRC32 mismatch: expected {hex(crc_expected)}, got {hex(crc_actual)}{suffix}")
    if (req_caps & seen_caps) != seen_caps:
        raise ValueError(f"BRL1 required_caps ({hex(req_caps)}) missing used feature bits ({hex(seen_caps)}){suffix}")

    adapter = LowRankAdapter(
        n_layers=n_layers,
        n_embd=n_embd,
        blocks=tuple(blocks),
        route_probe=route_probe,
        dtype_code=dtype_code,
        model_fingerprint=bytes(fp),
    )
    validate_lowrank_adapter(adapter, check_orthogonality=check_orthogonality)
    return adapter, off


def apply_lowrank_block(y: np.ndarray, blk: LowRankWriteBlock, *, req_enabled: bool = True) -> np.ndarray:
    """Reference NumPy evaluation of a single `BRL1` write block (strict 0-ULP when disabled)."""
    if not req_enabled or y.size == 0:
        return y
    yf = y.astype(np.float32, copy=False)
    if blk.op_kind == BRL_OP_LOWRANK_SILU:
        assert blk.B is not None and blk.b is not None and blk.U_T is not None
        z = yf @ blk.B.T + blk.b
        # Numerically stable exact SiLU matching PyTorch/Triton/CUDA/Metal (exact 0 for z < -88).
        z_pos = np.where(z >= 0.0, z, 0.0)
        z_neg = np.where((z < 0.0) & (z >= -88.0), z, 0.0)
        ez_neg = np.exp(z_neg)
        z = np.where(
            z >= 0.0,
            z / (1.0 + np.exp(-z_pos)),
            np.where(z < -88.0, 0.0, (z * ez_neg) / (1.0 + ez_neg)),
        ).astype(np.float32)
        delta = z @ blk.U_T
        return (yf + delta).astype(y.dtype)
    if blk.op_kind == BRL_OP_ORTHO_ROT:
        assert blk.Q_T is not None and blk.M is not None
        proj = yf @ blk.Q_T.T
        rot_delta = proj @ blk.M.T
        delta = rot_delta @ blk.Q_T
        return (yf + delta).astype(y.dtype)
    raise ValueError(f"Unknown op_kind={blk.op_kind}")


def compute_auroc_exact(pos_scores: np.ndarray, neg_scores: np.ndarray) -> float:
    """Exact Mann-Whitney AUROC with average-rank tie handling (identical scores -> 0.5)."""
    p = np.asarray(pos_scores, dtype=np.float64).ravel()
    n = np.asarray(neg_scores, dtype=np.float64).ravel()
    n_p, n_n = p.size, n.size
    if n_p == 0 or n_n == 0:
        raise ValueError("AUROC requires non-empty positive and negative arrays")
    all_s = np.concatenate([p, n])
    order = np.argsort(all_s, kind="mergesort")
    sorted_s = all_s[order]
    n_tot = sorted_s.size
    midranks = np.empty(n_tot, dtype=np.float64)
    i = 0
    while i < n_tot:
        j = i + 1
        while j < n_tot and sorted_s[j] == sorted_s[i]:
            j += 1
        avg_rank = 0.5 * ((i + 1) + j)
        midranks[order[i:j]] = avg_rank
        i = j
    pos_rank_sum = float(midranks[:n_p].sum())
    return float((pos_rank_sum - n_p * (n_p + 1) / 2.0) / (n_p * n_n))


def fit_autoroute_probe(
    sites: Sequence[int],
    pos_acts: dict[int, np.ndarray],
    neg_acts: dict[int, np.ndarray],
    *,
    shrinkage: float = 0.80,
    gap_fraction: float = 0.45,
    dtype_code: int = BRL_DTYPE_FP16,
) -> tuple[LowRankRouteProbe, dict[str, float]]:
    """Pure-NumPy Woodbury Fisher-LDA closed-form fitter for `BRL1` AutoRoute (`boundary_k = 1`).

    Quantizes direction vectors to `dtype_code` BEFORE computing `mus`, `inv_sds`, and `thresh`
    so wire FP16/BF16 round-trip cannot drift calibration statistics or flip boundary decisions.
    """
    site_list = tuple(sorted(int(s) for s in sites))
    m = len(site_list)
    if m == 0:
        raise ValueError("AutoRoute requires at least one site")
    d = int(next(iter(pos_acts.values())).shape[-1])

    vecs = np.zeros((m, d), dtype=np.float32)
    mus = np.zeros((m,), dtype=np.float32)
    inv_sds = np.zeros((m,), dtype=np.float32)
    pos_sum: np.ndarray | None = None
    neg_sum: np.ndarray | None = None

    for idx, s in enumerate(site_list):
        xp = np.asarray(pos_acts[s], dtype=np.float64)
        xn = np.asarray(neg_acts[s], dtype=np.float64)
        mu_p = xp.mean(axis=0)
        mu_n = xn.mean(axis=0)
        diff = mu_p - mu_n

        xc = np.concatenate([xp - mu_p, xn - mu_n], axis=0)
        n_tot = max(1, xc.shape[0] - 2)
        diag_var = np.mean(xc * xc, axis=0) * (xc.shape[0] / float(n_tot))
        lam = float(np.clip(shrinkage, 0.05, 1.0))
        d_inv = 1.0 / np.maximum(lam * diag_var, 1e-6)

        if lam >= 1.0 - 1e-9:
            w = d_inv * diff
        else:
            scale = np.sqrt((1.0 - lam) / float(n_tot))
            u_t = xc * scale
            u_dinv = u_t * d_inv[None, :]
            cap = np.eye(u_t.shape[0], dtype=np.float64) + u_dinv @ u_t.T
            dinv_diff = d_inv * diff
            rhs = u_t @ dinv_diff
            w = dinv_diff - u_dinv.T @ np.linalg.solve(cap, rhs)

        norm = float(np.linalg.norm(w))
        if norm > 1e-12:
            v = w / norm
        else:
            d_norm = float(np.linalg.norm(diff))
            if d_norm <= 1e-12:
                raise ValueError(f"Degenerate zero class separation at route site {s}")
            v = diff / d_norm
        if float(np.dot(v, diff)) < 0.0:
            v = -v

        v_wire = _quantize_roundtrip_matrix(v.astype(np.float32), dtype_code).astype(np.float64)
        p_sc = xp @ v_wire
        n_sc = xn @ v_wire
        mu = float(np.mean(n_sc))
        sd = max(float(np.std(n_sc)), 1e-4)
        inv_sd = 1.0 / (sd * float(m))

        vecs[idx] = v_wire.astype(np.float32)
        mus[idx] = np.float32(mu)
        inv_sds[idx] = np.float32(inv_sd)

        pz = (p_sc - float(mus[idx])) * float(inv_sds[idx])
        nz = (n_sc - float(mus[idx])) * float(inv_sds[idx])
        pos_sum = pz if pos_sum is None else (pos_sum + pz)
        neg_sum = nz if neg_sum is None else (neg_sum + nz)

    assert pos_sum is not None and neg_sum is not None
    neg_max = float(np.max(neg_sum))
    pos_min = float(np.min(pos_sum))
    neg_sd = max(float(np.std(neg_sum)), 1e-4)
    if pos_min > neg_max:
        tau = neg_max + float(gap_fraction) * (pos_min - neg_max)
    else:
        tau = neg_max + 0.35 * neg_sd
    tau_f32 = float(np.float32(tau))

    auroc = compute_auroc_exact(pos_sum, neg_sum)
    probe = LowRankRouteProbe(
        sites=site_list,
        boundary_k=1,
        thresh=tau_f32,
        vecs=vecs,
        mus=mus,
        inv_sds=inv_sds,
    )
    return probe, {
        "train_auroc": round(auroc, 6),
        "train_neg_max": round(neg_max, 4),
        "train_pos_min": round(pos_min, 4),
        "thresh": round(tau_f32, 4),
    }
