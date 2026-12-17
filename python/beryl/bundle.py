"""Single-artifact `.bga` container codec and loader.

Beryl exposes exactly one file format — `.bga` — carrying any non-empty combination of:
1. Core directional steering axes (`BGA` v1–v3 + optional `BGX3` stage masks & consensus gates).
2. Optional embedded `BOP1` read-only overthinking probe chunk (`BGA_FLAG_HAS_BOP`).
3. Optional embedded `BRL1` low-rank residual subspace chunk (`BGA_FLAG_HAS_BRL`).

Compact probe-only (`~50 KB`) and low-rank-only (`~100–660 KB`) `.bga` files use
`version = 3, n_axes = 0` with zero core tensor payload. Standalone `.bop` files,
companion `<bga>.bop` overlays, bundle directory scans, and legacy probe env vars
are intentionally not supported so every engine resolves a single `.bga` file.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
from pathlib import Path
import struct

from beryl.format import (
    BGA_CONTAINER_TAIL_FLAGS,
    BGA_FLAG_HAS_BOP,
    BGA_FLAG_HAS_BRL,
    BGA_MAGIC_V3,
    BGA_VALID_MAGICS,
    BGASidecar,
    decode_bga_bytes,
    encode_bga_bytes,
    validate_stateless_agg_gates,
)
from beryl.lowrank import (
    BRL_MAGIC,
    LowRankAdapter,
    decode_lowrank_bytes,
    encode_lowrank_bytes,
)
from beryl.probes import (
    BOP_MAGIC,
    OverthinkProbe,
    decode_bop_bytes,
    encode_bop_bytes,
)


def inspect_artifact_magic(path: str | Path) -> int | None:
    """Read the 4-byte little-endian magic header of a file, or None if unreadable/short."""
    p = Path(path)
    if not p.is_file():
        return None
    try:
        with p.open("rb") as fh:
            head = fh.read(4)
    except OSError:
        return None
    if len(head) < 4:
        return None
    return int(struct.unpack("<I", head)[0])


def probe_artifact_geometry(path: str | Path) -> tuple[int, int] | None:
    """Cheaply read `(n_layers, n_embd)` from a `.bga` file header."""
    p = Path(path).expanduser()
    if not p.is_file():
        return None
    try:
        with p.open("rb") as fh:
            hdr = fh.read(32)
    except OSError:
        return None
    if len(hdr) < 32:
        return None
    magic, _ver, n_layers, n_embd, *_ = struct.unpack("<8I", hdr)
    if magic in BGA_VALID_MAGICS and n_layers > 0 and n_embd > 0:
        return int(n_layers), int(n_embd)
    return None


@dataclass
class BerylBundle:
    """Decoded `.bga` container holding directional axes, read-only probe, and/or low-rank adapter."""

    n_layers: int
    n_embd: int
    primary_path: Path
    sidecar: BGASidecar | None = None
    bop: OverthinkProbe | None = None
    lowrank: LowRankAdapter | None = None
    bga_source: str | None = None
    bop_source: str | None = None
    lowrank_source: str | None = None
    watched_paths: tuple[Path, ...] = field(default_factory=tuple)

    @property
    def has_residual(self) -> bool:
        """Return True iff directional BGA axes are present."""
        return self.sidecar is not None

    @property
    def has_bop(self) -> bool:
        """Return True iff an embedded `BOP1` read-only probe chunk is present."""
        return self.bop is not None

    @property
    def has_lowrank(self) -> bool:
        """Return True iff an embedded `BRL1` low-rank residual chunk is present."""
        return self.lowrank is not None

    @property
    def mutates_residual(self) -> bool:
        """Return True iff any residual-mutating component (axes or low-rank) is present."""
        return self.sidecar is not None or self.lowrank is not None

    @property
    def is_stage_sensitive(self) -> bool:
        """Return True iff residual mutations depend on prompt-boundary or generation stage."""
        if self.lowrank is not None:
            return True
        return self.sidecar is not None and self.sidecar.is_stage_sensitive

    @property
    def residual_digest(self) -> str | None:
        """Content hash over residual-mutating components only (`None` for probe-only `.bga`).

        Excludes read-only `BOP1` parameters so tuning overthinking probes never invalidates
        Prefix / Radix KV caches.
        """
        if self.sidecar is not None and self.lowrank is None:
            return self.sidecar.residual_digest()
        if self.sidecar is None and self.lowrank is not None:
            return self.lowrank.residual_digest()
        if self.sidecar is not None and self.lowrank is not None:
            combined = f"{self.sidecar.residual_digest()}:{self.lowrank.residual_digest()}"
            return hashlib.sha256(combined.encode("ascii")).hexdigest()[:12]
        return None

    def summary(self) -> dict[str, object]:
        out: dict[str, object] = {
            "primary_path": str(self.primary_path),
            "n_layers": self.n_layers,
            "n_embd": self.n_embd,
            "has_residual": self.has_residual,
            "has_bop": self.has_bop,
            "has_lowrank": self.has_lowrank,
            "residual_digest": self.residual_digest,
            "bga_source": self.bga_source,
            "bop_source": self.bop_source,
            "lowrank_source": self.lowrank_source,
        }
        if self.sidecar is not None:
            out["bga"] = self.sidecar.summary()
        if self.bop is not None:
            out["bop"] = self.bop.summary()
        if self.lowrank is not None:
            out["lowrank"] = self.lowrank.summary()
        return out


def _decode_bga_container_file(
    path: Path,
    *,
    expected_layers: int | None = None,
    expected_embd: int | None = None,
) -> tuple[BGASidecar | None, OverthinkProbe | None, LowRankAdapter | None, int, int]:
    raw = path.read_bytes()
    sidecar, off, n_layers, n_embd, flags = decode_bga_bytes(
        raw,
        expected_layers=expected_layers,
        expected_embd=expected_embd,
        allow_tail_only=True,
        source_label=str(path),
    )

    bop: OverthinkProbe | None = None
    lowrank: LowRankAdapter | None = None
    total_len = len(raw)

    while off < total_len:
        if total_len - off < 32:
            raise ValueError(f"Truncated trailing chunk ({total_len - off} bytes) in {path}")
        (chunk_magic,) = struct.unpack_from("<I", raw, off)
        if chunk_magic == BOP_MAGIC:
            if bop is not None:
                raise ValueError(f"Duplicate embedded BOP1 chunk in {path}")
            bop, off = decode_bop_bytes(
                raw,
                off,
                expected_layers=n_layers,
                expected_embd=n_embd,
                source_label=f"{path}[BOP1]",
            )
        elif chunk_magic == BRL_MAGIC:
            if lowrank is not None:
                raise ValueError(f"Duplicate embedded BRL1 chunk in {path}")
            lowrank, off = decode_lowrank_bytes(
                raw,
                off,
                expected_layers=n_layers,
                expected_embd=n_embd,
                source_label=f"{path}[BRL1]",
            )
        else:
            raise ValueError(f"Unknown trailing chunk magic {hex(chunk_magic)} at offset {off} in {path}")

    if (flags & BGA_FLAG_HAS_BOP) and bop is None:
        raise ValueError(f"BGA header sets BGA_FLAG_HAS_BOP but no BOP1 chunk was found in {path}")
    if bop is not None and not (flags & BGA_FLAG_HAS_BOP):
        raise ValueError(f"Embedded BOP1 chunk present without BGA_FLAG_HAS_BOP header flag in {path}")
    if (flags & BGA_FLAG_HAS_BRL) and lowrank is None:
        raise ValueError(f"BGA header sets BGA_FLAG_HAS_BRL but no BRL1 chunk was found in {path}")
    if lowrank is not None and not (flags & BGA_FLAG_HAS_BRL):
        raise ValueError(f"Embedded BRL1 chunk present without BGA_FLAG_HAS_BRL header flag in {path}")

    return sidecar, bop, lowrank, n_layers, n_embd


def _check_geometry_match(
    n_layers: int,
    n_embd: int,
    other_layers: int,
    other_embd: int,
    label: str,
) -> None:
    if other_layers != n_layers or other_embd != n_embd:
        raise ValueError(
            f"Geometry mismatch for {label}: got ({other_layers}L x {other_embd}D), "
            f"expected ({n_layers}L x {n_embd}D)"
        )


def load_bundle(
    path: str | Path,
    *,
    expected_layers: int | None = None,
    expected_embd: int | None = None,
    require_stateless: bool = False,
) -> BerylBundle:
    """Load and validate a single `.bga` container file (fail-closed on non-`.bga` inputs)."""
    p = Path(path).expanduser()
    if not p.exists():
        raise FileNotFoundError(f"Beryl .bga file not found: {p}")
    if not p.is_file():
        raise ValueError(f"Beryl expects a single .bga file path, got non-file: {p}")

    magic = inspect_artifact_magic(p)
    if magic not in BGA_VALID_MAGICS:
        raise ValueError(
            f"Expected a .bga file (magic BGA1/BGA2/BGA3), got "
            f"{hex(magic) if magic is not None else 'EOF'} in {p}"
        )

    sidecar, bop, lowrank, n_layers, n_embd = _decode_bga_container_file(
        p, expected_layers=expected_layers, expected_embd=expected_embd
    )

    if require_stateless and sidecar is not None and sidecar.agg_gates:
        validate_stateless_agg_gates(sidecar.agg_gates)

    return BerylBundle(
        n_layers=n_layers,
        n_embd=n_embd,
        primary_path=p,
        sidecar=sidecar,
        bop=bop,
        lowrank=lowrank,
        bga_source=str(p) if sidecar is not None else None,
        bop_source=f"{p}#BOP1" if bop is not None else None,
        lowrank_source=f"{p}#BRL1" if lowrank is not None else None,
        watched_paths=(p,),
    )


def save_bundle(
    path: str | Path,
    *,
    sidecar: BGASidecar | None = None,
    bop: OverthinkProbe | None = None,
    lowrank: LowRankAdapter | None = None,
    gen: int = 1,
) -> Path:
    """Pack any non-empty combination of directional axes, read-only probe, and low-rank adapter into one `.bga` file."""
    if sidecar is None and bop is None and lowrank is None:
        raise ValueError("save_bundle requires at least one of sidecar, bop, or lowrank")

    if sidecar is not None:
        n_layers, n_embd = sidecar.n_layers, sidecar.n_embd
    elif bop is not None:
        n_layers, n_embd = bop.n_layers, bop.n_embd
    else:
        assert lowrank is not None
        n_layers, n_embd = lowrank.n_layers, lowrank.n_embd

    if bop is not None:
        _check_geometry_match(n_layers, n_embd, bop.n_layers, bop.n_embd, "bop")
    if lowrank is not None:
        _check_geometry_match(n_layers, n_embd, lowrank.n_layers, lowrank.n_embd, "lowrank")

    tail_flags = 0
    tail_chunks: list[bytes] = []
    if bop is not None:
        tail_flags |= BGA_FLAG_HAS_BOP
        tail_chunks.append(encode_bop_bytes(bop))
    if lowrank is not None:
        tail_flags |= BGA_FLAG_HAS_BRL
        tail_chunks.append(encode_lowrank_bytes(lowrank))

    if sidecar is not None:
        core_bytes = encode_bga_bytes(sidecar, extra_flags=tail_flags)
    else:
        # Tail-only BGA3 container: n_axes = 0, zero core tensor payload.
        core_bytes = struct.pack(
            "<8I",
            BGA_MAGIC_V3,
            3,
            n_layers,
            n_embd,
            tail_flags & BGA_CONTAINER_TAIL_FLAGS,
            int(gen),
            0,
            0,
        )

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(b"".join([core_bytes, *tail_chunks]))
    return out_path
