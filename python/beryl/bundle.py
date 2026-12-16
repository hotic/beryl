"""Unified single-entry `.bga` super-container codec and auto-discovery loader.

A single `BERYL_BGA_PATH` resolves all four deployment forms automatically by file magic:
1. **Super `.bga` file**: core BGA v1-v3 (+ optional `BGX3`) plus optional tail-appended
   `BOP1` (overthink) read-only probe chunk, including `n_axes == 0`
   probe-only mini-`.bga` containers (~50 KB).
2. **Version-bound companion overlay**: placing `<bga_path>.bop` next
   to `<bga_path>` automatically overrides an embedded probe without touching the main `.bga`
   or busting Prefix-Cache salts, and detaches automatically when `<bga_path>` upgrades.
3. **Standalone `.bop` file**: passing a `.bop` directly to
   `BERYL_BGA_PATH` runs in pure read-only probe mode (`0-ULP` hidden states).
4. **Bundle directory**: scans immediate files by magic (`BGA1/2/3`, `BOP1`) and
   fails closed if more than one artifact of the same family is present.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import logging
import os
from pathlib import Path
import struct

from beryl.format import (
    BGA_FLAG_HAS_BOP,
    BGA_MAGIC_V3,
    BGA_PROBE_TAIL_FLAGS,
    BGA_VALID_MAGICS,
    BGASidecar,
    decode_bga_bytes,
    encode_bga_bytes,
    validate_stateless_agg_gates,
)
from beryl.probes import (
    BOP_MAGIC,
    OverthinkProbe,
    decode_bop_bytes,
    encode_bop_bytes,
    load_bop,
)

logger = logging.getLogger("beryl.bundle")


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
    """Cheaply read `(n_layers, n_embd)` from a BGA/BOP file or bundle directory."""
    p = Path(path).expanduser()
    if p.is_file():
        try:
            with p.open("rb") as fh:
                hdr = fh.read(32)
        except OSError:
            return None
        if len(hdr) < 32:
            return None
        magic, _ver, n_layers, n_embd, *_ = struct.unpack("<8I", hdr)
        if magic in (*BGA_VALID_MAGICS, BOP_MAGIC) and n_layers > 0 and n_embd > 0:
            return int(n_layers), int(n_embd)
        return None
    if p.is_dir():
        for child in sorted(p.iterdir()):
            if child.name.startswith(".") or not child.is_file():
                continue
            dims = probe_artifact_geometry(child)
            if dims is not None:
                return dims
    return None


@dataclass
class BerylBundle:
    """Resolved runtime bundle combining optional residual `.bga` and read-only `.bop` probe."""

    n_layers: int
    n_embd: int
    primary_path: Path
    sidecar: BGASidecar | None = None
    bop: OverthinkProbe | None = None
    bga_source: str | None = None
    bop_source: str | None = None
    watched_paths: tuple[Path, ...] = field(default_factory=tuple)

    @property
    def has_residual(self) -> bool:
        return self.sidecar is not None

    @property
    def has_bop(self) -> bool:
        return self.bop is not None

    @property
    def residual_digest(self) -> str | None:
        """Content hash over residual-mutating parameters only (None for probe-only bundles)."""
        return self.sidecar.residual_digest() if self.sidecar is not None else None

    def summary(self) -> dict[str, object]:
        out: dict[str, object] = {
            "primary_path": str(self.primary_path),
            "n_layers": self.n_layers,
            "n_embd": self.n_embd,
            "has_residual": self.has_residual,
            "has_bop": self.has_bop,
            "residual_digest": self.residual_digest,
            "bga_source": self.bga_source,
            "bop_source": self.bop_source,
        }
        if self.sidecar is not None:
            out["bga"] = self.sidecar.summary()
        if self.bop is not None:
            out["bop"] = self.bop.summary()
        return out


def _decode_bga_container_file(
    path: Path,
    *,
    expected_layers: int | None = None,
    expected_embd: int | None = None,
) -> tuple[BGASidecar | None, OverthinkProbe | None, int, int]:
    raw = path.read_bytes()
    sidecar, off, n_layers, n_embd, flags = decode_bga_bytes(
        raw,
        expected_layers=expected_layers,
        expected_embd=expected_embd,
        allow_probe_only=True,
        source_label=str(path),
    )

    bop: OverthinkProbe | None = None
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
        else:
            raise ValueError(f"Unknown trailing chunk magic {hex(chunk_magic)} at offset {off} in {path}")

    if (flags & BGA_FLAG_HAS_BOP) and bop is None:
        raise ValueError(f"BGA header sets BGA_FLAG_HAS_BOP but no BOP1 chunk was found in {path}")

    return sidecar, bop, n_layers, n_embd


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
    allow_env_override: bool = True,
    require_stateless: bool = False,
) -> BerylBundle:
    """Resolve and load a unified Beryl bundle from a file or directory by magic bytes."""
    p = Path(path).expanduser()
    if not p.exists():
        raise FileNotFoundError(f"Beryl artifact path not found: {p}")

    sidecar: BGASidecar | None = None
    bop: OverthinkProbe | None = None
    bga_source: str | None = None
    bop_source: str | None = None
    watched: list[Path] = []
    n_layers: int | None = expected_layers
    n_embd: int | None = expected_embd

    if p.is_file():
        magic = inspect_artifact_magic(p)
        if magic in BGA_VALID_MAGICS:
            sidecar, bop, nl, ne = _decode_bga_container_file(
                p, expected_layers=expected_layers, expected_embd=expected_embd
            )
            n_layers, n_embd = nl, ne
            watched.append(p)
            if sidecar is not None:
                bga_source = str(p)
            if bop is not None:
                bop_source = f"{p}#BOP1"

            # Version-bound companion overlay: `<bga_path>.bop`.
            # Automatically overrides an embedded probe and detaches when `<bga_path>` upgrades.
            comp_bop = Path(f"{p}.bop")
            if comp_bop.is_file():
                bop = load_bop(comp_bop, expected_layers=n_layers, expected_embd=n_embd)
                bop_source = str(comp_bop)
                watched.append(comp_bop)

        elif magic == BOP_MAGIC:
            bop = load_bop(p, expected_layers=expected_layers, expected_embd=expected_embd)
            n_layers, n_embd = bop.n_layers, bop.n_embd
            bop_source = str(p)
            watched.append(p)
        else:
            raise ValueError(
                f"Unrecognized Beryl artifact magic {hex(magic) if magic is not None else 'EOF'} in {p}"
            )

    elif p.is_dir():
        bga_files: list[Path] = []
        bop_files: list[Path] = []
        for child in sorted(p.iterdir()):
            if child.name.startswith(".") or not child.is_file():
                continue
            m = inspect_artifact_magic(child)
            if m in BGA_VALID_MAGICS:
                bga_files.append(child)
            elif m == BOP_MAGIC:
                bop_files.append(child)

        if len(bga_files) > 1:
            raise ValueError(f"Ambiguous Beryl bundle directory {p}: found {len(bga_files)} BGA files")
        if len(bop_files) > 1:
            raise ValueError(f"Ambiguous Beryl bundle directory {p}: found {len(bop_files)} BOP files")
        if not (bga_files or bop_files):
            raise ValueError(f"No Beryl artifacts (.bga/.bop) found in directory {p}")

        if bga_files:
            bf = bga_files[0]
            sidecar, bop, nl, ne = _decode_bga_container_file(
                bf, expected_layers=n_layers, expected_embd=n_embd
            )
            n_layers, n_embd = nl, ne
            watched.append(bf)
            if sidecar is not None:
                bga_source = str(bf)
            if bop is not None:
                bop_source = f"{bf}#BOP1"

        if bop_files:
            pf = bop_files[0]
            bop = load_bop(pf, expected_layers=n_layers, expected_embd=n_embd)
            if n_layers is None:
                n_layers, n_embd = bop.n_layers, bop.n_embd
            else:
                assert n_embd is not None
                _check_geometry_match(n_layers, n_embd, bop.n_layers, bop.n_embd, str(pf))
            bop_source = str(pf)
            watched.append(pf)
    else:
        raise ValueError(f"Unsupported Beryl artifact path type: {p}")

    assert n_layers is not None and n_embd is not None

    # Optional legacy env override (with loud warning so stale overrides never hide silently).
    if allow_env_override:
        bop_env_key = next(
            (k for k in ("BERYL_BOP_PATH", "BERYL_OVERTHINK_PROBE") if os.environ.get(k, "").strip()),
            None,
        )
        if bop_env_key is not None:
            env_bop_path = Path(os.environ[bop_env_key].strip()).expanduser()
            prev_src = bop_source
            bop = load_bop(env_bop_path, expected_layers=n_layers, expected_embd=n_embd)
            bop_source = f"env:{bop_env_key}={env_bop_path}"
            watched.append(env_bop_path)
            if prev_src:
                logger.warning(
                    "Legacy %s=%s overriding bundle BOP probe (%s); prefer companion %s.bop or embedded BOP1.",
                    bop_env_key,
                    env_bop_path,
                    prev_src,
                    p,
                )

    if require_stateless and sidecar is not None and sidecar.agg_gates:
        validate_stateless_agg_gates(sidecar.agg_gates)

    return BerylBundle(
        n_layers=n_layers,
        n_embd=n_embd,
        primary_path=p,
        sidecar=sidecar,
        bop=bop,
        bga_source=bga_source,
        bop_source=bop_source,
        watched_paths=tuple(dict.fromkeys(watched)),
    )


def save_bundle(
    path: str | Path,
    *,
    sidecar: BGASidecar | None = None,
    bop: OverthinkProbe | None = None,
    gen: int = 1,
) -> Path:
    """Pack a `.bga` sidecar and/or `.bop` read-only probe into one single `.bga` container.

    Supports both full containers (residual `.bga` + tail-appended `BOP1`) and compact
    probe-only `.bga` containers (`n_axes = 0`, ~50 KB).
    """
    if sidecar is None and bop is None:
        raise ValueError("save_bundle requires at least one of sidecar or bop")

    if sidecar is not None:
        n_layers, n_embd = sidecar.n_layers, sidecar.n_embd
    else:
        assert bop is not None
        n_layers, n_embd = bop.n_layers, bop.n_embd

    if bop is not None:
        _check_geometry_match(n_layers, n_embd, bop.n_layers, bop.n_embd, "bop")

    tail_flags = 0
    tail_chunks: list[bytes] = []
    if bop is not None:
        tail_flags |= BGA_FLAG_HAS_BOP
        tail_chunks.append(encode_bop_bytes(bop))

    if sidecar is not None:
        if tail_flags and sidecar.version < 3:
            # Tail chunks preserve exact core tensor offsets on v1/v2/v3; keep sidecar version intact.
            pass
        core_bytes = encode_bga_bytes(sidecar, extra_flags=tail_flags)
    else:
        # Probe-only BGA3 container: n_axes = 0, zero core tensor payload, ~50 KB total.
        core_bytes = struct.pack(
            "<8I",
            BGA_MAGIC_V3,
            3,
            n_layers,
            n_embd,
            tail_flags & BGA_PROBE_TAIL_FLAGS,
            int(gen),
            0,
            0,
        )

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(b"".join([core_bytes, *tail_chunks]))
    return out_path
