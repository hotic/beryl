"""MLX runtime sidecar state for Beryl BGA v1-v3 (BGX3) and BOP1 probes."""

from __future__ import annotations

from contextvars import ContextVar
import os
from pathlib import Path
from typing import Any, Callable, Optional

import mlx.core as mx
import numpy as np

from beryl.bundle import BerylBundle, load_bundle
from beryl.format import (
    BGA_FLAG_HAS_DET,
    BGASidecar,
    TokenGate,
    compile_agg_cfg,
    pack_axis_modes,
    pack_stage_masks,
)
from beryl.http_gate import (
    CACHE_SALT_GATE0,
    PROVENANCE_UNKNOWN,
    compute_prompt_identity_hash,
    make_cache_salt,
    parse_prefill_tail_spec,
    resolve_prefill_tail_tokens,
)
from beryl.probes import OverthinkProbe

from .bop_sidecar import MLXOverthinkSidecar, resolve_mlx_think_token_ids
from .kernel import apply_site

# Per-request gate override (None = use sidecar default; 0 = 0-ULP bypass; 1 = enable).
_REQUEST_GATE: ContextVar[Optional[int]] = ContextVar("beryl_mlx_request_gate", default=None)
# Optional per-batch-row gate list for continuous batching (length B, entries 0 or 1).
_BATCH_ROW_GATES: ContextVar[Optional[tuple[int, ...]]] = ContextVar("beryl_mlx_batch_row_gates", default=None)
# Optional per-request stage override (e.g. IN_THINK when streaming inside <think>).
_REQUEST_IN_THINK: ContextVar[bool] = ContextVar("beryl_mlx_request_in_think", default=False)
# Optional per-batch-row <think> flags for continuous batching (length B, entries bool).
_BATCH_ROW_IN_THINK: ContextVar[Optional[tuple[bool, ...]]] = ContextVar(
    "beryl_mlx_batch_row_in_think", default=None
)
# Optional caller-frozen prefill tail window K (only valid on unchunked full-prompt prefill).
_REQUEST_PREFILL_TAIL_K: ContextVar[Optional[int]] = ContextVar("beryl_mlx_prefill_tail_k", default=None)
# Optional per-forward dynamic context resolver used by multi-phase schedulers (e.g. oMLX step()).
ForwardContextTuple = tuple[
    Optional[int],
    Optional[tuple[int, ...]],
    bool,
    Optional[tuple[bool, ...]],
]
_FORWARD_CONTEXT_RESOLVER: ContextVar[Optional[Callable[[Any], Optional[ForwardContextTuple]]]] = (
    ContextVar("beryl_mlx_forward_context_resolver", default=None)
)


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


def set_batch_row_in_think(flags: Optional[tuple[bool, ...]]):
    """Set per-batch-row `<think>` flags for continuous batching (length B)."""
    norm = None if flags is None else tuple(bool(v) for v in flags)
    return _BATCH_ROW_IN_THINK.set(norm)


def reset_batch_row_in_think(token) -> None:
    _BATCH_ROW_IN_THINK.reset(token)


def get_batch_row_in_think() -> Optional[tuple[bool, ...]]:
    return _BATCH_ROW_IN_THINK.get()


def set_forward_context_resolver(
    resolver: Optional[Callable[[Any], Optional[ForwardContextTuple]]]
):
    return _FORWARD_CONTEXT_RESOLVER.set(resolver)


def reset_forward_context_resolver(token) -> None:
    _FORWARD_CONTEXT_RESOLVER.reset(token)


def get_forward_context_resolver() -> Optional[Callable[[Any], Optional[ForwardContextTuple]]]:
    return _FORWARD_CONTEXT_RESOLVER.get()


def set_request_prefill_tail_tokens(tail_k: Optional[int]):
    """Explicitly set frozen prefill tail window `K` for an unchunked full-prompt MLX forward."""
    val = None if tail_k is None else max(0, int(tail_k))
    return _REQUEST_PREFILL_TAIL_K.set(val)


def reset_request_prefill_tail_tokens(token) -> None:
    _REQUEST_PREFILL_TAIL_K.reset(token)


def build_agg_cfg_array(sidecar: BGASidecar) -> tuple[np.ndarray, bool]:
    """Compile stateless BGX3 AggGateSpec list into dense [n_sites, n_axes, 4] float32 table."""
    return compile_agg_cfg(sidecar, require_stateless=True)


def _snapshot_mtimes(paths: tuple[Path, ...]) -> dict[Path, float]:
    out: dict[Path, float] = {}
    for p in paths:
        if p.exists():
            try:
                out[p] = p.stat().st_mtime
            except OSError:
                pass
    return out


class MLXBgaSidecar:
    """In-memory MLX sidecar holding GPU-resident BGA v1-v3 (BGX3) and/or BOP1 probe tables."""

    def __init__(
        self,
        sidecar: Optional[BGASidecar],
        *,
        bop: Optional[OverthinkProbe] = None,
        path: Optional[str | Path] = None,
        watched_paths: tuple[Path, ...] = (),
        default_enabled: bool = True,
        per_request: bool = False,
        force_pure: bool = False,
    ) -> None:
        if sidecar is None and bop is None:
            raise ValueError("MLXBgaSidecar requires at least a BGASidecar or OverthinkProbe")
        self.path = Path(path) if path is not None else None
        self.default_enabled = bool(default_enabled)
        self.per_request = bool(per_request)
        self.force_pure = bool(force_pure)
        self._watched_paths: tuple[Path, ...] = watched_paths or ((self.path,) if self.path is not None else ())
        self._mtimes: dict[Path, float] = _snapshot_mtimes(self._watched_paths)
        self._agg_state: Optional[mx.array] = None
        self._agg_rows: int = 0
        self._digest: Optional[str] = None
        self._tokenizer: Any = None
        self._think_ids: tuple[Optional[int], Optional[int]] = (None, None)
        self.bop: Optional[MLXOverthinkSidecar] = None
        self._load_components(sidecar, bop)

    @classmethod
    def from_file(
        cls,
        path: str | Path,
        *,
        default_enabled: bool = True,
        per_request: bool = False,
        force_pure: bool = False,
    ) -> "MLXBgaSidecar":
        """Load a single `.bga` file (directional axes and/or embedded read-only probe)."""
        p = Path(path)
        bundle: BerylBundle = load_bundle(p, require_stateless=True)
        if bundle.has_lowrank:
            raise NotImplementedError(
                "beryl-mlx does not yet execute embedded BRL1 low-rank chunks; "
                "use beryl-triton or the NumPy reference operator."
            )
        return cls(
            bundle.sidecar,
            bop=bundle.bop,
            path=p,
            watched_paths=bundle.watched_paths,
            default_enabled=default_enabled,
            per_request=per_request,
            force_pure=force_pure,
        )

    def _load_components(self, sidecar: Optional[BGASidecar], bop: Optional[OverthinkProbe]) -> None:
        self.sidecar = sidecar
        self.bop = MLXOverthinkSidecar(bop) if bop is not None else None

        if sidecar is not None:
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
            agg_cfg_np, use_agg = compile_agg_cfg(sidecar, require_stateless=True)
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
            res_active = [
                bool(
                    np.any(sidecar.params4[s, :, 0] != 0.0)
                    or (use_agg and np.any((agg_cfg_np[s, :, 0].astype(np.int32) & 1) != 0))
                )
                for s in range(self.n_sites)
            ]
            # Residual-only digest: tuning embedded/companion `.bop` preserves Prefix KV Cache!
            self._digest = sidecar.residual_digest()
        else:
            assert bop is not None
            self.version = 3
            self.n_layers = bop.n_layers
            self.n_embd = bop.n_embd
            self.n_axes = 0
            self.n_sites = 2 * bop.n_layers
            self.flags = 0
            self.axis_modes = 0
            self.stage_masks = 0x77777777
            self.use_agg = False
            res_active = [False] * self.n_sites
            self._digest = None

        self._residual_active_sites = tuple(res_active)
        self.active_sites = tuple(
            bool(res_active[s] or (self.bop is not None and self.bop.site_active(s)))
            for s in range(self.n_sites)
        )
        self._agg_state = None
        self._agg_rows = 0

    @property
    def has_residual(self) -> bool:
        return self.sidecar is not None

    @property
    def has_bop(self) -> bool:
        return self.bop is not None

    @property
    def is_stage_sensitive(self) -> bool:
        return bool((self.sidecar is not None and self.sidecar.is_stage_sensitive) or self.bop is not None)

    @property
    def digest(self) -> str:
        return self._digest or ""

    def maybe_reload(self) -> bool:
        """Hot-reload the backing `.bga` file if its mtime changed."""
        if self.path is None or not self.path.exists():
            return False
        cur_mtimes = _snapshot_mtimes(self._watched_paths)
        if cur_mtimes == self._mtimes:
            return False
        bundle = load_bundle(self.path, require_stateless=True)
        if bundle.has_lowrank:
            raise NotImplementedError(
                "beryl-mlx does not yet execute embedded BRL1 low-rank chunks; "
                "use beryl-triton or the NumPy reference operator."
            )
        if bundle.n_layers != self.n_layers or bundle.n_embd != self.n_embd:
            raise ValueError(
                f"Hot-reload shape mismatch: expected ({self.n_layers}, {self.n_embd}), "
                f"got ({bundle.n_layers}, {bundle.n_embd})"
            )
        self._load_components(bundle.sidecar, bundle.bop)
        self._watched_paths = bundle.watched_paths
        self._mtimes = _snapshot_mtimes(self._watched_paths)
        return True

    def effective_gate(self) -> int:
        if self.per_request:
            req = _REQUEST_GATE.get()
            if req is not None:
                return 1 if req else 0
        return 1 if self.default_enabled else 0

    def set_tokenizer(self, tokenizer: Any) -> None:
        """Bind an optional tokenizer for `cache_salt` and `<think>` / `</think>` token resolution."""
        self._tokenizer = tokenizer
        self._think_ids = resolve_mlx_think_token_ids(tokenizer)

    @property
    def think_token_ids(self) -> tuple[Optional[int], Optional[int]]:
        if self._think_ids[1] is not None:
            return self._think_ids
        return resolve_mlx_think_token_ids(self._tokenizer)

    def _effective_prefill_tail_k(self) -> int:
        """Return caller-frozen `K` or explicit integer `BERYL_PREFILL_TAIL_TOKENS` (default `0`).

        Does NOT guess template tail widths from tensor shapes alone, since a forward hook on
        `[B, T, N]` cannot distinguish a final chat-templated prompt from an intermediate chunk
        or raw completion without caller-supplied prompt boundaries.
        """
        ctx_k = _REQUEST_PREFILL_TAIL_K.get()
        if ctx_k is not None:
            return max(0, int(ctx_k))
        explicit = parse_prefill_tail_spec(os.environ.get("BERYL_PREFILL_TAIL_TOKENS"))
        return int(explicit) if explicit is not None else 0

    def cache_salt(
        self,
        gate: Optional[int] = None,
        *,
        prompt_token_ids: Optional[list[int]] = None,
        provenance: str = PROVENANCE_UNKNOWN,
    ) -> str:
        """Return deterministic KV/prefix cache isolation salt for current residual sidecar and gate."""
        if not self.has_residual:
            # Probe-only `.bga` leaves hidden states 0-ULP identical -> never bust KV cache.
            return CACHE_SALT_GATE0
        g = self.effective_gate() if gate is None else (1 if gate else 0)
        if g == 0:
            return CACHE_SALT_GATE0
        if self.sidecar is not None and not self.sidecar.is_stage_sensitive:
            tail_k = 0
            p_hash = None
        elif prompt_token_ids is not None:
            tail_k = resolve_prefill_tail_tokens(
                self._tokenizer, prompt_token_ids=prompt_token_ids, provenance=provenance
            )
            p_hash = compute_prompt_identity_hash(prompt_token_ids) if tail_k > 0 else None
        else:
            tail_k = self._effective_prefill_tail_k()
            p_hash = None
        return make_cache_salt(
            g,
            digest=self._digest,
            prefill_tail_tokens=tail_k,
            prompt_hash=p_hash,
        )

    def site_active(self, site: int) -> bool:
        return 0 <= site < self.n_sites and self.active_sites[site]

    def reset_forward(self) -> None:
        """Clear per-forward cross-layer BGX3 consensus and `.bop` accumulators before layer 0."""
        self._agg_state = None
        self._agg_rows = 0
        if self.bop is not None:
            self.bop.reset_forward()

    def _build_default_token_gate(self, shape: tuple[int, ...]) -> mx.array:
        """Build [rows] uint8 TokenGate for standard [B, T, N] or [T, N] MLX activations."""
        rows = int(np.prod(shape[:-1]))
        in_think = _REQUEST_IN_THINK.get()
        row_in_think = _BATCH_ROW_IN_THINK.get()
        row_gates = _BATCH_ROW_GATES.get() if self.per_request else None
        if len(shape) == 3:
            bsz, seqlen, _ = shape
            if row_gates is not None and len(row_gates) != bsz:
                # Fail closed on scheduler/batch row mismatch rather than bleeding active gates onto gate=0 rows.
                return mx.zeros((rows,), dtype=mx.uint8)

            def _row_th(bi: int) -> bool:
                if row_in_think is not None and len(row_in_think) == bsz:
                    return bool(row_in_think[bi])
                return bool(in_think)

            if seqlen == 1:
                if row_gates is not None or (row_in_think is not None and len(row_in_think) == bsz):
                    arr = np.array(
                        [
                            int(TokenGate.ENABLE | (TokenGate.IN_THINK if _row_th(bi) else TokenGate.IN_ANSWER))
                            if (row_gates is None or row_gates[bi])
                            else 0
                            for bi in range(bsz)
                        ],
                        dtype=np.uint8,
                    )
                    return mx.array(arr)
                flag = int(TokenGate.ENABLE | (TokenGate.IN_THINK if in_think else TokenGate.IN_ANSWER))
                return mx.full((rows,), flag, dtype=mx.uint8)
            tail_k = self._effective_prefill_tail_k()
            row_flags = np.full((bsz, seqlen), int(TokenGate.ENABLE | TokenGate.IN_PREFILL), dtype=np.uint8)
            if tail_k > 0:
                start_col = max(0, seqlen - tail_k)
                for bi in range(bsz):
                    row_flags[bi, start_col:] = int(
                        TokenGate.ENABLE | (TokenGate.IN_THINK if _row_th(bi) else TokenGate.IN_ANSWER)
                    )
            if row_gates is not None:
                for bi, g in enumerate(row_gates):
                    if not g:
                        row_flags[bi, :] = 0
            return mx.array(row_flags.reshape(-1))
        if rows == 1:
            flag = int(TokenGate.ENABLE | (TokenGate.IN_THINK if in_think else TokenGate.IN_ANSWER))
            return mx.full((1,), flag, dtype=mx.uint8)
        tail_k = self._effective_prefill_tail_k()
        row_flags = np.full((rows,), int(TokenGate.ENABLE | TokenGate.IN_PREFILL), dtype=np.uint8)
        if tail_k > 0:
            row_flags[max(0, rows - tail_k) :] = int(
                TokenGate.ENABLE | (TokenGate.IN_THINK if in_think else TokenGate.IN_ANSWER)
            )
        return mx.array(row_flags)

    def apply(
        self,
        x: mx.array,
        site: int,
        *,
        token_gate: Optional[mx.array] = None,
    ) -> mx.array:
        """Observe read-only `.bop` and apply BGA/BGX3 steering at `site` (0-ULP on bypass)."""
        if not self.site_active(site):
            return x
        if x.shape[-1] != self.n_embd:
            return x

        # Read-only `.bop` observation leaves `x` bit-for-bit untouched.
        if self.bop is not None and self.bop.site_active(site):
            self.bop.observe_site(x, site)

        if not self.has_residual or not self._residual_active_sites[site]:
            return x

        if token_gate is None:
            row_gates = _BATCH_ROW_GATES.get() if self.per_request else None
            if row_gates is not None:
                if not any(row_gates):
                    return x
            elif self.effective_gate() == 0:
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
