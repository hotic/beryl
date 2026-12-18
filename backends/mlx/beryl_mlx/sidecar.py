"""MLX runtime sidecar state for Beryl BGA v1-v3 (BGX3), BOP1 probes, and BRL1 low-rank chunks."""

from __future__ import annotations

from contextvars import ContextVar
from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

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
from beryl.lowrank import LowRankAdapter
from beryl.probes import OverthinkProbe

from .bop_sidecar import MLXOverthinkSidecar, resolve_mlx_think_token_ids
from .kernel import apply_site
from .lowrank import MLXLowRankSidecar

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


@dataclass(frozen=True)
class ForwardStepContext:
    """Resolved per-forward scheduling context for BGA/BGX3, BOP1, and BRL1."""

    request_gate: Optional[int]
    batch_row_gates: Optional[tuple[int, ...]]
    request_in_think: Optional[bool]
    batch_row_in_think: Optional[tuple[bool, ...]]
    batch_req_ids: Optional[tuple[str, ...]] = None
    batch_is_prompt_boundary: Optional[tuple[bool, ...]] = None
    batch_sample_valid: Optional[tuple[bool, ...]] = None
    is_prefill: bool = False
    fail_closed: bool = False


_FORWARD_CONTEXT_RESOLVER: ContextVar[
    Optional[Callable[..., Optional[ForwardContextTuple | ForwardStepContext]]]
] = ContextVar("beryl_mlx_forward_context_resolver", default=None)
# Guard preventing `_model_root_call` from double-stepping BOP1 when `generate_step` handles it via logits_processors.
_BOP_LOGITS_PROCESSOR_ACTIVE: ContextVar[bool] = ContextVar(
    "beryl_mlx_bop_logits_processor_active", default=False
)
# Hard per-forward bypass flag set when scheduler batch/UID mapping fails closed (overrides `default_enabled`).
_FORWARD_FAIL_CLOSED: ContextVar[bool] = ContextVar("beryl_mlx_forward_fail_closed", default=False)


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
    resolver: Optional[Callable[..., Optional[ForwardContextTuple | ForwardStepContext]]]
):
    return _FORWARD_CONTEXT_RESOLVER.set(resolver)


def reset_forward_context_resolver(token) -> None:
    _FORWARD_CONTEXT_RESOLVER.reset(token)


def get_forward_context_resolver() -> Optional[
    Callable[..., Optional[ForwardContextTuple | ForwardStepContext]]
]:
    return _FORWARD_CONTEXT_RESOLVER.get()


def set_bop_logits_processor_active(active: bool):
    return _BOP_LOGITS_PROCESSOR_ACTIVE.set(bool(active))


def reset_bop_logits_processor_active(token) -> None:
    _BOP_LOGITS_PROCESSOR_ACTIVE.reset(token)


def is_bop_logits_processor_active() -> bool:
    return bool(_BOP_LOGITS_PROCESSOR_ACTIVE.get())


def set_forward_fail_closed(fail_closed: bool):
    return _FORWARD_FAIL_CLOSED.set(bool(fail_closed))


def reset_forward_fail_closed(token) -> None:
    _FORWARD_FAIL_CLOSED.reset(token)


def is_forward_fail_closed() -> bool:
    return bool(_FORWARD_FAIL_CLOSED.get())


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


def _compute_residual_digest(
    sidecar: Optional[BGASidecar],
    lowrank: Optional[LowRankAdapter],
) -> Optional[str]:
    """Match `BerylBundle.residual_digest` (excludes read-only BOP1 so tuning preserves KV cache)."""
    if sidecar is not None and lowrank is None:
        return sidecar.residual_digest()
    if sidecar is None and lowrank is not None:
        return lowrank.residual_digest()
    if sidecar is not None and lowrank is not None:
        combined = f"{sidecar.residual_digest()}:{lowrank.residual_digest()}"
        return hashlib.sha256(combined.encode("ascii")).hexdigest()[:12]
    return None


class MLXBgaSidecar:
    """In-memory MLX sidecar holding GPU-resident BGA v1-v3 (BGX3), BOP1 probe, and/or BRL1 low-rank tables."""

    def __init__(
        self,
        sidecar: Optional[BGASidecar],
        *,
        bop: Optional[OverthinkProbe] = None,
        lowrank: Optional[LowRankAdapter] = None,
        path: Optional[str | Path] = None,
        watched_paths: tuple[Path, ...] = (),
        default_enabled: bool = True,
        per_request: bool = False,
        force_pure: bool = False,
    ) -> None:
        if sidecar is None and bop is None and lowrank is None:
            raise ValueError(
                "MLXBgaSidecar requires at least one of BGASidecar, OverthinkProbe, or LowRankAdapter"
            )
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
        self.lowrank: Optional[MLXLowRankSidecar] = None
        self._load_components(sidecar, bop, lowrank)

    @classmethod
    def from_file(
        cls,
        path: str | Path,
        *,
        default_enabled: bool = True,
        per_request: bool = False,
        force_pure: bool = False,
    ) -> "MLXBgaSidecar":
        """Load a single `.bga` file (directional axes, read-only BOP1 probe, and/or BRL1 low-rank chunk)."""
        p = Path(path)
        bundle: BerylBundle = load_bundle(p, require_stateless=True)
        sc = cls(
            bundle.sidecar,
            bop=bundle.bop,
            lowrank=bundle.lowrank,
            path=p,
            watched_paths=bundle.watched_paths,
            default_enabled=default_enabled,
            per_request=per_request,
            force_pure=force_pure,
        )
        sc._digest = bundle.residual_digest
        return sc

    def _load_components(
        self,
        sidecar: Optional[BGASidecar],
        bop: Optional[OverthinkProbe],
        lowrank: Optional[LowRankAdapter] = None,
    ) -> None:
        self.sidecar = sidecar
        self.bop = MLXOverthinkSidecar(bop) if bop is not None else None
        self.lowrank = MLXLowRankSidecar(lowrank, force_pure=self.force_pure) if lowrank is not None else None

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
        else:
            ref = lowrank if lowrank is not None else bop
            assert ref is not None
            self.version = 3
            self.n_layers = ref.n_layers
            self.n_embd = ref.n_embd
            self.n_axes = 0
            self.n_sites = 2 * ref.n_layers
            self.flags = 0
            self.axis_modes = 0
            self.stage_masks = 0x77777777
            self.use_agg = False
            res_active = [False] * self.n_sites

        for label, comp in (("bop", bop), ("lowrank", lowrank)):
            if comp is not None and (comp.n_layers != self.n_layers or comp.n_embd != self.n_embd):
                raise ValueError(
                    f"Geometry mismatch for {label}: got ({comp.n_layers}L x {comp.n_embd}D), "
                    f"expected ({self.n_layers}L x {self.n_embd}D)"
                )

        # Residual-only digest (BGA + BRL1): tuning embedded BOP1 preserves Prefix KV Cache.
        self._digest = _compute_residual_digest(sidecar, lowrank)

        self._residual_active_sites = tuple(res_active)
        self.active_sites = tuple(
            bool(
                res_active[s]
                or (self.bop is not None and self.bop.site_active(s))
                or (self.lowrank is not None and self.lowrank.site_active(s))
            )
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
    def has_lowrank(self) -> bool:
        return self.lowrank is not None

    @property
    def mutates_residual(self) -> bool:
        return self.sidecar is not None or self.lowrank is not None

    @property
    def is_stage_sensitive(self) -> bool:
        return bool(
            (self.sidecar is not None and self.sidecar.is_stage_sensitive)
            or self.lowrank is not None
            or self.bop is not None
        )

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
        if bundle.n_layers != self.n_layers or bundle.n_embd != self.n_embd:
            raise ValueError(
                f"Hot-reload shape mismatch: expected ({self.n_layers}, {self.n_embd}), "
                f"got ({bundle.n_layers}, {bundle.n_embd})"
            )
        self._load_components(bundle.sidecar, bundle.bop, bundle.lowrank)
        self._digest = bundle.residual_digest
        self._watched_paths = bundle.watched_paths
        self._mtimes = _snapshot_mtimes(self._watched_paths)
        return True

    def effective_gate(self) -> int:
        if _FORWARD_FAIL_CLOSED.get():
            return 0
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
        if not self.mutates_residual:
            # Probe-only `.bga` leaves hidden states 0-ULP identical -> never bust KV cache.
            return CACHE_SALT_GATE0
        g = self.effective_gate() if gate is None else (1 if gate else 0)
        if g == 0:
            return CACHE_SALT_GATE0
        residual_stage_sensitive = self.has_lowrank or (
            self.sidecar is not None and self.sidecar.is_stage_sensitive
        )
        if not residual_stage_sensitive:
            tail_k = 0
            p_hash = None
        elif prompt_token_ids is not None:
            tail_k = resolve_prefill_tail_tokens(
                self._tokenizer, prompt_token_ids=prompt_token_ids, provenance=provenance
            )
            if self.has_lowrank and tail_k < 1:
                tail_k = 1
            p_hash = compute_prompt_identity_hash(prompt_token_ids) if tail_k > 0 else None
        else:
            tail_k = self._effective_prefill_tail_k()
            if self.has_lowrank and tail_k < 1:
                tail_k = 1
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
        """Clear per-forward cross-layer BGX3 consensus, BOP1, and BRL1 route accumulators before layer 0."""
        self._agg_state = None
        self._agg_rows = 0
        if self.bop is not None:
            self.bop.reset_forward()
        if self.lowrank is not None:
            self.lowrank.reset_forward()

    def configure_lowrank_batch(
        self,
        row_req_ids: Sequence[Optional[str]],
        row_is_prompt_boundary: Sequence[bool],
    ) -> None:
        """Configure per-row request slots and prompt-boundary flags for embedded `BRL1` execution."""
        if self.lowrank is not None:
            self.lowrank.configure_batch(row_req_ids, row_is_prompt_boundary)

    def clear_lowrank_batch(self) -> None:
        """Clear per-forward explicit `BRL1` batch configuration."""
        if self.lowrank is not None:
            self.lowrank.clear_batch()

    def finish_request(self, req_id: str) -> None:
        """Release all per-request state (`BOP1` tracker and `BRL1` route latch) upon request completion."""
        if self.bop is not None:
            self.bop.finish_request(req_id)
        if self.lowrank is not None:
            self.lowrank.finish_request(req_id)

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

    @staticmethod
    def _build_lowrank_row_gate(shape: tuple[int, ...], row_gates: tuple[int, ...]) -> mx.array:
        rows = int(np.prod(shape[:-1]))
        if len(shape) == 3:
            bsz, seqlen, _ = shape
            if len(row_gates) != bsz:
                return mx.zeros((rows,), dtype=mx.uint8)
            arr = np.repeat(np.array([1 if g else 0 for g in row_gates], dtype=np.uint8), seqlen)
            return mx.array(arr)
        if len(row_gates) != rows:
            return mx.zeros((rows,), dtype=mx.uint8)
        return mx.array(np.array([1 if g else 0 for g in row_gates], dtype=np.uint8))

    def apply(
        self,
        x: mx.array,
        site: int,
        *,
        token_gate: Optional[mx.array] = None,
    ) -> mx.array:
        """Execute read-only `BOP1` -> `BGA/BGX3` -> `BRL1` at `site` (0-ULP on bypass)."""
        if not self.site_active(site):
            return x
        if x.shape[-1] != self.n_embd:
            return x
        if token_gate is None and _FORWARD_FAIL_CLOSED.get():
            return x

        # 1. Read-only `BOP1` observation leaves `x` bit-for-bit untouched.
        if self.bop is not None and self.bop.site_active(site):
            self.bop.observe_site(x, site)

        has_bga_site = self.has_residual and self._residual_active_sites[site]
        has_brl_site = self.lowrank is not None and self.lowrank.site_active(site)
        if not has_bga_site and not has_brl_site:
            return x

        rows = int(x.size // self.n_embd)
        if rows == 0:
            return x

        row_gates = _BATCH_ROW_GATES.get() if (token_gate is None and self.per_request) else None
        if token_gate is None:
            if row_gates is not None:
                if not any(row_gates):
                    return x
            elif self.effective_gate() == 0:
                return x
            tg_explicit: Optional[mx.array] = None
        else:
            tg_explicit = token_gate.astype(mx.uint8).reshape((rows,))

        out = x

        # 2. Directional BGA / BGX3 steering.
        if has_bga_site:
            tg_bga = self._build_default_token_gate(out.shape) if tg_explicit is None else tg_explicit
            if self._agg_state is None or self._agg_rows != rows:
                self._agg_state = mx.zeros((rows, self.n_axes), dtype=mx.float32)
                self._agg_rows = rows

            out, new_agg = apply_site(
                out,
                self.params4[site],
                self.dir_v[site],
                self.det_v[site],
                tg_bga,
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

        # 3. Embedded `BRL1` low-rank subspace (AutoRoute probe and/or write block).
        if has_brl_site and self.lowrank is not None:
            tg_brl = tg_explicit
            if tg_brl is None and row_gates is not None:
                tg_brl = self._build_lowrank_row_gate(out.shape, row_gates)
            out = self.lowrank.apply_site(
                out,
                site,
                token_gate=tg_brl,
                explicit_token_gate=(tg_explicit is not None),
            )

        return out


def env_bool(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")
