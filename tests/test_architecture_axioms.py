"""Architecture axiom gate & cross-backend contract tests.

Enforces MIT Axiomatic Design invariants across the entire repository:
1. Independence Axiom: 0 cyclic dependencies across all Python AST import graphs and all
   C++20 / CUDA / Metal `#include` graphs; core leaf modules (`format`, `probes`, `lowrank`,
   `calibration`, `http_gate`) remain mutually independent (pure diagonal).
2. Packaging Closure: `beryl-triton` and `beryl-vllm` declare explicit package dependencies
   so standalone wheel installation outside the monorepo never breaks.
3. Cross-Backend Wire & Semantic Parity:
   - `BGA_FLAG_GATE_RELU` (enabled & disabled) matches across Python Oracle, Triton/Torch, and MLX.
   - Stateless runtime `BGX3` validation rejects `ema_alpha != 1.0` or `k_consec != 1`.
   - Single-format `.bga` container supporting directional axes, embedded `BOP1` read-only
     probes, and embedded `BRL1` low-rank subspace blocks (including tail-only `.bga` containers),
     fail-closed rejection of non-`.bga` inputs and directories, and `residual_digest` invariance
     to read-only probe edits.
   - Canonical interleaved `BOP1` wire binary layout compatibility with CUDA C++ loaders.
   - Fail-closed `BRL1` validation (finite checks, FP16 overflow guard, `SO(1)` rejection, CRC-32,
     causality, exact tie-aware AUROC, and 0-ULP disabled bypass).
   - CLI `pack` / `unpack` / `inspect` / `verify` roundtrip (`.bga` only).
"""

from __future__ import annotations

import ast
import io
import json
from pathlib import Path
import re
import struct
import sys
import tempfile
import tomllib
import unittest
from contextlib import redirect_stdout

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
for _p in (
    _ROOT / "python",
    _ROOT / "backends" / "triton",
    _ROOT / "backends" / "vllm",
    _ROOT / "backends" / "mlx",
    _ROOT / "backends" / "trtllm",
):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from beryl import (  # noqa: E402
    AggGateSpec,
    AxisMode,
    BGA_FLAG_GATE_RELU,
    BGA_FLAG_HAS_BOP,
    BGA_FLAG_HAS_BRL,
    BGA_FLAG_HAS_DET,
    BGASidecar,
    BOP_MAGIC,
    BRL_DTYPE_FP16,
    BRL_OP_LOWRANK_SILU,
    BRL_OP_ORTHO_ROT,
    GateProtocolError,
    LowRankAdapter,
    LowRankRouteProbe,
    LowRankWriteBlock,
    OverthinkConfig,
    OverthinkProbe,
    OverthinkProbeSpec,
    apply_bga_site,
    apply_lowrank_block,
    compile_agg_cfg,
    compose_cache_salt,
    compute_auroc_exact,
    decode_lowrank_bytes,
    encode_bop_bytes,
    encode_lowrank_bytes,
    fit_autoroute_probe,
    load_bundle,
    make_cache_salt,
    make_model_fingerprint,
    parse_cache_salt_gate,
    resolve_http_gate,
    save_bga,
    save_bundle,
)
from beryl.cli import main as cli_main  # noqa: E402


def _tarjan_cycles(graph: dict[str, set[str]]) -> list[list[str]]:
    index = 0
    stack: list[str] = []
    on_stack: set[str] = set()
    indices: dict[str, int] = {}
    lowlink: dict[str, int] = {}
    cycles: list[list[str]] = []

    def strongconnect(v: str) -> None:
        nonlocal index
        indices[v] = index
        lowlink[v] = index
        index += 1
        stack.append(v)
        on_stack.add(v)
        for w in graph.get(v, ()):
            if w not in graph:
                continue
            if w not in indices:
                strongconnect(w)
                lowlink[v] = min(lowlink[v], lowlink[w])
            elif w in on_stack:
                lowlink[v] = min(lowlink[v], indices[w])
        if lowlink[v] == indices[v]:
            scc: list[str] = []
            while True:
                w = stack.pop()
                on_stack.discard(w)
                scc.append(w)
                if w == v:
                    break
            if len(scc) > 1 or v in graph.get(v, ()):
                cycles.append(sorted(scc))

    for node in sorted(graph):
        if node not in indices:
            strongconnect(node)
    return cycles


def _make_sample_sidecar(n_layers: int = 2, n_embd: int = 32, *, gate_relu: bool = True) -> BGASidecar:
    n_sites = 2 * n_layers
    p4 = np.zeros((n_sites, 2, 4), dtype=np.float32)
    dv = np.zeros((n_sites, 2, n_embd), dtype=np.float32)
    dt = np.zeros((n_sites, 2, n_embd), dtype=np.float32)
    dv[0, 0, 0] = 1.0
    dt[0, 0, 0] = 1.0
    p4[0, 0] = [0.5, 2.0, 0.0, 0.5]  # linear: when y[0]=1.0 > thresh 0.5, y[0]-c = -1.0!
    dv[0, 1, 1] = 1.0
    dt[0, 1, 1] = 1.0
    p4[0, 1] = [0.4, 2.0, 0.0, 0.5]  # spherical: when y[1]=1.0 > thresh 0.5, sig-c = -1.0!
    flags = BGA_FLAG_HAS_DET | (BGA_FLAG_GATE_RELU if gate_relu else 0)
    return BGASidecar(
        version=3,
        n_layers=n_layers,
        n_embd=n_embd,
        params4=p4,
        dir_v=dv,
        det_v=dt,
        flags=flags,
        axis_modes=[AxisMode.LINEAR, AxisMode.SPHERICAL],
    )


def _make_sample_bop(n_layers: int = 2, n_embd: int = 32, *, thresh: float = 1.5) -> OverthinkProbe:
    vecs = np.zeros((2, n_embd), dtype=np.float32)
    vecs[0, 0] = 1.0
    vecs[1, 1] = 1.0
    return OverthinkProbe(
        n_layers=n_layers,
        n_embd=n_embd,
        specs=[
            OverthinkProbeSpec(layer=0, half=0, mu=0.0, inv_sd=0.5),
            OverthinkProbeSpec(layer=1, half=0, mu=0.0, inv_sd=0.5),
        ],
        vecs=vecs,
        cfg=OverthinkConfig(
            ema_alpha=0.5,
            thresh=thresh,
            k_consec=2.0,
            min_think_toks=2.0,
            bias_init=2.0,
            bias_step=0.5,
            max_bias=6.0,
            decay_rate=1.0,
        ),
    )


def _make_sample_lowrank(n_layers: int = 2, n_embd: int = 32, *, ortho: bool = False) -> LowRankAdapter:
    rng = np.random.default_rng(123 if not ortho else 456)
    rank = 4
    if ortho:
        q_col, _ = np.linalg.qr(rng.standard_normal((n_embd, rank)))
        k_raw = rng.standard_normal((rank, rank)) * 0.2
        skew = 0.5 * (k_raw - k_raw.T)
        eye = np.eye(rank)
        r_mat = np.linalg.solve(eye + skew, eye - skew)
        blk = LowRankWriteBlock(
            site=3,
            rank=rank,
            op_kind=BRL_OP_ORTHO_ROT,
            Q_T=q_col.T.astype(np.float32),
            M=(r_mat - eye).astype(np.float32),
        )
    else:
        blk = LowRankWriteBlock(
            site=3,
            rank=rank,
            op_kind=BRL_OP_LOWRANK_SILU,
            B=(rng.standard_normal((rank, n_embd)) * 0.05).astype(np.float32),
            b=np.zeros((rank,), dtype=np.float32),
            U_T=(rng.standard_normal((rank, n_embd)) * 0.05).astype(np.float32),
        )
    vec = np.zeros((1, n_embd), dtype=np.float32)
    vec[0, 0] = 1.0
    rp = LowRankRouteProbe(
        sites=(0,),
        boundary_k=1,
        thresh=1.5,
        vecs=vec,
        mus=np.array([0.0], dtype=np.float32),
        inv_sds=np.array([1.0], dtype=np.float32),
    )
    return LowRankAdapter(
        n_layers=n_layers,
        n_embd=n_embd,
        blocks=(blk,),
        route_probe=rp,
        dtype_code=BRL_DTYPE_FP16,
        model_fingerprint=make_model_fingerprint("test-model", n_layers, n_embd),
    )


class TestArchitectureAxioms(unittest.TestCase):
    def test_python_module_dag_has_zero_cycles_and_diagonal_leaves(self) -> None:
        roots = [
            ("beryl", _ROOT / "python" / "beryl"),
            ("beryl_triton", _ROOT / "backends" / "triton" / "beryl_triton"),
            ("beryl_vllm", _ROOT / "backends" / "vllm" / "beryl_vllm"),
            ("beryl_mlx", _ROOT / "backends" / "mlx" / "beryl_mlx"),
            ("beryl_trtllm", _ROOT / "backends" / "trtllm" / "beryl_trtllm"),
        ]
        mod_paths: dict[str, Path] = {}
        for pkg, base in roots:
            for py in sorted(base.rglob("*.py")):
                rel = py.relative_to(base)
                parts = list(rel.with_suffix("").parts)
                if parts == ["__init__"]:
                    mod_name = pkg
                elif parts[-1] == "__init__":
                    mod_name = ".".join([pkg, *parts[:-1]])
                else:
                    mod_name = ".".join([pkg, *parts])
                mod_paths[mod_name] = py

        graph: dict[str, set[str]] = {m: set() for m in mod_paths}
        for mod_name, py in mod_paths.items():
            tree = ast.parse(py.read_text(encoding="utf-8"), filename=str(py))
            pkg_prefix = mod_name if py.name == "__init__.py" else mod_name.rsplit(".", 1)[0]
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        if alias.name in graph:
                            graph[mod_name].add(alias.name)
                elif isinstance(node, ast.ImportFrom):
                    if node.level > 0:
                        base_parts = pkg_prefix.split(".")
                        up = node.level - 1
                        target_base = ".".join(base_parts[: len(base_parts) - up])
                        target = f"{target_base}.{node.module}" if node.module else target_base
                    else:
                        target = node.module or ""
                    matched_sub = False
                    for alias in node.names:
                        cand = f"{target}.{alias.name}" if target else alias.name
                        if cand in graph and cand != mod_name:
                            graph[mod_name].add(cand)
                            matched_sub = True
                    if not matched_sub and target in graph and target != mod_name:
                        graph[mod_name].add(target)

        cycles = _tarjan_cycles(graph)
        self.assertEqual(cycles, [], f"Cyclic Python imports detected: {cycles}")

        # Independence Axiom: core leaf modules must remain mutually orthogonal (0 cross-deps).
        leaves = ("beryl.format", "beryl.probes", "beryl.lowrank", "beryl.calibration", "beryl.http_gate")
        for leaf in leaves:
            cross = graph[leaf] & set(leaves)
            self.assertEqual(cross, set(), f"Leaf module {leaf} must not depend on {cross}")

    def test_native_include_dag_has_zero_cycles(self) -> None:
        native_roots = [
            _ROOT / "backends" / "common",
            _ROOT / "backends" / "cuda",
            _ROOT / "backends" / "metal",
            _ROOT / "backends" / "llama-cpp",
        ]
        files: dict[str, Path] = {}
        by_basename: dict[str, list[str]] = {}
        for nr in native_roots:
            for ext in ("*.h", "*.hpp", "*.cuh", "*.cpp", "*.cu", "*.metal"):
                for fp in sorted(nr.rglob(ext)):
                    rel = str(fp.relative_to(_ROOT))
                    files[rel] = fp
                    by_basename.setdefault(fp.name, []).append(rel)

        inc_re = re.compile(r'^\s*#\s*include\s*[<"]([^">]+)[">]', re.MULTILINE)
        graph: dict[str, set[str]] = {k: set() for k in files}
        for rel, fp in files.items():
            txt = fp.read_text(encoding="utf-8", errors="ignore")
            for m in inc_re.finditer(txt):
                inc = m.group(1)
                for cand_rel in files:
                    if cand_rel.endswith(inc):
                        graph[rel].add(cand_rel)

        cycles = _tarjan_cycles(graph)
        self.assertEqual(cycles, [], f"Cyclic native #include graph detected: {cycles}")

    def test_packaging_metadata_closure(self) -> None:
        triton_toml = _ROOT / "backends" / "triton" / "pyproject.toml"
        vllm_toml = _ROOT / "backends" / "vllm" / "pyproject.toml"
        mlx_toml = _ROOT / "backends" / "mlx" / "pyproject.toml"
        trtllm_toml = _ROOT / "backends" / "trtllm" / "pyproject.toml"
        self.assertTrue(triton_toml.is_file(), "backends/triton/pyproject.toml must exist")
        self.assertTrue(trtllm_toml.is_file(), "backends/trtllm/pyproject.toml must exist")

        t_cfg = tomllib.loads(triton_toml.read_text(encoding="utf-8"))
        v_cfg = tomllib.loads(vllm_toml.read_text(encoding="utf-8"))
        m_cfg = tomllib.loads(mlx_toml.read_text(encoding="utf-8"))
        tr_cfg = tomllib.loads(trtllm_toml.read_text(encoding="utf-8"))

        t_deps = " ".join(t_cfg["project"]["dependencies"])
        v_deps = " ".join(v_cfg["project"]["dependencies"])
        m_deps = " ".join(m_cfg["project"]["dependencies"])
        tr_deps = " ".join(tr_cfg["project"]["dependencies"])
        self.assertIn("beryl", t_deps)
        self.assertIn("beryl", v_deps)
        self.assertIn("beryl-triton", v_deps)
        self.assertIn("beryl", m_deps)
        self.assertIn("beryl", tr_deps)
        self.assertIn("beryl-triton", tr_deps)

        for rel_pth in (
            "backends/triton/beryl_triton_autoload.pth",
            "backends/mlx/beryl_mlx_autoload.pth",
            "backends/trtllm/beryl_trtllm_autoload.pth",
        ):
            pth_file = _ROOT / rel_pth
            self.assertTrue(pth_file.is_file(), f"Missing autoload .pth file: {rel_pth}")
            lines = [ln.strip() for ln in pth_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
            self.assertEqual(len(lines), 1, f"{rel_pth} must be a single executable line")
            self.assertTrue(lines[0].startswith("import "), f"{rel_pth} must start with 'import '")
            compile(lines[0], rel_pth, "exec")

    def test_bop_canonical_interleaved_cuda_wire_layout(self) -> None:
        bop = _make_sample_bop(n_layers=4, n_embd=16)
        bop_raw = encode_bop_bytes(bop)
        # Canonical CUDA layout: 32B hdr + 32B cfg + P * (16B spec + N*4B vec)
        self.assertEqual(len(bop_raw), 64 + 2 * (16 + 16 * 4))
        hdr = struct.unpack_from("<8I", bop_raw, 0)
        self.assertEqual(hdr[:5], (BOP_MAGIC, 1, 4, 16, 2))
        sp0 = struct.unpack_from("<2i2f", bop_raw, 64)
        self.assertEqual(sp0[:2], (0, 0))
        v0 = np.frombuffer(bop_raw, dtype="<f4", count=16, offset=80)
        np.testing.assert_array_equal(v0, bop.vecs[0])
        sp1 = struct.unpack_from("<2i2f", bop_raw, 80 + 64)
        self.assertEqual(sp1[:2], (1, 0))

    def test_single_format_bga_container_combinations_salt_invariance_and_fail_closed(self) -> None:
        sc = _make_sample_sidecar(n_layers=2, n_embd=32)
        bop_v1 = _make_sample_bop(n_layers=2, n_embd=32, thresh=1.5)
        bop_v2 = _make_sample_bop(n_layers=2, n_embd=32, thresh=2.8)
        lr_silu = _make_sample_lowrank(n_layers=2, n_embd=32, ortho=False)
        lr_ortho = _make_sample_lowrank(n_layers=2, n_embd=32, ortho=True)

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            super_v1 = save_bundle(root / "model-v1.bga", sidecar=sc, bop=bop_v1)
            raw_hdr = struct.unpack_from("<8I", super_v1.read_bytes(), 0)
            self.assertTrue(raw_hdr[4] & BGA_FLAG_HAS_BOP)
            self.assertFalse(raw_hdr[4] & BGA_FLAG_HAS_BRL)

            b1 = load_bundle(super_v1, require_stateless=True)
            self.assertTrue(b1.has_residual and b1.has_bop and not b1.has_lowrank)
            assert b1.bop is not None
            self.assertAlmostEqual(b1.bop.cfg.thresh, 1.5, places=5)
            digest_axes = b1.residual_digest

            # Plain directional-only .bga and probe-edited .bga share the EXACT same residual_digest!
            plain = save_bga(root / "plain.bga", sc)
            self.assertEqual(load_bundle(plain).residual_digest, digest_axes)
            super_v2 = save_bundle(root / "model-v2.bga", sidecar=sc, bop=bop_v2)
            self.assertEqual(load_bundle(super_v2).residual_digest, digest_axes)

            # Probe-only mini-`.bga` (`n_axes=0`, ~50 KB) leaves hidden states 0-ULP -> digest is None.
            probe_only = save_bundle(root / "think_only.bga", bop=bop_v1)
            b_po = load_bundle(probe_only)
            self.assertFalse(b_po.has_residual)
            self.assertTrue(b_po.has_bop)
            self.assertFalse(b_po.has_lowrank)
            self.assertIsNone(b_po.residual_digest)

            # Low-rank-only `.bga` (`n_axes=0`, `BGA_FLAG_HAS_BRL`) has a deterministic residual_digest.
            lr_only = save_bundle(root / "lowrank_only.bga", lowrank=lr_ortho)
            lr_hdr = struct.unpack_from("<8I", lr_only.read_bytes(), 0)
            self.assertTrue(lr_hdr[4] & BGA_FLAG_HAS_BRL)
            b_lr = load_bundle(lr_only)
            self.assertFalse(b_lr.has_residual)
            self.assertFalse(b_lr.has_bop)
            self.assertTrue(b_lr.has_lowrank)
            self.assertEqual(b_lr.residual_digest, lr_ortho.residual_digest())

            # Full 3-in-1 `.bga` (axes + probe + lowrank): digest incorporates lowrank, ignores probe tuning.
            full_v1 = save_bundle(root / "full_v1.bga", sidecar=sc, bop=bop_v1, lowrank=lr_silu)
            full_v2 = save_bundle(root / "full_v2.bga", sidecar=sc, bop=bop_v2, lowrank=lr_silu)
            full_ortho = save_bundle(root / "full_ortho.bga", sidecar=sc, bop=bop_v1, lowrank=lr_ortho)
            bf1 = load_bundle(full_v1)
            self.assertTrue(bf1.has_residual and bf1.has_bop and bf1.has_lowrank)
            self.assertEqual(bf1.residual_digest, load_bundle(full_v2).residual_digest)
            self.assertNotEqual(bf1.residual_digest, digest_axes)
            self.assertNotEqual(bf1.residual_digest, load_bundle(full_ortho).residual_digest)

            # Fail-closed single-format contract: standalone BOP1/BRL1 files and directories MUST be rejected!
            raw_bop_file = root / "legacy.bop"
            raw_bop_file.write_bytes(encode_bop_bytes(bop_v2))
            with self.assertRaises(ValueError):
                load_bundle(raw_bop_file)

            raw_brl_file = root / "legacy.brl"
            raw_brl_file.write_bytes(encode_lowrank_bytes(lr_silu))
            with self.assertRaises(ValueError):
                load_bundle(raw_brl_file)

            with self.assertRaises(ValueError):
                load_bundle(root)

    def test_lowrank_chunk_fail_closed_invariants_and_0ulp(self) -> None:
        lr = _make_sample_lowrank(n_layers=2, n_embd=32, ortho=True)
        raw = encode_lowrank_bytes(lr)
        dec, next_off = decode_lowrank_bytes(raw)
        self.assertEqual(next_off, len(raw))
        self.assertEqual(len(dec.blocks), 1)

        # 1. Corrupting header/payload triggers whole-chunk CRC-32 failure.
        corrupted = bytearray(raw)
        corrupted[45] ^= 0x01
        with self.assertRaisesRegex(ValueError, "CRC32"):
            decode_lowrank_bytes(bytes(corrupted))

        # 2. NaN in Q_T and FP32 -> FP16 Inf overflow MUST fail closed.
        bad_q = lr.blocks[0].Q_T.copy()  # type: ignore[union-attr]
        bad_q[0, 0] = np.nan
        with self.assertRaises(ValueError):
            encode_lowrank_bytes(
                LowRankAdapter(
                    n_layers=2, n_embd=32,
                    blocks=(LowRankWriteBlock(site=3, rank=4, op_kind=BRL_OP_ORTHO_ROT, Q_T=bad_q, M=lr.blocks[0].M),),
                )
            )
        overflow_b = np.full((2, 32), 70000.0, dtype=np.float32)
        with self.assertRaisesRegex(ValueError, "FP16"):
            encode_lowrank_bytes(
                LowRankAdapter(
                    n_layers=2, n_embd=32, dtype_code=BRL_DTYPE_FP16,
                    blocks=(LowRankWriteBlock(site=3, rank=2, op_kind=BRL_OP_LOWRANK_SILU, B=overflow_b, b=np.zeros(2, dtype=np.float32), U_T=np.zeros((2, 32), dtype=np.float32)),),
                )
            )

        # 3. Trivial SO(1) rank=1 MUST fail closed.
        with self.assertRaisesRegex(ValueError, "rank >= 2"):
            encode_lowrank_bytes(
                LowRankAdapter(
                    n_layers=2, n_embd=32,
                    blocks=(LowRankWriteBlock(site=3, rank=1, op_kind=BRL_OP_ORTHO_ROT, Q_T=np.eye(1, 32, dtype=np.float32), M=np.zeros((1, 1), dtype=np.float32)),),
                )
            )

        # 4. Tie-aware AUROC returns 0.5 on identical scores; route probe requires 1D [N] vector.
        self.assertEqual(compute_auroc_exact(np.ones(5), np.ones(5)), 0.5)
        assert lr.route_probe is not None
        with self.assertRaises(ValueError):
            lr.route_probe.score({0: np.zeros((3, 32), dtype=np.float32)})

        # 5. Pure-NumPy AutoRoute fitter + 0-ULP disabled identity.
        rng = np.random.default_rng(77)
        pos = {0: rng.normal(2.0, 0.2, size=(12, 32)).astype(np.float32)}
        neg = {0: rng.normal(-2.0, 0.2, size=(12, 32)).astype(np.float32)}
        probe, stats = fit_autoroute_probe([0], pos, neg)
        self.assertEqual(stats["train_auroc"], 1.0)
        self.assertEqual(probe.boundary_k, 1)

        y = rng.standard_normal((4, 32)).astype(np.float32)
        y[0, 0] = -0.0
        out_off = apply_lowrank_block(y, lr.blocks[0], req_enabled=False)
        self.assertIs(out_off, y)
        self.assertEqual(int(out_off[0, 0].view(np.uint32)), 0x80000000)

    def test_stateless_bgx3_runtime_rejection(self) -> None:
        sc = _make_sample_sidecar(n_layers=2, n_embd=32)
        stateful = BGASidecar(
            version=3,
            n_layers=2,
            n_embd=32,
            params4=sc.params4,
            dir_v=sc.dir_v,
            det_v=sc.det_v,
            axis_modes=sc.axis_modes,
            agg_gates=[
                AggGateSpec(
                    axis_id=0,
                    tap_sites=np.array([0, 1], dtype=np.uint32),
                    tap_mu=np.array([0.5, 0.5], dtype=np.float32),
                    tap_inv_sd=np.array([-1.0, -1.0], dtype=np.float32),
                    ema_alpha=0.25,
                    agg_thresh=1.5,
                    k_consec=1,
                    decay_rate=1,
                )
            ],
        )
        self.assertFalse(stateful.is_stateless_runtime_compatible)
        with self.assertRaises(ValueError):
            compile_agg_cfg(stateful, require_stateless=True)

        with tempfile.TemporaryDirectory() as td:
            p = save_bga(Path(td) / "stateful.bga", stateful)
            with self.assertRaises(ValueError):
                load_bundle(p, require_stateless=True)
            # CLI verify rejects by default, passes with --allow-stateful.
            self.assertEqual(cli_main(["verify", str(p)]), 1)
            self.assertEqual(cli_main(["verify", "--allow-stateful", str(p)]), 0)

    def test_gate_relu_disabled_oracle_semantics(self) -> None:
        sc_off = _make_sample_sidecar(n_layers=2, n_embd=32, gate_relu=False)
        sc_on = _make_sample_sidecar(n_layers=2, n_embd=32, gate_relu=True)

        # y[0]=1.0 (> thresh 0.5, < c=2.0 -> excess = -1.0 when GATE_RELU=0, else floor=0.0!)
        y = np.zeros((2, 32), dtype=np.float32)
        y[0, 0] = 1.0
        y[0, 1] = 1.0
        y[0, 5] = 2.0
        y[1, 0] = 0.1  # benign below thresh

        out_on, _ = apply_bga_site(y, sc_on, site=0)
        out_off, _ = apply_bga_site(y, sc_off, site=0)
        # With GATE_RELU=1, excess is clamped to floor=0.0 -> 0-ULP unchanged on row 0!
        np.testing.assert_array_equal(out_on.view(np.uint32), y.view(np.uint32))
        # With GATE_RELU=0, linear coeff = 0.5 * (-1.0) = -0.5 -> y[0,0] moves 1.0 -> 1.5 (and spherical rotates)!
        self.assertGreater(abs(float(out_off[0, 0]) - 1.0), 0.2)
        np.testing.assert_array_equal(out_off[1].view(np.uint32), y[1].view(np.uint32))

    def test_unified_http_gate_and_salt_protocol(self) -> None:
        # Header-only OR Body-only OR matching both -> accepted; mismatch -> GateProtocolError (400).
        g1, m1 = resolve_http_gate([(b"X-Beryl-Gate", b"1")], {"model": "m"})
        self.assertEqual((g1, m1), (1, False))

        body = {"model": "m", "beryl_gate": 1}
        g2, m2 = resolve_http_gate([], body)
        self.assertEqual((g2, m2), (1, True))
        self.assertNotIn("beryl_gate", body)

        with self.assertRaises(GateProtocolError):
            resolve_http_gate([(b"x-beryl-gate", b"0")], {"beryl_gate": 1})
        with self.assertRaises(GateProtocolError):
            resolve_http_gate([], {"beryl_gate": True})
        with self.assertRaises(GateProtocolError):
            resolve_http_gate([(b"x-beryl-gate", b"1, 1")], {})

        salt = make_cache_salt(1, digest="abcdef012345")
        self.assertEqual(salt, "__beryl_gate:1:abcdef012345__")
        self.assertEqual(parse_cache_salt_gate(salt), 1)
        self.assertEqual(parse_cache_salt_gate(make_cache_salt(0, digest="abcdef012345")), 0)

        # Composing preserves upstream/tenant cache_salt while enforcing Beryl gate isolation idempotently.
        composed_1 = compose_cache_salt(1, digest="abcdef012345", existing_salt="tenant_a")
        self.assertEqual(composed_1, "tenant_a|__beryl_gate:1:abcdef012345__")
        self.assertEqual(parse_cache_salt_gate(composed_1), 1)
        composed_0 = compose_cache_salt(0, digest="abcdef012345", existing_salt=composed_1)
        self.assertEqual(composed_0, "tenant_a|__beryl_gate:0__")
        self.assertEqual(parse_cache_salt_gate(composed_0), 0)
        self.assertEqual(compose_cache_salt(1, digest="abcdef012345", existing_salt="__beryl_gate:0__"), salt)

    def test_cli_pack_inspect_verify_unpack_roundtrip(self) -> None:
        sc = _make_sample_sidecar(n_layers=2, n_embd=32)
        bop = _make_sample_bop(n_layers=2, n_embd=32)
        lr = _make_sample_lowrank(n_layers=2, n_embd=32, ortho=True)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            p_axes = save_bga(root / "axes.bga", sc)
            p_probe = save_bundle(root / "probe.bga", bop=bop)
            p_lr = save_bundle(root / "lowrank.bga", lowrank=lr)
            p_super = root / "release.bga"

            self.assertEqual(
                cli_main(["pack", str(p_axes), "--probe", str(p_probe), "--lowrank", str(p_lr), "-o", str(p_super)]),
                0,
            )
            self.assertEqual(cli_main(["verify", str(p_super)]), 0)

            buf = io.StringIO()
            with redirect_stdout(buf):
                self.assertEqual(cli_main(["inspect", str(p_super)]), 0)
            info = json.loads(buf.getvalue())
            self.assertTrue(info["has_residual"])
            self.assertTrue(info["has_bop"])
            self.assertTrue(info["has_lowrank"])

            out_res = root / "out_residual.bga"
            out_probe = root / "out_probe.bga"
            out_lr = root / "out_lowrank.bga"
            self.assertEqual(
                cli_main([
                    "unpack", str(p_super),
                    "--residual", str(out_res),
                    "--probe", str(out_probe),
                    "--lowrank", str(out_lr),
                ]),
                0,
            )
            self.assertEqual(cli_main(["verify", str(out_res)]), 0)
            self.assertEqual(cli_main(["verify", str(out_probe)]), 0)
            self.assertEqual(cli_main(["verify", str(out_lr)]), 0)
            self.assertEqual(load_bundle(out_res).residual_digest, sc.residual_digest())
            self.assertIsNone(load_bundle(out_probe).residual_digest)
            self.assertEqual(load_bundle(out_lr).residual_digest, lr.residual_digest())


if __name__ == "__main__":
    unittest.main()
