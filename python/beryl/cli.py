"""Command-line utilities for inspecting, verifying, packing, and unpacking `.bga` files."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

from beryl.bundle import load_bundle, save_bundle
from beryl.format import save_bga
from beryl.lowrank import apply_lowrank_block, validate_lowrank_adapter
from beryl.ops import apply_bga_site
from beryl.paired_cascade import CascadeCalibrationConfig, calibrate_paired_cascade_bga
from beryl.pipeline import (
    calibrate_bga_from_activations,
    calibrate_bop_from_activations,
    collect_hf_activations,
    load_calibration_npz,
    load_prompts_jsonl,
)
from beryl.probes import OverthinkConfig


def cmd_inspect(args: argparse.Namespace) -> int:
    path = Path(args.path)
    bundle = load_bundle(path)
    raw = path.read_bytes()
    info: dict[str, object] = {
        "path": str(path),
        **bundle.summary(),
        "bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }
    print(json.dumps(info, indent=2))
    return 0


def cmd_verify(args: argparse.Namespace) -> int:
    path = Path(args.path)
    bundle = load_bundle(path)
    issues: list[str] = []

    sidecar = bundle.sidecar
    if sidecar is not None:
        if not args.allow_stateful and not sidecar.is_stateless_runtime_compatible:
            issues.append(
                "BGX3 AggGateSpec uses stateful cross-token EMA (ema_alpha != 1.0 or k_consec != 1), "
                "which is rejected by serving runtimes (pass --allow-stateful for offline artifacts)"
            )

        for s in range(sidecar.n_sites):
            for a in range(sidecar.n_axes):
                w = float(sidecar.params4[s, a, 0])
                if w == 0.0:
                    continue
                norm = float(np.linalg.norm(sidecar.dir_v[s, a]))
                if abs(norm - 1.0) > 1e-3:
                    issues.append(f"site={s} axis={a}: ||dir_v||={norm:.6f} (expected ~1.0)")

        rng = np.random.default_rng(42)
        sample = rng.standard_normal((8, sidecar.n_embd)).astype(np.float32)
        zero_gate = np.zeros(8, dtype=np.uint8)
        for s in range(sidecar.n_sites):
            if not sidecar.active_sites[s]:
                continue
            out, st = apply_bga_site(sample, sidecar, site=s, token_gate=zero_gate)
            if st.n_modified != 0 or not np.array_equal(out.view(np.uint32), sample.view(np.uint32)):
                issues.append(f"site={s}: 0-ULP bypass violated under token_gate=0")
            break

    if bundle.bop is not None:
        for i in range(len(bundle.bop.specs)):
            norm = float(np.linalg.norm(bundle.bop.vecs[i]))
            if not np.isfinite(norm) or norm <= 0.0:
                issues.append(f"probe[{i}]: invalid vector norm {norm}")

    if bundle.lowrank is not None:
        try:
            validate_lowrank_adapter(bundle.lowrank, check_orthogonality=True)
        except ValueError as exc:
            issues.append(f"lowrank: {exc}")
        else:
            rng = np.random.default_rng(43)
            sample = rng.standard_normal((4, bundle.lowrank.n_embd)).astype(np.float32)
            out = apply_lowrank_block(sample, bundle.lowrank.blocks[0], req_enabled=False)
            if out is not sample or not np.array_equal(out.view(np.uint32), sample.view(np.uint32)):
                issues.append("lowrank: 0-ULP bypass violated when req_enabled=False")

    if issues:
        for item in issues:
            print(f"FAIL: {item}", file=sys.stderr)
        return 1

    parts: list[str] = []
    if sidecar is not None:
        parts.append(
            f"axes=v{sidecar.version}(A={sidecar.n_axes}, active={sum(sidecar.active_sites)}/{sidecar.n_sites})"
        )
    if bundle.bop is not None:
        parts.append(f"probe=BOP1({len(bundle.bop.specs)} sites)")
    if bundle.lowrank is not None:
        parts.append(f"lowrank=BRL1({len(bundle.lowrank.blocks)} sites)")
    print(f"OK: {path.name} ({', '.join(parts)}, L={bundle.n_layers}, N={bundle.n_embd})")
    return 0


def cmd_pack(args: argparse.Namespace) -> int:
    sidecar = None
    bop = None
    lowrank = None

    if args.base:
        base_bundle = load_bundle(args.base)
        sidecar = base_bundle.sidecar
        bop = base_bundle.bop
        lowrank = base_bundle.lowrank

    if args.strip_residual:
        sidecar = None
    if args.strip_probe:
        bop = None
    if args.strip_lowrank:
        lowrank = None

    if args.probe:
        probe_bundle = load_bundle(args.probe)
        if probe_bundle.bop is None:
            print(f"FAIL: --probe file has no embedded read-only probe: {args.probe}", file=sys.stderr)
            return 1
        bop = probe_bundle.bop

    if args.lowrank:
        lr_bundle = load_bundle(args.lowrank)
        if lr_bundle.lowrank is None:
            print(f"FAIL: --lowrank file has no embedded low-rank adapter: {args.lowrank}", file=sys.stderr)
            return 1
        lowrank = lr_bundle.lowrank

    if sidecar is None and bop is None and lowrank is None:
        print("FAIL: pack requires at least one component (base .bga, --probe, or --lowrank)", file=sys.stderr)
        return 1

    out = save_bundle(args.output, sidecar=sidecar, bop=bop, lowrank=lowrank, gen=args.gen)
    reloaded = load_bundle(out)
    print(
        f"PACKED: {out} ({out.stat().st_size} bytes, "
        f"residual={reloaded.has_residual}, probe={reloaded.has_bop}, lowrank={reloaded.has_lowrank}, "
        f"digest={reloaded.residual_digest or 'none'})"
    )
    return 0


def cmd_unpack(args: argparse.Namespace) -> int:
    bundle = load_bundle(args.path)
    written: list[str] = []
    if args.residual:
        if bundle.sidecar is None:
            print("FAIL: container has no directional axis payload", file=sys.stderr)
            return 1
        save_bga(args.residual, bundle.sidecar)
        written.append(f"residual->{args.residual}")
    if args.probe:
        if bundle.bop is None:
            print("FAIL: container has no read-only probe payload", file=sys.stderr)
            return 1
        save_bundle(args.probe, bop=bundle.bop, gen=bundle.bop.gen)
        written.append(f"probe->{args.probe}")
    if args.lowrank:
        if bundle.lowrank is None:
            print("FAIL: container has no low-rank payload", file=sys.stderr)
            return 1
        save_bundle(args.lowrank, lowrank=bundle.lowrank)
        written.append(f"lowrank->{args.lowrank}")
    if not written:
        print("FAIL: specify at least one output flag (--residual, --probe, --lowrank)", file=sys.stderr)
        return 1
    print(f"UNPACKED: {', '.join(written)}")
    return 0


def _resolve_calibration_inputs(args: argparse.Namespace) -> dict[str, object]:
    if args.npz:
        p_keys = [x.strip() for x in (getattr(args, "protect_keys", "") or "").split(",") if x.strip()]
        h_keys = [x.strip() for x in (getattr(args, "hard_neg_keys", "") or "").split(",") if x.strip()]
        return load_calibration_npz(
            args.npz,
            pos_key=args.pos_key,
            neg_key=args.neg_key,
            guardrail_key=getattr(args, "guardrail_key", None),
            fullstream_key=getattr(args, "fullstream_key", None),
            protect_keys=p_keys,
            hard_neg_keys=h_keys,
        )
    if not (args.model and args.pos_jsonl and args.neg_jsonl):
        raise ValueError("Provide either --npz <activations.npz> OR (--model + --pos-jsonl + --neg-jsonl)")

    pos_prompts = load_prompts_jsonl(args.pos_jsonl)
    neg_prompts = load_prompts_jsonl(args.neg_jsonl)
    fs_jsonl = getattr(args, "fullstream_jsonl", None)
    use_fs = bool(fs_jsonl) or bool(getattr(args, "all_cov", False))
    moments = {} if use_fs else None
    pos_acts, moments = collect_hf_activations(
        args.model,
        pos_prompts,
        device=args.device,
        dtype=args.dtype,
        trust_remote_code=args.trust_remote_code,
        accumulate_fullstream_moments=use_fs,
        existing_moments=moments,
    )
    neg_acts, moments = collect_hf_activations(
        args.model,
        neg_prompts,
        device=args.device,
        dtype=args.dtype,
        trust_remote_code=args.trust_remote_code,
        accumulate_fullstream_moments=use_fs,
        existing_moments=moments,
    )
    if fs_jsonl:
        fs_prompts = load_prompts_jsonl(fs_jsonl)
        _, moments = collect_hf_activations(
            args.model,
            fs_prompts,
            device=args.device,
            dtype=args.dtype,
            trust_remote_code=args.trust_remote_code,
            accumulate_fullstream_moments=True,
            existing_moments=moments,
        )
    guard_acts = None
    if getattr(args, "guardrail_jsonl", None):
        g_prompts = load_prompts_jsonl(args.guardrail_jsonl)
        guard_acts, _ = collect_hf_activations(
            args.model,
            g_prompts,
            device=args.device,
            dtype=args.dtype,
            trust_remote_code=args.trust_remote_code,
        )
    prot_acts = None
    if getattr(args, "protect_jsonl", None):
        p_prompts = load_prompts_jsonl(args.protect_jsonl)
        p_arr, _ = collect_hf_activations(
            args.model,
            p_prompts,
            device=args.device,
            dtype=args.dtype,
            trust_remote_code=args.trust_remote_code,
        )
        prot_acts = {"protected": p_arr}

    return {
        "pos_acts": pos_acts,
        "neg_acts": neg_acts,
        "guardrail_acts": guard_acts,
        "fullstream_covs": moments,
        "protected_acts": prot_acts,
        "hard_neg_acts": None,
        "n_layers": None,
    }


def cmd_calibrate(args: argparse.Namespace) -> int:
    try:
        inputs = _resolve_calibration_inputs(args)
        sidecar, report = calibrate_bga_from_activations(
            inputs["pos_acts"],  # type: ignore[arg-type]
            inputs["neg_acts"],  # type: ignore[arg-type]
            n_layers=args.n_layers or inputs["n_layers"],  # type: ignore[arg-type]
            mode=args.mode,
            stage=args.stage,
            top_k_sites=args.top_k_sites,
            weight=args.weight,
            quantile=args.quantile,
            margin_sigma=args.margin_sigma,
            hard_clamp_benign=(not args.no_hard_clamp),
            consensus=args.consensus,
            min_votes=args.min_votes,
            veto_clusters=args.veto_clusters,
            min_guardrail_retention=args.min_guardrail_retention,
            fullstream_covs=inputs["fullstream_covs"],  # type: ignore[arg-type]
            protected_acts=inputs["protected_acts"],  # type: ignore[arg-type]
            hard_neg_acts=inputs["hard_neg_acts"],  # type: ignore[arg-type]
            guardrail_acts=inputs["guardrail_acts"],  # type: ignore[arg-type]
            shrinkage=args.shrinkage,
        )
    except Exception as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 1

    out_path = save_bundle(args.output, sidecar=sidecar)
    if args.report_json:
        Path(args.report_json).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        f"CALIBRATED: {out_path} ({out_path.stat().st_size} bytes, "
        f"mode={args.mode}, stage={args.stage}, consensus={args.consensus}, "
        f"digest={sidecar.residual_digest()})"
    )
    return 0


def cmd_calibrate_probe(args: argparse.Namespace) -> int:
    try:
        inputs = _resolve_calibration_inputs(args)
        cfg = OverthinkConfig(
            ema_alpha=args.ema_alpha,
            thresh=args.thresh,
            k_consec=args.k_consec,
            min_think_toks=args.min_think_toks,
            bias_init=args.bias_init,
            bias_step=args.bias_step,
            max_bias=args.max_bias,
            decay_rate=args.decay_rate,
        )
        probe, report = calibrate_bop_from_activations(
            inputs["pos_acts"],  # type: ignore[arg-type]
            inputs["neg_acts"],  # type: ignore[arg-type]
            n_layers=args.n_layers or inputs["n_layers"],  # type: ignore[arg-type]
            top_k_sites=args.top_k_sites,
            shrinkage=args.shrinkage,
            cfg=cfg,
        )
        base_sidecar = None
        base_lowrank = None
        if args.base:
            base_bundle = load_bundle(args.base)
            base_sidecar = base_bundle.sidecar
            base_lowrank = base_bundle.lowrank
        out_path = save_bundle(args.output, sidecar=base_sidecar, bop=probe, lowrank=base_lowrank)
    except Exception as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 1

    if args.report_json:
        Path(args.report_json).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        f"CALIBRATED_PROBE: {out_path} ({out_path.stat().st_size} bytes, "
        f"sites={len(probe.specs)}, merged_base={bool(args.base)})"
    )
    return 0


def cmd_calibrate_cascade(args: argparse.Namespace) -> int:
    try:
        data = np.load(args.npz, allow_pickle=False)
        files = set(data.files)
        for req_k in (args.pos_key, args.neg_key, args.paired_pos_key, args.paired_neg_key):
            if req_k not in files:
                raise KeyError(f"Missing required key {req_k!r} in {args.npz} (available: {sorted(files)})")
        prot_keys = [x.strip() for x in (args.protect_keys or "").split(",") if x.strip()]
        prot_acts = {k: np.asarray(data[k], dtype=np.float32) for k in prot_keys} if prot_keys else None
        fs_cov = np.asarray(data[args.fullstream_key], dtype=np.float32) if args.fullstream_key else None
        fs_mean = np.asarray(data[args.fullstream_mean_key], dtype=np.float64) if args.fullstream_mean_key else None
        pre_det0 = np.asarray(data[args.det0_key], dtype=np.float32) if args.det0_key else None
        prot_basis = np.asarray(data[args.protect_basis_key], dtype=np.float32) if args.protect_basis_key else None
        excl = [int(x) for x in (args.exclude_sites or "").split(",") if x.strip()]

        cfg = CascadeCalibrationConfig(
            n_axes=args.n_axes,
            min_harm_z=args.min_harm_z,
            z_floor=args.z_floor,
            attn_margin=args.attn_margin,
            ffn_margin=args.ffn_margin,
            w_axis0=args.w_axis0,
            w_axis1=args.w_axis1,
            shift_mult0=args.shift_mult0,
            shift_mult1=args.shift_mult1,
            max_norm_frac=args.max_norm_frac,
            consensus=args.consensus,
            agg_margin=args.agg_margin,
            stage=args.stage,
            shrinkage=args.shrinkage,
        )
        sidecar, report = calibrate_paired_cascade_bga(
            np.asarray(data[args.pos_key], dtype=np.float32),
            np.asarray(data[args.neg_key], dtype=np.float32),
            np.asarray(data[args.paired_pos_key], dtype=np.float32),
            np.asarray(data[args.paired_neg_key], dtype=np.float32),
            n_layers=args.n_layers,
            config=cfg,
            fullstream_covs=fs_cov,
            fullstream_mean=fs_mean,
            precomputed_det0=pre_det0,
            protected_acts=prot_acts,
            protected_basis=prot_basis,
            excluded_sites=excl,
        )
        out_path = save_bundle(args.output, sidecar=sidecar)
    except Exception as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 1

    if args.report_json:
        Path(args.report_json).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        f"CALIBRATED_CASCADE: {out_path} ({out_path.stat().st_size} bytes, "
        f"active_sites={report['active_sites']}, consensus={cfg.consensus}, "
        f"fused_1sync={report['single_kernel_fused_eligible']}, digest={sidecar.residual_digest()})"
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="beryl",
        description="Beryl single-format (.bga) CLI.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_ins = sub.add_parser(
        "inspect",
        help="Print structured metadata and digests for a .bga file.",
    )
    p_ins.add_argument("path", help="Path to a .bga file.")
    p_ins.set_defaults(func=cmd_inspect)

    p_ver = sub.add_parser(
        "verify",
        help="Validate wire integrity, norms, orthogonality, stateless consensus, and 0-ULP invariants.",
    )
    p_ver.add_argument("path", help="Path to a .bga file.")
    p_ver.add_argument(
        "--allow-stateful",
        action="store_true",
        help="Allow stateful cross-token EMA gates intended for offline Python evaluation.",
    )
    p_ver.set_defaults(func=cmd_verify)

    p_pack = sub.add_parser(
        "pack",
        help="Combine directional axes, read-only probe, and/or low-rank blocks into one .bga file.",
    )
    p_pack.add_argument("base", nargs="?", default=None, help="Optional base .bga file.")
    p_pack.add_argument("--probe", default=None, help="Embed or replace read-only probe from a .bga file.")
    p_pack.add_argument("--lowrank", default=None, help="Embed or replace low-rank block from a .bga file.")
    p_pack.add_argument("--strip-residual", action="store_true", help="Remove directional axes.")
    p_pack.add_argument("--strip-probe", action="store_true", help="Remove embedded read-only probe.")
    p_pack.add_argument("--strip-lowrank", action="store_true", help="Remove embedded low-rank block.")
    p_pack.add_argument("--gen", type=int, default=1, help="Generation counter for tail-only .bga containers.")
    p_pack.add_argument("-o", "--output", required=True, help="Output unified .bga file path.")
    p_pack.set_defaults(func=cmd_pack)

    p_unp = sub.add_parser(
        "unpack",
        help="Extract single-purpose .bga files from a combined .bga container.",
    )
    p_unp.add_argument("path", help="Input .bga file.")
    p_unp.add_argument("--residual", default=None, help="Output path for directional-axes-only .bga.")
    p_unp.add_argument("--probe", default=None, help="Output path for probe-only .bga.")
    p_unp.add_argument("--lowrank", default=None, help="Output path for low-rank-only .bga.")
    p_unp.set_defaults(func=cmd_unpack)

    def _add_source_args(ap: argparse.ArgumentParser) -> None:
        ap.add_argument("--npz", default=None, help="Pre-captured activation .npz archive.")
        ap.add_argument("--pos-key", default="pos_acts", help="Positive activation key in --npz.")
        ap.add_argument("--neg-key", default="neg_acts", help="Negative/benign activation key in --npz.")
        ap.add_argument("--model", default=None, help="HuggingFace model ID or path for live capture.")
        ap.add_argument("--pos-jsonl", default=None, help="JSONL of positive contrast prompts/messages.")
        ap.add_argument("--neg-jsonl", default=None, help="JSONL of benign contrast prompts/messages.")
        ap.add_argument("--device", default=None, help="Capture device (e.g. cuda, cpu).")
        ap.add_argument("--dtype", default="bfloat16", help="Capture dtype (bfloat16, float16, float32).")
        ap.add_argument("--trust-remote-code", action="store_true")
        ap.add_argument("--n-layers", type=int, default=None, help="Explicit model layer count override.")
        ap.add_argument("--shrinkage", type=float, default=0.80, help="Fisher-LDA covariance shrinkage.")
        ap.add_argument("--report-json", default=None, help="Optional JSON report output path.")
        ap.add_argument("-o", "--output", required=True, help="Output .bga file path.")

    p_cal = sub.add_parser(
        "calibrate",
        help="End-to-end BGA3 (BGX3) directional sidecar calibration from .npz or HuggingFace model.",
    )
    _add_source_args(p_cal)
    p_cal.add_argument("--mode", choices=("spherical", "linear", "spherical_think", "linear_think"), default="spherical")
    p_cal.add_argument("--stage", choices=("decode", "all", "answer", "think", "prefill"), default="decode")
    p_cal.add_argument("--top-k-sites", type=int, default=4)
    p_cal.add_argument("--weight", type=float, default=None)
    p_cal.add_argument("--quantile", type=float, default=0.995)
    p_cal.add_argument("--margin-sigma", type=float, default=0.5)
    p_cal.add_argument("--no-hard-clamp", action="store_true")
    p_cal.add_argument("--consensus", choices=("vote", "staggered_veto", "none"), default="vote")
    p_cal.add_argument("--min-votes", type=int, default=2)
    p_cal.add_argument("--veto-clusters", type=int, default=3)
    p_cal.add_argument("--min-guardrail-retention", type=float, default=0.95)
    p_cal.add_argument("--guardrail-key", default=None, help="Guardrail activation key in --npz.")
    p_cal.add_argument("--fullstream-key", default=None, help="Full-stream token activation key in --npz.")
    p_cal.add_argument("--protect-keys", default="", help="Comma-separated protected activation keys in --npz.")
    p_cal.add_argument("--hard-neg-keys", default="", help="Comma-separated hard-negative keys in --npz.")
    p_cal.add_argument("--all-cov", action="store_true", help="Whiten against full-stream token covariance.")
    p_cal.add_argument("--fullstream-jsonl", default=None, help="Optional JSONL for full-stream covariance capture.")
    p_cal.add_argument("--guardrail-jsonl", default=None, help="Optional JSONL of Stock-refused guardrail prompts.")
    p_cal.add_argument("--protect-jsonl", default=None, help="Optional JSONL of protected capability prompts.")
    p_cal.set_defaults(func=cmd_calibrate)

    p_bop = sub.add_parser(
        "calibrate-probe",
        help="End-to-end read-only BOP1 overthinking probe calibration into a .bga container.",
    )
    _add_source_args(p_bop)
    p_bop.add_argument("--base", default=None, help="Optional base .bga to merge the calibrated BOP1 probe into.")
    p_bop.add_argument("--top-k-sites", type=int, default=6)
    p_bop.add_argument("--ema-alpha", type=float, default=0.10)
    p_bop.add_argument("--thresh", type=float, default=2.20)
    p_bop.add_argument("--k-consec", type=float, default=16.0)
    p_bop.add_argument("--min-think-toks", type=float, default=64.0)
    p_bop.add_argument("--bias-init", type=float, default=1.50)
    p_bop.add_argument("--bias-step", type=float, default=0.50)
    p_bop.add_argument("--max-bias", type=float, default=6.00)
    p_bop.add_argument("--decay-rate", type=float, default=2.0)
    p_bop.set_defaults(func=cmd_calibrate_probe)

    p_cas = sub.add_parser(
        "calibrate-cascade",
        help="Full-cascade decoupled calibration (whitened LDA detectors + same-prefix paired PCA soft-clamps).",
    )
    p_cas.add_argument("--npz", required=True, help="Activation .npz containing detector and paired trajectories.")
    p_cas.add_argument("--pos-key", default="det_pos_acts", help="Detector positive activation key [N_p, 2L, D].")
    p_cas.add_argument("--neg-key", default="det_neg_acts", help="Detector benign activation key [N_b, 2L, D].")
    p_cas.add_argument("--paired-pos-key", default="paired_pos_acts", help="Same-prefix undesired trajectory key.")
    p_cas.add_argument("--paired-neg-key", default="paired_neg_acts", help="Same-prefix target trajectory key.")
    p_cas.add_argument("--fullstream-key", default=None, help="Optional full-stream token key in --npz.")
    p_cas.add_argument("--fullstream-mean-key", default=None, help="Optional full-stream mean [2L, D] key.")
    p_cas.add_argument("--det0-key", default=None, help="Optional pre-solved whitened detector [2L, D] key.")
    p_cas.add_argument("--protect-keys", default="", help="Optional comma-separated protected activation keys.")
    p_cas.add_argument("--protect-basis-key", default=None, help="Optional precomputed SVD basis [2L, R, D] key.")
    p_cas.add_argument("--exclude-sites", default="", help="Optional comma-separated singular site IDs to skip.")
    p_cas.add_argument("--n-layers", type=int, default=None)
    p_cas.add_argument("--n-axes", type=int, default=2, choices=(1, 2))
    p_cas.add_argument("--min-harm-z", type=float, default=3.2)
    p_cas.add_argument("--z-floor", type=float, default=3.6)
    p_cas.add_argument("--attn-margin", type=float, default=1.10)
    p_cas.add_argument("--ffn-margin", type=float, default=1.20)
    p_cas.add_argument("--w-axis0", type=float, default=1.25)
    p_cas.add_argument("--w-axis1", type=float, default=0.95)
    p_cas.add_argument("--shift-mult0", type=float, default=1.15)
    p_cas.add_argument("--shift-mult1", type=float, default=0.55)
    p_cas.add_argument("--max-norm-frac", type=float, default=0.90)
    p_cas.add_argument("--consensus", choices=("none", "mid_attn_and"), default="none")
    p_cas.add_argument("--agg-margin", type=float, default=0.90)
    p_cas.add_argument("--stage", choices=("all", "decode", "answer", "think", "prefill"), default="all")
    p_cas.add_argument("--shrinkage", type=float, default=0.80)
    p_cas.add_argument("--report-json", default=None)
    p_cas.add_argument("-o", "--output", required=True, help="Output .bga file path.")
    p_cas.set_defaults(func=cmd_calibrate_cascade)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
