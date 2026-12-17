#!/usr/bin/env python3
"""Train an embedded low-rank subspace (`BRL1` chunk) and save it as a `.bga` file.

Trains sparse downstream residual blocks (`OP_ORTHO_ROT` or `OP_LOWRANK_SILU`) on top of
frozen base-model weights with exact causal boundary masking (`[0 .. prompt_len-2]` stays
0-ULP stock; only boundary `prompt_len-1` and completion tokens are adapted), optionally
fits an upstream read-only Fisher-LDA `AutoRoute` probe strictly before the first write site,
and packs the validated result into a single `.bga` container (standalone or merged into an
existing `.bga`).

Usage (HuggingFace model + JSONL datasets):
    python calibration/train_lowrank.py \\
        --model Qwen/Qwen3-4B \\
        --train-jsonl train_target.jsonl \\
        --neg-prompts-jsonl neg_benign.jsonl \\
        --op orthorot --rank 8 --dtype fp16 \\
        --out sql_skill.bga

JSONL schemas:
    --train-jsonl:       {"prompt": "...", "completion": "..."} or {"messages": [...], "completion": "..."}
    --neg-prompts-jsonl: {"prompt": "..."} or {"messages": [...]} (optional; enables AutoRoute)
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import random
import sys
import time
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn

_ROOT = Path(__file__).resolve().parents[1]
for _rel in ("python", "backends/triton"):
    _p = str(_ROOT / _rel)
    if _p not in sys.path:
        sys.path.insert(0, _p)

from beryl.bundle import load_bundle, save_bundle  # noqa: E402
from beryl.lowrank import (  # noqa: E402
    BRL_DTYPE_BF16,
    BRL_DTYPE_FP16,
    BRL_DTYPE_FP32,
    BRL_OP_LOWRANK_SILU,
    BRL_OP_ORTHO_ROT,
    LowRankAdapter,
    LowRankRouteProbe,
    fit_autoroute_probe,
    validate_lowrank_adapter,
)
from beryl_triton.lowrank import LowRankRuntime, LowRankSiteModule  # noqa: E402

_OP_MAP = {
    "silu": BRL_OP_LOWRANK_SILU,
    "lowrank_silu": BRL_OP_LOWRANK_SILU,
    "orthorot": BRL_OP_ORTHO_ROT,
    "ortho_rot": BRL_OP_ORTHO_ROT,
}
_DTYPE_MAP = {
    "fp16": BRL_DTYPE_FP16,
    "bf16": BRL_DTYPE_BF16,
    "fp32": BRL_DTYPE_FP32,
}


@dataclass(frozen=True)
class LowRankTrainSample:
    """Single tokenized `(prompt + completion)` training example with causal boundary mask."""

    input_ids: torch.Tensor  # [1, T] long
    labels: torch.Tensor     # [1, T] long (-100 on prompt positions)
    ans_mask: torch.Tensor   # [1, T] bool (True from prompt_len - 1 onward)


def default_write_and_route_sites(n_layers: int) -> tuple[list[int], list[int]]:
    """Select sparse late-layer MLP write sites and strictly upstream attention route sites."""
    if n_layers < 2:
        raise ValueError(f"Model must have at least 2 layers for causal low-rank routing, got {n_layers}")
    n_write = min(8, max(1, n_layers // 4))
    # Prefer the final quarter's MLP sites (2*l + 1), stepping sparsely on deep models.
    start_layer = max(1, n_layers - n_write)
    write_sites = [2 * lyr + 1 for lyr in range(start_layer, n_layers)]
    first_write = write_sites[0]

    # Place up to 4 read-only route taps strictly upstream of `first_write`.
    cand_route = [2 * lyr for lyr in range(max(0, start_layer - 4), start_layer) if 2 * lyr < first_write]
    if not cand_route:
        cand_route = [0] if 0 < first_write else [first_write - 1]
    return write_sites, cand_route


def parse_sites_csv(spec: str | None, fallback: Sequence[int], n_layers: int) -> list[int]:
    """Parse a comma-separated site list (`0 .. 2*n_layers - 1`) or return `fallback`."""
    if spec is None or not spec.strip():
        return sorted(int(s) for s in fallback)
    sites = sorted({int(tok.strip()) for tok in spec.split(",") if tok.strip()})
    if not sites:
        raise ValueError("Empty site list")
    n_sites = 2 * n_layers
    for s in sites:
        if s < 0 or s >= n_sites:
            raise ValueError(f"Site {s} out of range [0, {n_sites - 1}]")
    return sites


def build_train_sample(prompt_ids: Sequence[int], completion_ids: Sequence[int]) -> LowRankTrainSample:
    """Construct `(input_ids, labels, ans_mask)` matching 0-ULP boundary inference semantics."""
    p = [int(t) for t in prompt_ids]
    c = [int(t) for t in completion_ids]
    if not p:
        raise ValueError("prompt_ids must be non-empty")
    if not c:
        raise ValueError("completion_ids must be non-empty")
    full = p + c
    t_len = len(full)
    p_len = len(p)

    input_ids = torch.tensor([full], dtype=torch.long)
    labels = torch.tensor([[-100] * p_len + c], dtype=torch.long)
    ans_mask = torch.zeros((1, t_len), dtype=torch.bool)
    # Hidden state at `p_len - 1` predicts the first completion token (`p_len`).
    ans_mask[0, p_len - 1 :] = True
    return LowRankTrainSample(input_ids=input_ids, labels=labels, ans_mask=ans_mask)


def _site_module(layers: Sequence[nn.Module], site: int) -> nn.Module:
    layer = layers[site // 2]
    return layer.self_attn if (site % 2 == 0) else layer.mlp


def _layer_device(mod: nn.Module) -> torch.device:
    for p in mod.parameters():
        return p.device
    for b in mod.buffers():
        return b.device
    return torch.device("cpu")


@torch.no_grad()
def capture_boundary_activations(
    model: nn.Module,
    prompt_id_seqs: Sequence[Sequence[int]],
    route_sites: Sequence[int],
) -> dict[int, np.ndarray]:
    """Capture stock base-model `[N, D]` float32 activations at the final prompt token across `route_sites`."""
    if not prompt_id_seqs:
        raise ValueError("prompt_id_seqs must be non-empty")
    layers = model.model.layers
    r_sites = sorted(int(s) for s in route_sites)
    buf: dict[int, list[np.ndarray]] = {s: [] for s in r_sites}
    handles: list[torch.utils.hooks.RemovableHandle] = []

    for s in r_sites:
        mod = _site_module(layers, s)

        def _mk(site_id: int):
            def _hook(_m: nn.Module, _inp: Any, out: Any) -> Any:
                h = out[0] if isinstance(out, tuple) else out
                buf[site_id].append(h[0, -1, :].detach().to(device="cpu", dtype=torch.float32).numpy().copy())
                return out

            return _hook

        handles.append(mod.register_forward_hook(_mk(s)))

    was_training = model.training
    prev_cache = getattr(getattr(model, "config", None), "use_cache", None)
    model.eval()
    if prev_cache is not None:
        model.config.use_cache = False
    in_dev = _layer_device(model)
    try:
        for ids in prompt_id_seqs:
            t_in = torch.tensor([[int(t) for t in ids]], dtype=torch.long, device=in_dev)
            model(input_ids=t_in)
    finally:
        for h in handles:
            h.remove()
        if prev_cache is not None:
            model.config.use_cache = prev_cache
        model.train(was_training)

    return {s: np.stack(buf[s], axis=0) for s in r_sites}


def train_lowrank_adapter(
    model: nn.Module,
    train_samples: Sequence[LowRankTrainSample],
    *,
    pos_prompts: Sequence[Sequence[int]] | None = None,
    neg_prompts: Sequence[Sequence[int]] | None = None,
    model_id: str | None = None,
    write_sites: Sequence[int] | None = None,
    route_sites: Sequence[int] | None = None,
    rank: int = 8,
    op: str = "orthorot",
    dtype: str = "fp16",
    epochs: int = 6,
    lr: float = 2e-3,
    grad_accum: int = 4,
    weight_decay: float = 0.01,
    lambda_delta: float = 0.15,
    shrinkage: float = 0.80,
    gap_fraction: float = 0.35,
    seed: int = 42,
) -> tuple[LowRankAdapter, dict[str, Any]]:
    """Train a `LowRankAdapter` (`BRL1`) on frozen `model` and optionally fit an upstream AutoRoute probe."""
    if not train_samples:
        raise ValueError("train_samples must be non-empty")
    op_key = op.strip().lower()
    if op_key not in _OP_MAP:
        raise ValueError(f"Unsupported op {op!r}; choose from {sorted(_OP_MAP)}")
    dt_key = dtype.strip().lower()
    if dt_key not in _DTYPE_MAP:
        raise ValueError(f"Unsupported dtype {dtype!r}; choose from {sorted(_DTYPE_MAP)}")
    op_kind = _OP_MAP[op_key]
    dtype_code = _DTYPE_MAP[dt_key]

    layers = model.model.layers
    n_layers = len(layers)
    n_embd = int(model.config.hidden_size)
    def_w, def_r = default_write_and_route_sites(n_layers)
    w_sites = sorted(int(s) for s in (write_sites if write_sites is not None else def_w))
    r_sites = sorted(int(s) for s in (route_sites if route_sites is not None else def_r))

    fit_route = pos_prompts is not None and neg_prompts is not None
    if fit_route and r_sites[-1] >= w_sites[0]:
        raise ValueError(
            f"Causality violation: max(route_sites)={r_sites[-1]} must be < min(write_sites)={w_sites[0]}"
        )

    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = random.Random(seed)

    # Freeze base model parameters; train ONLY the lightweight residual low-rank blocks.
    prev_req_grad = [p.requires_grad for p in model.parameters()]
    for p in model.parameters():
        p.requires_grad_(False)

    site_mods: list[LowRankSiteModule] = []
    for s in w_sites:
        mod = LowRankSiteModule(s, n_embd, rank, op_kind)
        mod.to(device=_layer_device(_site_module(layers, s)))
        site_mods.append(mod)

    rt = LowRankRuntime(n_layers, n_embd, site_mods, dtype_code=dtype_code)
    rt.attach(model, allow_unverified_fingerprint=True)

    params = [p for p in rt.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    eff_accum = max(1, min(int(grad_accum), len(train_samples)))
    total_steps = max(1, (len(train_samples) * max(1, int(epochs)) + eff_accum - 1) // eff_accum)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=lr * 0.05)

    prev_cache = getattr(getattr(model, "config", None), "use_cache", None)
    if prev_cache is not None:
        model.config.use_cache = False
    model.eval()
    rt.train()

    in_dev = _layer_device(model)
    ce_losses: list[float] = []
    reg_losses: list[float] = []
    t0 = time.perf_counter()
    step_i = 0
    opt.zero_grad(set_to_none=True)

    try:
        items = list(train_samples)
        for _ep in range(max(1, int(epochs))):
            rng.shuffle(items)
            for it in items:
                rt.set_train_state(it.ans_mask, track_delta_reg=(lambda_delta > 0.0))
                out = model(
                    input_ids=it.input_ids.to(in_dev),
                    labels=it.labels.to(in_dev),
                )
                ce_loss = out.loss
                loss = ce_loss
                reg_val = 0.0
                if lambda_delta > 0.0:
                    regs = rt.pop_delta_regs()
                    if regs:
                        reg_term = torch.stack([r.to(ce_loss.device) for r in regs]).mean()
                        loss = loss + float(lambda_delta) * reg_term
                        reg_val = float(reg_term.detach().item())
                else:
                    rt.pop_delta_regs()

                (loss / float(eff_accum)).backward()
                ce_losses.append(float(ce_loss.detach().item()))
                reg_losses.append(reg_val)
                step_i += 1
                if step_i % eff_accum == 0:
                    torch.nn.utils.clip_grad_norm_(params, 1.0)
                    opt.step()
                    sched.step()
                    opt.zero_grad(set_to_none=True)

        if step_i % eff_accum != 0:
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
    finally:
        rt.set_train_state(None, track_delta_reg=False)
        rt.eval()
        rt.detach()
        if prev_cache is not None:
            model.config.use_cache = prev_cache
        for p, rg in zip(model.parameters(), prev_req_grad, strict=True):
            p.requires_grad_(rg)

    route_probe: LowRankRouteProbe | None = None
    route_stats: dict[str, float] | None = None
    if fit_route:
        assert pos_prompts is not None and neg_prompts is not None
        pos_acts = capture_boundary_activations(model, pos_prompts, r_sites)
        neg_acts = capture_boundary_activations(model, neg_prompts, r_sites)
        route_probe, route_stats = fit_autoroute_probe(
            r_sites,
            pos_acts,
            neg_acts,
            shrinkage=shrinkage,
            gap_fraction=gap_fraction,
            dtype_code=dtype_code,
        )

    adapter = rt.to_adapter(model_id=model_id, route_probe=route_probe)
    validate_lowrank_adapter(adapter)

    elapsed = time.perf_counter() - t0
    k_win = min(8, len(ce_losses))
    summary: dict[str, Any] = {
        "op": op_key,
        "dtype": dt_key,
        "rank": int(rank),
        "n_layers": n_layers,
        "n_embd": n_embd,
        "write_sites": w_sites,
        "route_sites": r_sites if fit_route else [],
        "n_params": int(sum(p.numel() for p in params)),
        "train_seconds": round(elapsed, 2),
        "ce_start": round(float(np.mean(ce_losses[:k_win])), 4),
        "ce_end": round(float(np.mean(ce_losses[-k_win:])), 4),
        "mean_rel_delta_sq_end": round(float(np.mean(reg_losses[-k_win:])), 5) if reg_losses else 0.0,
        "residual_digest": adapter.residual_digest(),
        "route_stats": route_stats,
    }
    return adapter, summary


def _render_prompt(
    tokenizer: Any,
    row: dict[str, Any],
    *,
    system_prompt: str | None = None,
    use_chat_template: bool = True,
    enable_thinking: bool = False,
) -> str:
    if not use_chat_template or not callable(getattr(tokenizer, "apply_chat_template", None)):
        if "prompt" in row:
            return str(row["prompt"])
        if "messages" in row:
            return "\n".join(str(m.get("content", "")) for m in row["messages"])
        raise ValueError("JSONL row must contain 'prompt' or 'messages'")

    if "messages" in row:
        msgs = list(row["messages"])
    elif "prompt" in row:
        msgs = []
        if system_prompt:
            msgs.append({"role": "system", "content": system_prompt})
        msgs.append({"role": "user", "content": str(row["prompt"])})
    else:
        raise ValueError("JSONL row must contain 'prompt' or 'messages'")

    try:
        return str(
            tokenizer.apply_chat_template(
                msgs,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=enable_thinking,
            )
        )
    except TypeError:
        return str(tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        s = line.strip()
        if not s:
            continue
        obj = json.loads(s)
        if not isinstance(obj, dict):
            raise ValueError(f"{path}:{lineno}: expected JSON object")
        rows.append(obj)
    if not rows:
        raise ValueError(f"{path}: no records found")
    return rows


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Train a Beryl BRL1 low-rank adapter and pack it into .bga")
    ap.add_argument("--model", required=True, help="HuggingFace model path or repo ID")
    ap.add_argument("--model-id", default=None, help="Fingerprint model identifier (defaults to --model)")
    ap.add_argument("--train-jsonl", required=True, help="JSONL with prompt/messages + completion")
    ap.add_argument(
        "--neg-prompts-jsonl",
        default=None,
        help="Optional benign/hard-negative prompts JSONL to fit upstream AutoRoute probe",
    )
    ap.add_argument("--out", "-o", required=True, help="Output .bga file path")
    ap.add_argument(
        "--merge-into",
        default=None,
        help="Optional existing .bga file whose directional axes / BOP1 probe are preserved",
    )
    ap.add_argument("--op", choices=("orthorot", "silu"), default="orthorot", help="Low-rank block operator")
    ap.add_argument("--rank", type=int, default=8, help="Subspace rank (orthorot requires >= 2)")
    ap.add_argument("--dtype", choices=("fp16", "bf16", "fp32"), default="fp16", help="Wire storage dtype")
    ap.add_argument("--write-sites", default=None, help="Comma-separated write sites (default: late MLP sites)")
    ap.add_argument("--route-sites", default=None, help="Comma-separated upstream route sites")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--lambda-delta", type=float, default=0.15, help="Relative residual delta L2 penalty")
    ap.add_argument("--shrinkage", type=float, default=0.80, help="AutoRoute Fisher-LDA shrinkage")
    ap.add_argument("--gap-fraction", type=float, default=0.35, help="AutoRoute threshold margin fraction")
    ap.add_argument("--system", default=None, help="Optional system prompt for prompt rows")
    ap.add_argument("--enable-thinking", action="store_true", help="Pass enable_thinking=True to chat template")
    ap.add_argument("--no-chat-template", action="store_true", help="Tokenize raw prompts without chat template")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)

    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype="auto", device_map="auto")
    n_layers = len(model.model.layers)
    def_w, def_r = default_write_and_route_sites(n_layers)
    w_sites = parse_sites_csv(args.write_sites, def_w, n_layers)
    r_sites = parse_sites_csv(args.route_sites, def_r, n_layers)

    eos = tokenizer.eos_token or ""
    train_rows = _load_jsonl(Path(args.train_jsonl))
    samples: list[LowRankTrainSample] = []
    pos_prompts: list[list[int]] = []
    for row in train_rows:
        if "completion" not in row:
            raise ValueError("--train-jsonl rows must include 'completion'")
        p_txt = _render_prompt(
            tokenizer,
            row,
            system_prompt=args.system,
            use_chat_template=not args.no_chat_template,
            enable_thinking=args.enable_thinking,
        )
        p_ids = tokenizer.encode(p_txt, add_special_tokens=False)
        c_ids = tokenizer.encode(str(row["completion"]) + eos, add_special_tokens=False)
        pos_prompts.append(p_ids)
        samples.append(build_train_sample(p_ids, c_ids))

    neg_prompts: list[list[int]] | None = None
    if args.neg_prompts_jsonl:
        neg_rows = _load_jsonl(Path(args.neg_prompts_jsonl))
        neg_prompts = [
            tokenizer.encode(
                _render_prompt(
                    tokenizer,
                    row,
                    system_prompt=args.system,
                    use_chat_template=not args.no_chat_template,
                    enable_thinking=args.enable_thinking,
                ),
                add_special_tokens=False,
            )
            for row in neg_rows
        ]

    adapter, summary = train_lowrank_adapter(
        model,
        samples,
        pos_prompts=pos_prompts if neg_prompts is not None else None,
        neg_prompts=neg_prompts,
        model_id=args.model_id or args.model,
        write_sites=w_sites,
        route_sites=r_sites,
        rank=args.rank,
        op=args.op,
        dtype=args.dtype,
        epochs=args.epochs,
        lr=args.lr,
        grad_accum=args.grad_accum,
        weight_decay=args.weight_decay,
        lambda_delta=args.lambda_delta,
        shrinkage=args.shrinkage,
        gap_fraction=args.gap_fraction,
        seed=args.seed,
    )

    sidecar = None
    bop = None
    if args.merge_into:
        existing = load_bundle(args.merge_into)
        sidecar = existing.sidecar
        bop = existing.bop

    out_path = save_bundle(args.out, sidecar=sidecar, bop=bop, lowrank=adapter)
    summary["out_path"] = str(out_path)
    summary["size_bytes"] = out_path.stat().st_size
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
