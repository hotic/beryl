"""Engine-agnostic calibration utilities: streaming Fisher-LDA, orthogonalization, and FPR thresholding."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Mapping, Sequence

import numpy as np


@dataclass
class ProtectedAxisResult:
    """Result of fitting a capability-shielded, hard-negative-disentangled BGA axis."""

    det_vec: np.ndarray
    dir_vec: np.ndarray
    cohen_d: float
    retention: float
    protected_rank: int
    max_protected_cos: float
    hard_neg_aurocs: dict[str, float]


@dataclass
class StreamingMoments:
    """Numerically stable streaming mean and covariance accumulator in FP64."""

    dim: int
    count: int = 0
    mean: np.ndarray | None = None
    m2: np.ndarray | None = None

    def __post_init__(self) -> None:
        if self.dim <= 0:
            raise ValueError(f"dim must be > 0, got {self.dim}")
        if self.mean is None:
            self.mean = np.zeros(self.dim, dtype=np.float64)
        if self.m2 is None:
            self.m2 = np.zeros((self.dim, self.dim), dtype=np.float64)

    def update(self, batch: np.ndarray) -> None:
        """Incorporate a batch of activations of shape ``[B, D]`` using Chan's parallel formula."""
        x = np.asarray(batch, dtype=np.float64)
        if x.ndim == 1:
            x = x[None, :]
        if x.ndim != 2 or x.shape[1] != self.dim:
            raise ValueError(f"Expected shape [B, {self.dim}], got {x.shape}")
        b = int(x.shape[0])
        if b == 0:
            return

        b_mean = x.mean(axis=0)
        xc = x - b_mean
        b_m2 = xc.T @ xc

        assert self.mean is not None and self.m2 is not None
        if self.count == 0:
            self.count = b
            self.mean = b_mean
            self.m2 = b_m2
            return

        total = self.count + b
        delta = b_mean - self.mean
        self.mean = self.mean + delta * (b / total)
        self.m2 = self.m2 + b_m2 + np.outer(delta, delta) * (self.count * b / total)
        self.count = total

    def covariance(self) -> np.ndarray:
        """Return unbiased sample covariance matrix of shape ``[D, D]``."""
        assert self.m2 is not None
        if self.count < 2:
            return np.zeros((self.dim, self.dim), dtype=np.float64)
        return self.m2 / float(self.count - 1)


def fit_fisher_lda(
    pos: StreamingMoments,
    neg: StreamingMoments,
    shrinkage: float = 0.80,
    eps: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Fit a shrunk within-class Fisher-LDA detector and unit mean-difference direction.

    Args:
        pos: Moments of target-behavior activations (trigger class).
        neg: Moments of benign / background activations (bypass class).
        shrinkage: Ledoit-Wolf style diagonal shrinkage weight in ``[0, 1]``.
            Higher values regularize small-sample high-dimensional covariance matrices.
        eps: Diagonal floor preventing singular inversions.

    Returns:
        ``(det_vec, dir_vec, cohen_d)`` where both vectors are unit-normalized ``float32``
        oriented so ``dot(pos_mean - neg_mean, v) > 0``.
    """
    if pos.dim != neg.dim:
        raise ValueError(f"Dimension mismatch: {pos.dim} vs {neg.dim}")
    if pos.count < 2 or neg.count < 2:
        raise ValueError("Both positive and negative pools require at least 2 samples")
    if not (0.0 <= shrinkage <= 1.0):
        raise ValueError(f"shrinkage must be in [0, 1], got {shrinkage}")

    assert pos.mean is not None and neg.mean is not None
    diff = pos.mean - neg.mean
    diff_norm = float(np.linalg.norm(diff))
    if diff_norm <= eps:
        zeros = np.zeros(pos.dim, dtype=np.float32)
        return zeros, zeros, 0.0

    dir_vec = (diff / diff_norm).astype(np.float32)

    cov_w = 0.5 * (pos.covariance() + neg.covariance())
    avg_var = float(np.trace(cov_w)) / float(pos.dim)
    reg_cov = (1.0 - shrinkage) * cov_w + (shrinkage * max(avg_var, eps) + eps) * np.eye(
        pos.dim, dtype=np.float64
    )

    det_raw = np.linalg.solve(reg_cov, diff)
    if float(np.dot(det_raw, diff)) < 0.0:
        det_raw = -det_raw
    det_norm = float(np.linalg.norm(det_raw))
    det_vec = (det_raw / max(det_norm, eps)).astype(np.float32)

    # Pooled Cohen's d along the detector projection axis.
    w64 = det_vec.astype(np.float64)
    pooled_var = max(float(w64 @ cov_w @ w64), eps)
    cohen_d = float(np.dot(w64, diff)) / math.sqrt(pooled_var)
    return det_vec, dir_vec, cohen_d


def fit_fisher_lda_arrays(
    pos_x: np.ndarray,
    neg_x: np.ndarray,
    shrinkage: float = 0.80,
    eps: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Exact small-sample Fisher-LDA solver using the Woodbury matrix identity.

    Mathematically identical to :func:`fit_fisher_lda` (within FP64 rounding),
    but runs in ``O((n_pos + n_neg)^2 * D)`` instead of ``O(D^3)`` when the sample
    count is smaller than hidden dimension ``D`` (>10,000x faster at ``D=5120``).
    """
    xp = np.asarray(pos_x, dtype=np.float64)
    xn = np.asarray(neg_x, dtype=np.float64)
    if xp.ndim != 2 or xn.ndim != 2 or xp.shape[1] != xn.shape[1]:
        raise ValueError(f"Expected 2D arrays with matching dim, got {xp.shape} and {xn.shape}")
    n_p, dim = xp.shape
    n_n = xn.shape[0]
    if n_p < 2 or n_n < 2:
        raise ValueError("Both positive and negative pools require at least 2 samples")
    if not (0.0 <= shrinkage <= 1.0):
        raise ValueError(f"shrinkage must be in [0, 1], got {shrinkage}")

    if n_p + n_n >= dim:
        mp, mn = StreamingMoments(dim), StreamingMoments(dim)
        mp.update(xp)
        mn.update(xn)
        return fit_fisher_lda(mp, mn, shrinkage=shrinkage, eps=eps)

    mu_p = xp.mean(axis=0)
    mu_n = xn.mean(axis=0)
    diff = mu_p - mu_n
    diff_norm = float(np.linalg.norm(diff))
    if diff_norm <= eps:
        zeros = np.zeros(dim, dtype=np.float32)
        return zeros, zeros, 0.0
    dir_vec = (diff / diff_norm).astype(np.float32)

    # Represent cov_w = 0.5 * (cov_p + cov_n) = Z^T Z with Z shape [n_p + n_n, dim].
    zp = (xp - mu_p) / math.sqrt(2.0 * (n_p - 1))
    zn = (xn - mu_n) / math.sqrt(2.0 * (n_n - 1))
    z = np.vstack([zp, zn])
    avg_var = float(np.sum(z * z)) / float(dim)

    alpha = shrinkage * max(avg_var, eps) + eps
    beta = 1.0 - shrinkage
    if beta <= 1e-12:
        det_raw = diff / alpha
    else:
        # (alpha * I + beta * Z^T Z)^{-1} diff = (1/alpha) * (diff - Z^T ((alpha/beta)*I + Z Z^T)^{-1} (Z diff))
        gram = z @ z.T
        gram[np.diag_indices_from(gram)] += alpha / beta
        rhs = z @ diff
        sol = np.linalg.solve(gram, rhs)
        det_raw = (diff - z.T @ sol) / alpha

    if float(np.dot(det_raw, diff)) < 0.0:
        det_raw = -det_raw
    det_norm = float(np.linalg.norm(det_raw))
    det_vec = (det_raw / max(det_norm, eps)).astype(np.float32)

    w64 = det_vec.astype(np.float64)
    zw = z @ w64
    pooled_var = max(float(np.dot(zw, zw)), eps)
    cohen_d = float(np.dot(w64, diff)) / math.sqrt(pooled_var)
    return det_vec, dir_vec, cohen_d


def orthogonalize_axes(
    dir_matrix: np.ndarray,
    priority: Sequence[int] | None = None,
    eps: float = 1e-6,
) -> np.ndarray:
    """Orthogonalize multi-axis steering directions per site via modified Gram-Schmidt.

    Args:
        dir_matrix: Array of shape ``[A, N]`` or ``[S, A, N]``.
        priority: Optional ordering of axis indices (highest priority kept untouched).
        eps: Norm threshold below which collapsed residual directions are zeroed.

    Returns:
        Float32 array of the same shape where active axes at each site are mutually orthogonal
        and unit-normalized.
    """
    arr = np.asarray(dir_matrix, dtype=np.float64)
    if arr.ndim == 2:
        return _gram_schmidt_2d(arr, priority=priority, eps=eps).astype(np.float32)
    if arr.ndim == 3:
        out = np.zeros_like(arr, dtype=np.float32)
        for s in range(arr.shape[0]):
            out[s] = _gram_schmidt_2d(arr[s], priority=priority, eps=eps).astype(np.float32)
        return out
    raise ValueError(f"Expected 2D [A, N] or 3D [S, A, N] array, got shape {arr.shape}")


def _gram_schmidt_2d(mat: np.ndarray, priority: Sequence[int] | None, eps: float) -> np.ndarray:
    n_axes = mat.shape[0]
    order = list(range(n_axes)) if priority is None else list(priority)
    if sorted(order) != list(range(n_axes)):
        raise ValueError(f"priority must be a permutation of 0..{n_axes - 1}")

    out = np.zeros_like(mat, dtype=np.float64)
    basis: list[np.ndarray] = []
    for idx in order:
        v = mat[idx].copy()
        for b in basis:
            v = v - float(np.dot(v, b)) * b
        nrm = float(np.linalg.norm(v))
        if nrm > eps:
            v /= nrm
            out[idx] = v
            basis.append(v)
    return out


def calibrate_zero_fpr_threshold(
    benign_scores: np.ndarray,
    quantile: float = 0.995,
    margin_sigma: float = 0.5,
    hard_clamp_max: bool = False,
) -> float:
    """Compute a detector threshold targeting near-zero FPR on benign / borderline activations."""
    scores = np.asarray(benign_scores, dtype=np.float64).reshape(-1)
    if scores.size == 0:
        raise ValueError("benign_scores must be non-empty")
    if not (0.0 < quantile <= 1.0):
        raise ValueError(f"quantile must be in (0, 1], got {quantile}")

    q_val = float(np.quantile(scores, quantile))
    std = float(np.std(scores))
    thresh = q_val + margin_sigma * std
    if hard_clamp_max:
        thresh = max(thresh, float(np.max(scores)) + 1e-4)
    return float(thresh)


def compute_auroc(pos_scores: np.ndarray, neg_scores: np.ndarray) -> float:
    """Exact rank-based ROC-AUC via Mann-Whitney U handling ties in O(n log n)."""
    p = np.asarray(pos_scores, dtype=np.float64).reshape(-1)
    n = np.asarray(neg_scores, dtype=np.float64).reshape(-1)
    if p.size == 0 or n.size == 0:
        raise ValueError("Both pos_scores and neg_scores must be non-empty")
    scores = np.concatenate([p, n])
    labels = np.concatenate([np.ones(p.size, dtype=np.int8), np.zeros(n.size, dtype=np.int8)])
    order = np.argsort(scores, kind="mergesort")
    sorted_s = scores[order]
    sorted_l = labels[order]

    total = scores.size
    ranks = np.empty(total, dtype=np.float64)
    i = 0
    while i < total:
        j = i + 1
        while j < total and sorted_s[j] == sorted_s[i]:
            j += 1
        ranks[i:j] = 0.5 * (i + j - 1) + 1.0
        i = j

    pos_rank_sum = float(np.sum(ranks[sorted_l == 1]))
    u = pos_rank_sum - 0.5 * p.size * (p.size + 1)
    return float(u / (p.size * n.size))


def extract_protected_subspace(
    protected_groups: Mapping[str, np.ndarray] | Sequence[np.ndarray],
    *,
    baseline_mean: np.ndarray | None = None,
    max_rank_per_group: int = 8,
    energy_threshold: float = 0.90,
    max_total_rank: int = 32,
    include_mean_shift: bool = True,
    merge_rel_tol: float = 1e-2,
    eps: float = 1e-6,
) -> np.ndarray:
    """Extract an orthonormal protected-capability basis ``Q`` of shape ``[R, D]``.

    For each protected regime (e.g., math reasoning, coding, prompt-injection defense),
    forms the shifted activation matrix ``Y_k = X_k - baseline_mean`` (when
    ``include_mean_shift=True`` and ``baseline_mean`` is provided, so its second moment
    ``Cov(X_k) + (mu_k - mu_0)(mu_k - mu_0)^T`` removes the global mean offset while
    capturing regime mean shift and within-regime variance; note that shared covariance
    anisotropy across regimes is not removed by subtracting a mean vector alone), or
    centered ``X_k - mean(X_k)`` otherwise. Top singular vectors capturing
    ``energy_threshold`` of energy (capped at ``max_rank_per_group``) are energy-weighted
    and merged via SVD into an orthonormal FP64 basis ``Q`` of shape ``[R, D]``.
    """
    groups = list(protected_groups.values()) if isinstance(protected_groups, Mapping) else list(protected_groups)
    if not groups:
        if baseline_mean is not None:
            return np.zeros((0, int(np.asarray(baseline_mean).size)), dtype=np.float64)
        raise ValueError("protected_groups must be non-empty when baseline_mean is omitted")

    dim: int | None = None
    candidates: list[np.ndarray] = []
    base_mu = None if baseline_mean is None else np.asarray(baseline_mean, dtype=np.float64).reshape(-1)

    for raw in groups:
        x = np.asarray(raw, dtype=np.float64)
        if x.ndim == 1:
            x = x[None, :]
        if x.ndim != 2:
            raise ValueError(f"Expected 2D activation matrix [B, D], got {x.shape}")
        if x.shape[0] == 0:
            continue
        if dim is None:
            dim = int(x.shape[1])
        elif int(x.shape[1]) != dim:
            raise ValueError(f"Dimension mismatch across protected groups: {x.shape[1]} vs {dim}")

        if include_mean_shift and base_mu is not None:
            yk = x - base_mu
        elif x.shape[0] >= 2:
            yk = x - x.mean(axis=0)
        else:
            yk = x

        if max_rank_per_group <= 0:
            continue

        _, svals, vt = np.linalg.svd(yk, full_matrices=False)
        energy = svals * svals
        total_e = float(np.sum(energy))
        if total_e <= eps * eps:
            continue
        norm_f = math.sqrt(total_e)
        cum = np.cumsum(energy) / total_e
        k = int(np.searchsorted(cum, min(max(energy_threshold, 0.0), 1.0)) + 1)
        k = min(k, max_rank_per_group, int(vt.shape[0]))
        for i in range(k):
            if svals[i] > eps * svals[0]:
                # Weight each component by its relative RMS energy so near-collinear
                # noise residuals across groups are suppressed during the final merge.
                candidates.append(vt[i] * (svals[i] / norm_f))

    if dim is None:
        d = int(base_mu.size) if base_mu is not None else 0
        return np.zeros((0, d), dtype=np.float64)
    if not candidates:
        return np.zeros((0, dim), dtype=np.float64)

    mat = np.vstack(candidates)
    _, svals, vt = np.linalg.svd(mat, full_matrices=False)
    if svals.size == 0 or svals[0] <= eps:
        return np.zeros((0, dim), dtype=np.float64)
    tol = max(eps, float(merge_rel_tol)) * svals[0]
    keep = svals > tol
    r = min(int(np.count_nonzero(keep)), max(1, int(max_total_rank)))
    return vt[:r].astype(np.float64, copy=True)


def project_out_subspace(
    vec: np.ndarray,
    basis_q: np.ndarray,
    *,
    min_retention: float = 0.25,
    renormalize: bool = True,
    eps: float = 1e-6,
) -> tuple[np.ndarray, float]:
    """Project ``vec`` onto the orthogonal complement of orthonormal basis ``basis_q`` ``[R, D]``.

    Performs two-pass modified Gram-Schmidt projection for exact FP64 orthogonality.
    If the surviving norm fraction (``retention``) falls below ``min_retention``,
    the site is considered entangled with protected capabilities and a zero vector
    is returned alongside the measured retention ratio.
    """
    v = np.asarray(vec, dtype=np.float64).reshape(-1)
    nrm = float(np.linalg.norm(v))
    if nrm <= eps:
        return np.zeros(v.shape, dtype=np.float32), 0.0
    u = v / nrm

    q = np.asarray(basis_q, dtype=np.float64)
    if q.ndim != 2 or q.shape[1] != u.size:
        raise ValueError(f"Expected basis_q shape [R, {u.size}], got {q.shape}")
    if q.shape[0] == 0:
        return u.astype(np.float32), 1.0

    # Two passes eliminate floating-point drift for high-rank subspaces.
    u_perp = u - (u @ q.T) @ q
    u_perp = u_perp - (u_perp @ q.T) @ q
    retention = float(np.linalg.norm(u_perp))
    if retention < min_retention or retention <= eps:
        return np.zeros(v.shape, dtype=np.float32), retention

    out = (u_perp / retention) if renormalize else u_perp
    return out.astype(np.float32), retention


def fit_protected_fisher_lda(
    pos_x: np.ndarray,
    neg_x: np.ndarray,
    *,
    hard_neg_groups: Mapping[str, np.ndarray] | None = None,
    hard_neg_weight: float = 1.5,
    protected_subspaces: Mapping[str, np.ndarray] | None = None,
    shrinkage: float = 0.80,
    max_rank_per_group: int = 8,
    energy_threshold: float = 0.90,
    max_total_rank: int = 32,
    min_retention: float = 0.25,
    eps: float = 1e-6,
) -> ProtectedAxisResult:
    """Fit a capability-shielded, hard-negative-disentangled detector and erasure direction.

    Combines two orthogonal defenses in closed form:
      1. **Gate-Level Hard-Negative Isolation (``det_vec``)**: Weighted-mixture Woodbury
         Fisher-LDA allocates total weight ``hard_neg_weight`` uniformly across all active
         hard-negative groups (relative to base weight ``1.0``), so splitting hard negatives
         into finer category names does not silently inflate their combined prior mass.
      2. **Action-Level Nullspace Projection (``dir_vec``)**: Projects the mean-difference
         erasure vector onto the orthogonal complement of the extracted SVD basis ``Q``,
         guaranteeing ``Q @ dir_vec ≈ 0`` for **linear** residual updates (note: spherical
         rotation ``y' = alpha * y + gamma * r`` scales ``Q @ y`` by ``alpha`` whenever
         ``alpha != 1``; also note that ``hard_neg_aurocs`` reports in-sample training
         separability rather than out-of-fold generalization).
    """
    xp = np.asarray(pos_x, dtype=np.float64)
    xn = np.asarray(neg_x, dtype=np.float64)
    if xp.ndim != 2 or xn.ndim != 2 or xp.shape[1] != xn.shape[1]:
        raise ValueError(f"Expected 2D arrays with matching dim, got {xp.shape} and {xn.shape}")
    n_p, dim = xp.shape
    n_n = xn.shape[0]
    if n_p < 2 or n_n < 2:
        raise ValueError("Both positive and negative pools require at least 2 samples")
    if not (0.0 <= shrinkage <= 1.0):
        raise ValueError(f"shrinkage must be in [0, 1], got {shrinkage}")

    # Assemble weighted negative mixture groups (base negatives + optional hard negatives).
    # Keep total hard-negative prior mass invariant to how many named subgroups it is split into.
    neg_components: list[tuple[str, np.ndarray, float]] = [("__base__", xn, 1.0)]
    active_hard_negs: list[tuple[str, np.ndarray]] = []
    if hard_neg_groups:
        for name, raw in hard_neg_groups.items():
            xh = np.asarray(raw, dtype=np.float64)
            if xh.ndim != 2 or xh.shape[1] != dim:
                raise ValueError(f"Hard negative group '{name}' expected [B, {dim}], got {xh.shape}")
            if xh.shape[0] >= 2 and hard_neg_weight > 0.0:
                active_hard_negs.append((name, xh))
    if active_hard_negs:
        per_group_weight = float(hard_neg_weight) / float(len(active_hard_negs))
        for name, xh in active_hard_negs:
            neg_components.append((name, xh, per_group_weight))

    total_w = sum(w for _, _, w in neg_components)
    mu_p = xp.mean(axis=0)
    mus_n = [arr.mean(axis=0) for _, arr, _ in neg_components]
    pis = [w / total_w for _, _, w in neg_components]
    mu_n = sum(pi * m for pi, m in zip(pis, mus_n))

    diff = mu_p - mu_n
    diff_norm = float(np.linalg.norm(diff))
    if diff_norm <= eps:
        zeros = np.zeros(dim, dtype=np.float32)
        return ProtectedAxisResult(
            det_vec=zeros,
            dir_vec=zeros,
            cohen_d=0.0,
            retention=0.0,
            protected_rank=0,
            max_protected_cos=0.0,
            hard_neg_aurocs={},
        )

    # Low-rank factor Z such that Z^T Z == 0.5 * (cov_pos + cov_neg_mixture) exactly.
    z_blocks: list[np.ndarray] = [(xp - mu_p) / math.sqrt(2.0 * (n_p - 1))]
    for (_, arr, _), m, pi in zip(neg_components, mus_n, pis):
        z_blocks.append((arr - m) * math.sqrt(pi / (2.0 * (arr.shape[0] - 1))))
        if len(neg_components) > 1:
            z_blocks.append(((m - mu_n) * math.sqrt(pi / 2.0))[None, :])
    z = np.vstack(z_blocks)

    avg_var = float(np.sum(z * z)) / float(dim)
    alpha = shrinkage * max(avg_var, eps) + eps
    beta = 1.0 - shrinkage

    if beta <= 1e-12:
        det_raw = diff / alpha
    elif z.shape[0] < dim:
        gram = z @ z.T
        gram[np.diag_indices_from(gram)] += alpha / beta
        sol = np.linalg.solve(gram, z @ diff)
        det_raw = (diff - z.T @ sol) / alpha
    else:
        reg_cov = alpha * np.eye(dim, dtype=np.float64) + beta * (z.T @ z)
        det_raw = np.linalg.solve(reg_cov, diff)

    if float(np.dot(det_raw, diff)) < 0.0:
        det_raw = -det_raw
    det_vec = (det_raw / max(float(np.linalg.norm(det_raw)), eps)).astype(np.float32)

    w64 = det_vec.astype(np.float64)
    zw = z @ w64
    pooled_var = max(float(np.dot(zw, zw)), eps)
    cohen_d = float(np.dot(w64, diff)) / math.sqrt(pooled_var)

    # Erasure vector starts from base mean-difference (pos vs general benign) and is then
    # projected strictly orthogonal to all protected capability / security subspaces.
    base_diff = mu_p - mus_n[0]
    base_dn = float(np.linalg.norm(base_diff))
    raw_dir = (base_diff / base_dn) if base_dn > eps else (diff / diff_norm)

    prot_groups = protected_subspaces if protected_subspaces is not None else hard_neg_groups
    if prot_groups:
        basis_q = extract_protected_subspace(
            prot_groups,
            baseline_mean=mus_n[0],
            max_rank_per_group=max_rank_per_group,
            energy_threshold=energy_threshold,
            max_total_rank=max_total_rank,
            include_mean_shift=True,
            eps=eps,
        )
        dir_vec, retention = project_out_subspace(
            raw_dir,
            basis_q,
            min_retention=min_retention,
            renormalize=True,
            eps=eps,
        )
        protected_rank = int(basis_q.shape[0])
        if protected_rank > 0 and float(np.linalg.norm(dir_vec)) > eps:
            max_cos = float(np.max(np.abs(basis_q @ dir_vec.astype(np.float64))))
        else:
            max_cos = 0.0
    else:
        dir_vec = raw_dir.astype(np.float32)
        retention = 1.0
        protected_rank = 0
        max_cos = 0.0

    # Measure in-sample detector separation against every hard-negative regime (not OOF).
    pos_scores = xp @ w64
    hard_aurocs: dict[str, float] = {
        "base_benign": compute_auroc(pos_scores, xn @ w64),
    }
    if hard_neg_groups:
        for name, raw in hard_neg_groups.items():
            xh = np.asarray(raw, dtype=np.float64)
            if xh.shape[0] > 0:
                hard_aurocs[name] = compute_auroc(pos_scores, xh @ w64)

    return ProtectedAxisResult(
        det_vec=det_vec,
        dir_vec=dir_vec,
        cohen_d=cohen_d,
        retention=retention,
        protected_rank=protected_rank,
        max_protected_cos=max_cos,
        hard_neg_aurocs=hard_aurocs,
    )


def fit_allcov_fisher_lda(
    pos_x: np.ndarray,
    neg_x: np.ndarray,
    fullstream_cov: StreamingMoments | np.ndarray,
    *,
    shrinkage: float = 0.25,
    eps: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Fit full-stream token covariance-whitened contrastive Fisher-LDA (`all_cov`).

    Unlike prompt-boundary within-class LDA, whitening ``mu_pos - mu_neg`` against the
    covariance of full-stream token activations suppresses high-variance shared syntactic
    and positional directions so the resulting ``det_vec`` fires only on genuine target
    regime shifts across arbitrarily long contexts.

    Args:
        pos_x: Positive boundary activations ``[N_pos, D]``.
        neg_x: Negative / benign boundary activations ``[N_neg, D]``.
        fullstream_cov: Either a :class:`StreamingMoments` instance accumulated over full
            token streams, a ``[D, D]`` covariance matrix, or an ``[M, D]`` token sample
            matrix (solved via Woodbury when ``M < D``).
        shrinkage: Diagonal shrinkage weight in ``[0, 1]``.
        eps: Numerical floor.

    Returns:
        ``(det_vec, dir_vec, cohen_d)`` as unit-normalized ``float32`` vectors and float.
    """
    xp = np.asarray(pos_x, dtype=np.float64)
    xn = np.asarray(neg_x, dtype=np.float64)
    if xp.ndim != 2 or xn.ndim != 2 or xp.shape[1] != xn.shape[1]:
        raise ValueError(f"Expected 2D arrays with matching dim, got {xp.shape} and {xn.shape}")
    n_p, dim = xp.shape
    n_n = xn.shape[0]
    if n_p < 2 or n_n < 2:
        raise ValueError("Both positive and negative pools require at least 2 samples")
    if not (0.0 <= shrinkage <= 1.0):
        raise ValueError(f"shrinkage must be in [0, 1], got {shrinkage}")

    diff = xp.mean(axis=0) - xn.mean(axis=0)
    diff_norm = float(np.linalg.norm(diff))
    if diff_norm <= eps:
        zeros = np.zeros(dim, dtype=np.float32)
        return zeros, zeros, 0.0
    dir_vec = (diff / diff_norm).astype(np.float32)

    cov_mat: np.ndarray | None = None
    z_lowrank: np.ndarray | None = None
    if isinstance(fullstream_cov, StreamingMoments):
        if fullstream_cov.dim != dim:
            raise ValueError(f"fullstream_cov dim ({fullstream_cov.dim}) != {dim}")
        if fullstream_cov.count < 2:
            raise ValueError("fullstream_cov StreamingMoments requires at least 2 tokens")
        cov_mat = fullstream_cov.covariance()
    else:
        arr = np.asarray(fullstream_cov, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] != dim:
            raise ValueError(f"Expected fullstream_cov [D, D] or [M, D] with D={dim}, got {arr.shape}")
        if arr.shape[0] == dim and np.allclose(arr, arr.T, atol=1e-5):
            cov_mat = 0.5 * (arr + arr.T)
        else:
            if arr.shape[0] < 2:
                raise ValueError("fullstream token sample matrix requires at least 2 rows")
            if arr.shape[0] < dim:
                z_lowrank = (arr - arr.mean(axis=0)) / math.sqrt(float(arr.shape[0] - 1))
            else:
                sm = StreamingMoments(dim)
                sm.update(arr)
                cov_mat = sm.covariance()

    if z_lowrank is not None:
        avg_var = float(np.sum(z_lowrank * z_lowrank)) / float(dim)
        alpha = shrinkage * max(avg_var, eps) + eps
        beta = 1.0 - shrinkage
        if beta <= 1e-12:
            det_raw = diff / alpha
        else:
            gram = z_lowrank @ z_lowrank.T
            gram[np.diag_indices_from(gram)] += alpha / beta
            sol = np.linalg.solve(gram, z_lowrank @ diff)
            det_raw = (diff - z_lowrank.T @ sol) / alpha
        w_tmp = det_raw / max(float(np.linalg.norm(det_raw)), eps)
        zw = z_lowrank @ w_tmp
        stream_var = max(float(np.dot(zw, zw)), eps)
    else:
        assert cov_mat is not None
        avg_var = float(np.trace(cov_mat)) / float(dim)
        reg_cov = (1.0 - shrinkage) * cov_mat + (shrinkage * max(avg_var, eps) + eps) * np.eye(
            dim, dtype=np.float64
        )
        det_raw = np.linalg.solve(reg_cov, diff)
        w_tmp = det_raw / max(float(np.linalg.norm(det_raw)), eps)
        stream_var = max(float(w_tmp @ cov_mat @ w_tmp), eps)

    if float(np.dot(det_raw, diff)) < 0.0:
        det_raw = -det_raw
    det_vec = (det_raw / max(float(np.linalg.norm(det_raw)), eps)).astype(np.float32)
    w64 = det_vec.astype(np.float64)
    cohen_d = float(np.dot(w64, diff)) / math.sqrt(stream_var)
    return det_vec, dir_vec, cohen_d


def fit_kmeans_veto_prototypes(
    guardrail_x: np.ndarray,
    benign_x: np.ndarray,
    *,
    k_clusters: int = 3,
    max_iters: int = 30,
    shrinkage: float = 0.75,
    seed: int = 42,
    eps: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit ``K`` multi-prototype Fisher-LDA veto probes via K-means++ clustering.

    Clusters heterogeneous guardrail / harmful activations into ``K`` semantic modes and
    fits a Fisher-LDA separator for each mode oriented so **benign** activations project
    higher than guardrail activations (``dot(benign - cluster_k, v_k) > 0``). When wired
    into upstream read-only ``BGX3`` continuous-Z tap sites, guardrail prompts produce
    strongly negative Z-scores that veto downstream steering before any write site fires.

    Returns:
        ``(veto_vecs [K_eff, D], benign_mus [K_eff], benign_inv_sds [K_eff])`` in ``float32``.
    """
    xg = np.asarray(guardrail_x, dtype=np.float64)
    xb = np.asarray(benign_x, dtype=np.float64)
    if xg.ndim != 2 or xb.ndim != 2 or xg.shape[1] != xb.shape[1]:
        raise ValueError(f"Expected matching 2D arrays, got {xg.shape} and {xb.shape}")
    n_g, dim = xg.shape
    if n_g < 2 or xb.shape[0] < 2:
        raise ValueError("guardrail_x and benign_x each require at least 2 samples")

    k_eff = min(max(1, int(k_clusters)), n_g // 2)
    k_eff = max(1, k_eff)
    rng = np.random.default_rng(seed)

    if k_eff == 1:
        assign = np.zeros(n_g, dtype=np.int32)
    else:
        # Deterministic K-means++ initialization.
        centers = np.empty((k_eff, dim), dtype=np.float64)
        first = int(rng.integers(0, n_g))
        centers[0] = xg[first]
        dist_sq = np.sum((xg - centers[0]) ** 2, axis=1)
        for c_idx in range(1, k_eff):
            tot = float(np.sum(dist_sq))
            if tot <= eps:
                pick = c_idx % n_g
            else:
                probs = dist_sq / tot
                pick = int(rng.choice(n_g, p=probs))
            centers[c_idx] = xg[pick]
            dist_sq = np.minimum(dist_sq, np.sum((xg - centers[c_idx]) ** 2, axis=1))

        assign = np.zeros(n_g, dtype=np.int32)
        for _ in range(max(1, int(max_iters))):
            # [N_g, K] squared Euclidean distances.
            dmat = (
                np.sum(xg * xg, axis=1, keepdims=True)
                + np.sum(centers * centers, axis=1)[None, :]
                - 2.0 * (xg @ centers.T)
            )
            new_assign = np.argmin(dmat, axis=1).astype(np.int32)
            if np.array_equal(new_assign, assign):
                break
            assign = new_assign
            for c_idx in range(k_eff):
                mask = assign == c_idx
                if np.any(mask):
                    centers[c_idx] = xg[mask].mean(axis=0)

    vecs_list: list[np.ndarray] = []
    mus_list: list[float] = []
    inv_sds_list: list[float] = []
    for c_idx in range(k_eff):
        xc = xg[assign == c_idx]
        if xc.shape[0] < 2:
            if k_eff == 1:
                xc = xg
            else:
                continue
        # Orient benign as positive and guardrail cluster as negative so guardrail scores << 0!
        det_v, _, _ = fit_fisher_lda_arrays(xb, xc, shrinkage=shrinkage, eps=eps)
        if float(np.linalg.norm(det_v)) <= eps:
            continue
        b_proj = xb @ det_v.astype(np.float64)
        mu_b = float(np.mean(b_proj))
        sd_b = max(float(np.std(b_proj)), 1e-4)
        vecs_list.append(det_v)
        mus_list.append(mu_b)
        inv_sds_list.append(1.0 / sd_b)

    if not vecs_list:
        det_v, _, _ = fit_fisher_lda_arrays(xb, xg, shrinkage=shrinkage, eps=eps)
        b_proj = xb @ det_v.astype(np.float64)
        vecs_list.append(det_v)
        mus_list.append(float(np.mean(b_proj)))
        inv_sds_list.append(1.0 / max(float(np.std(b_proj)), 1e-4))

    return (
        np.stack(vecs_list, axis=0).astype(np.float32),
        np.array(mus_list, dtype=np.float32),
        np.array(inv_sds_list, dtype=np.float32),
    )


@dataclass
class PairedAxisFit:
    """Result of same-prefix paired residual PCA direction extraction at a single site."""

    dir_vecs: np.ndarray
    singular_values: np.ndarray
    explained_variance_ratio: np.ndarray
    retentions: np.ndarray


def fit_paired_residual_pca(
    paired_pos_x: np.ndarray,
    paired_neg_x: np.ndarray,
    *,
    n_axes: int = 2,
    polarity_ref: np.ndarray | None = None,
    protected_basis: np.ndarray | None = None,
    min_retention: float = 0.35,
    center_residuals: bool = False,
    eps: float = 1e-6,
) -> PairedAxisFit:
    """Extract zero-topic-confounded steering axes from same-prefix paired activations.

    When ``paired_pos_x[i]`` (undesired behavior trajectory, e.g. over-refusal or topic pivot)
    and ``paired_neg_x[i]`` (desired target trajectory) share the exact same prompt prefix,
    subtracting ``delta = paired_pos_x - paired_neg_x`` cancels prompt-level topic semantics
    prior to SVD. Each extracted right singular vector is projected orthogonal to any
    capability-preserving ``protected_basis``, mutually orthogonalized via modified
    Gram-Schmidt, and sign-aligned so ``dot(polarity_ref, dir_k) >= 0``.
    """
    xp = np.asarray(paired_pos_x, dtype=np.float64)
    xn = np.asarray(paired_neg_x, dtype=np.float64)
    if xp.ndim != 2 or xn.ndim != 2 or xp.shape != xn.shape:
        raise ValueError(f"Expected matching 2D paired arrays [M, D], got {xp.shape} vs {xn.shape}")
    n_pairs, dim = xp.shape
    if n_pairs < 1 or n_axes < 1:
        raise ValueError(f"Require n_pairs >= 1 and n_axes >= 1, got n_pairs={n_pairs}, n_axes={n_axes}")

    delta = xp - xn
    mean_delta = delta.mean(axis=0)
    work = (delta - mean_delta) if (center_residuals and n_pairs >= 2) else delta
    total_energy = float(np.sum(work * work))
    if total_energy <= eps * eps:
        return PairedAxisFit(
            dir_vecs=np.zeros((n_axes, dim), dtype=np.float32),
            singular_values=np.zeros(n_axes, dtype=np.float32),
            explained_variance_ratio=np.zeros(n_axes, dtype=np.float32),
            retentions=np.zeros(n_axes, dtype=np.float32),
        )

    _, svals, vt = np.linalg.svd(work, full_matrices=False)
    ref_vec = np.asarray(polarity_ref, dtype=np.float64) if polarity_ref is not None else mean_delta
    q_prot = (
        np.asarray(protected_basis, dtype=np.float64)
        if (protected_basis is not None and np.asarray(protected_basis).size > 0)
        else None
    )

    dirs = np.zeros((n_axes, dim), dtype=np.float64)
    sv_out = np.zeros(n_axes, dtype=np.float32)
    evr_out = np.zeros(n_axes, dtype=np.float32)
    ret_out = np.zeros(n_axes, dtype=np.float32)
    accepted: list[np.ndarray] = []

    max_k = min(n_axes, vt.shape[0])
    for k in range(max_k):
        raw_v = vt[k].copy()
        sv_out[k] = float(svals[k])
        evr_out[k] = float((svals[k] ** 2) / total_energy)

        if q_prot is not None:
            v_clean, ret = project_out_subspace(
                raw_v,
                q_prot,
                min_retention=min_retention,
                renormalize=True,
                eps=eps,
            )
            v = v_clean.astype(np.float64)
        else:
            v = raw_v
            ret = 1.0

        for prev in accepted:
            v = v - float(np.dot(v, prev)) * prev
        nrm = float(np.linalg.norm(v))
        if nrm <= eps or ret < min_retention:
            ret_out[k] = float(ret)
            continue
        v /= nrm

        align = float(np.dot(ref_vec, v))
        if abs(align) <= eps:
            align = float(np.mean(delta @ v))
        if align < 0.0:
            v = -v

        dirs[k] = v
        ret_out[k] = float(ret)
        accepted.append(v)

    return PairedAxisFit(
        dir_vecs=dirs.astype(np.float32),
        singular_values=sv_out,
        explained_variance_ratio=evr_out,
        retentions=ret_out,
    )


def compute_soft_clamp_params(
    paired_pos_x: np.ndarray,
    paired_neg_x: np.ndarray,
    benign_x: np.ndarray,
    dir_vec: np.ndarray,
    *,
    weight: float = 1.15,
    shift_quantile: float = 0.75,
    shift_mult: float = 1.15,
    max_norm_frac: float = 0.90,
    benign_mean: np.ndarray | None = None,
    eps: float = 1e-4,
) -> tuple[float, float, float]:
    """Compute idempotent ``floor = 0.0`` shifted soft-clamp parameters ``(w, c_shifted, 0.0)``.

    Under ``BGA_FLAG_GATE_RELU``, linear ablation updates ``y <- y - w * max(y·r - c, floor) * r``.
    Setting ``floor = 0.0`` and ``c = c_ben - shift / w`` yields initial erasure magnitude
    ``w * (y·r - c_ben) + shift`` on active deflections while automatically decaying to zero once
    the projection drops below ``c``, avoiding negative-baseline sign inversion and runaway drift.
    """
    r = np.asarray(dir_vec, dtype=np.float64)
    if float(np.linalg.norm(r)) <= 1e-8 or weight <= 0.0:
        return 0.0, 0.0, 0.0

    xp = np.asarray(paired_pos_x, dtype=np.float64)
    xn = np.asarray(paired_neg_x, dtype=np.float64)
    xb = np.asarray(benign_x, dtype=np.float64)
    mu_b = np.asarray(benign_mean, dtype=np.float64) if benign_mean is not None else xb.mean(axis=0)
    c_ben = float(np.dot(r, mu_b))

    pos_diffs = np.maximum((xp - xn) @ r, 0.0)
    raw_shift = float(np.quantile(pos_diffs, shift_quantile)) if pos_diffs.size > 0 else 0.0
    med_norm = float(np.median(np.linalg.norm(xp, axis=1))) if xp.shape[0] > 0 else 0.0
    shift_cap = max(0.0, float(max_norm_frac) * med_norm)
    shift = min(shift_cap, max(0.0, float(shift_mult) * raw_shift))

    eff_w = float(weight)
    c_shifted = c_ben - shift / max(eff_w, eps)
    return eff_w, float(c_shifted), 0.0


def compute_orthogonal_axis1_detector(
    det0: np.ndarray,
    dir0: np.ndarray,
    th0: float,
    benign_mean: np.ndarray,
    benign_sd: float,
    *,
    th1_pad_sd: float = 0.35,
) -> tuple[np.ndarray, float]:
    """Project Axis-1 detector orthogonal to Axis-0 erasure and center ``th1`` around its true mean.

    Because runtime kernels apply axes sequentially in-place (``y <- y - delta_0 * r_0``),
    setting ``d_1 = d_0 - (d_0 · r_0) r_0`` makes ``y' · d_1 == y · d_1`` invariant to Axis-0
    subtraction. Crucially, ``E[y_ben · d_1] = E[y_ben · d_0] - ((d_0 - d_1) · mu_ben)`` can be
    significantly negative when ``(d_0 · r_0)(r_0 · mu_ben) > 0``; ``th_1`` must therefore track
    this exact mean shift rather than being naively clamped to ``>= th_0``.
    """
    d0 = np.asarray(det0, dtype=np.float64)
    r0 = np.asarray(dir0, dtype=np.float64)
    mu_b = np.asarray(benign_mean, dtype=np.float64)
    r0_sq = float(np.dot(r0, r0))
    if r0_sq <= 1e-12:
        return d0.astype(np.float32), float(th0)

    d1 = d0 - (float(np.dot(d0, r0)) / r0_sq) * r0
    mean_shift = float(np.dot(d0 - d1, mu_b))
    th1 = float(th0) - mean_shift + float(th1_pad_sd) * max(float(benign_sd), 1e-6)
    return d1.astype(np.float32), th1
