"""Engine-agnostic calibration utilities: streaming Fisher-LDA, orthogonalization, and FPR thresholding."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import numpy as np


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
