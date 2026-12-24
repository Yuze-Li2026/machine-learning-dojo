"""
Unit 14 Reference Implementation: ECE, Temperature Scaling, Permutation Importance & Shapley Values
"""
from __future__ import annotations

from typing import Callable, Dict, List, Tuple
import numpy as np


def _sigmoid(z: np.ndarray) -> np.ndarray:
    z = np.asarray(z, dtype=np.float64)
    pos = z >= 0
    out = np.empty_like(z, dtype=np.float64)
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


def expected_calibration_error(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> Tuple[float, float, List[Dict[str, float]]]:
    y_true = np.asarray(y_true, dtype=np.float64)
    y_prob = np.clip(np.asarray(y_prob, dtype=np.float64), 0.0, 1.0)
    n = len(y_true)
    brier = float(np.mean((y_prob - y_true) ** 2))

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    bin_stats: List[Dict[str, float]] = []
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        if i == n_bins - 1:
            mask = (y_prob >= lo) & (y_prob <= hi)
        else:
            mask = (y_prob >= lo) & (y_prob < hi)
        cnt = int(np.sum(mask))
        if cnt > 0:
            mean_conf = float(np.mean(y_prob[mask]))
            mean_acc = float(np.mean(y_true[mask]))
            ece += (cnt / n) * abs(mean_acc - mean_conf)
            bin_stats.append(
                {
                    "bin_center": round(float(0.5 * (lo + hi)), 3),
                    "mean_conf": round(mean_conf, 4),
                    "mean_acc": round(mean_acc, 4),
                    "count": float(cnt),
                }
            )
    return float(ece), brier, bin_stats


class TemperatureScaling:
    """Guo et al. (ICML 2017) convex 1D post-hoc temperature calibration."""

    def __init__(self) -> None:
        self.T_: float = 1.0

    def fit(self, logits_val: np.ndarray, y_val: np.ndarray) -> "TemperatureScaling":
        z = np.asarray(logits_val, dtype=np.float64)
        y = np.asarray(y_val, dtype=np.float64)

        # Optimize inverse temperature s = 1/T > 0 via Newton-Raphson (strictly convex in s!)
        # L(s) = mean(log(1 + exp(s*z)) - y*s*z)
        s = 1.0
        for _ in range(50):
            sz = s * z
            p = _sigmoid(sz)
            grad = float(np.mean((p - y) * z))
            hess = float(np.mean(p * (1.0 - p) * (z ** 2))) + 1e-12
            step = grad / hess
            s_new = max(1e-3, min(50.0, s - step))
            if abs(s_new - s) < 1e-9:
                s = s_new
                break
            s = s_new
        self.T_ = float(1.0 / s)
        return self

    def predict_proba(self, logits: np.ndarray) -> np.ndarray:
        return _sigmoid(np.asarray(logits, dtype=np.float64) / self.T_)


def permutation_importance(
    score_fn: Callable[[np.ndarray, np.ndarray], float],
    X: np.ndarray,
    y: np.ndarray,
    n_repeats: int = 12,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y)
    rng = np.random.default_rng(seed)
    base_score = float(score_fn(X, y))
    d = X.shape[1]
    means = np.zeros(d, dtype=np.float64)
    stds = np.zeros(d, dtype=np.float64)

    X_work = X.copy()
    for j in range(d):
        orig_col = X[:, j].copy()
        drops = np.empty(n_repeats, dtype=np.float64)
        for r in range(n_repeats):
            X_work[:, j] = rng.permutation(orig_col)
            drops[r] = base_score - float(score_fn(X_work, y))
        X_work[:, j] = orig_col
        means[j] = float(np.mean(drops))
        stds[j] = float(np.std(drops))
    return means, stds


def shapley_local_attribution(
    predict_fn: Callable[[np.ndarray], np.ndarray],
    X_bg: np.ndarray,
    x_instance: np.ndarray,
    n_samples: int = 120,
    seed: int = 42,
) -> Tuple[float, np.ndarray]:
    X_bg = np.asarray(X_bg, dtype=np.float64)
    x_inst = np.asarray(x_instance, dtype=np.float64)
    n_bg, d = X_bg.shape
    rng = np.random.default_rng(seed)

    phi = np.zeros(d, dtype=np.float64)
    bg_preds = np.empty(n_samples, dtype=np.float64)

    # Batch evaluate each permutation's (d + 1) states in ONE fast vectorized call!
    for m in range(n_samples):
        bg_row = X_bg[int(rng.integers(0, n_bg))]
        perm = rng.permutation(d)
        states = np.repeat(bg_row[None, :], d + 1, axis=0)
        for step_idx, feat_idx in enumerate(perm):
            states[step_idx + 1 :, feat_idx] = x_inst[feat_idx]
        preds = np.asarray(predict_fn(states), dtype=np.float64)
        bg_preds[m] = preds[0]
        deltas = np.diff(preds)
        phi[perm] += deltas

    phi /= float(n_samples)
    base_value = float(np.mean(bg_preds))
    return base_value, phi
