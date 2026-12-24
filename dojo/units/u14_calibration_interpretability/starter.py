"""
Unit 14: Probability Calibration (ECE / Temperature Scaling), Permutation Importance & Shapley Values
Primary Sources:
  - Chuan Guo et al. (ICML 2017), On Calibration of Modern Neural Networks, arXiv:1706.04599
  - Scott M. Lundberg & Su-In Lee (NeurIPS 2017), SHAP, arXiv:1705.07874
  - Leo Breiman (2001), Permutation Variable Importance
  - UCI Breast Cancer Wisconsin (Diagnostic), ID 17

Implement all trustworthy ML modules below using NumPy only.
"""
from __future__ import annotations

from typing import Callable, Dict, List, Tuple
import numpy as np


def _sigmoid(z: np.ndarray) -> np.ndarray:
    z = np.asarray(z, dtype=np.float64)
    return np.where(z >= 0, 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500))), np.exp(np.clip(z, -500, 500)) / (1.0 + np.exp(np.clip(z, -500, 500))))


def expected_calibration_error(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> Tuple[float, float, List[Dict[str, float]]]:
    """
    Compute Expected Calibration Error (ECE), Brier Score, and per-bin reliability stats.
    Partition [0, 1] into `n_bins` equal-width bins.
    For each non-empty bin B_m:
        acc_m  = mean(y_true in B_m)
        conf_m = mean(y_prob in B_m)
        ECE   += (|B_m| / n) * |acc_m - conf_m|

    Returns:
        (ece, brier, bin_stats) where each bin_stat has keys:
        {"bin_center", "mean_conf", "mean_acc", "count"}
    """
    # TODO: compute ECE, Brier score, and reliability diagram bin statistics
    raise NotImplementedError("Implement expected_calibration_error")


class TemperatureScaling:
    """
    Guo et al. (ICML 2017) single-parameter post-hoc calibration:
        p_cal = sigmoid(logits / T)
    Minimize binary cross-entropy NLL on a held-out validation set over T > 0.
    """

    def __init__(self) -> None:
        self.T_: float = 1.0

    def fit(self, logits_val: np.ndarray, y_val: np.ndarray) -> "TemperatureScaling":
        # TODO: find T* > 0 minimizing mean(logaddexp(0, z/T) - y * (z/T)) via 1D convex optimization
        raise NotImplementedError("Implement TemperatureScaling.fit")

    def predict_proba(self, logits: np.ndarray) -> np.ndarray:
        return _sigmoid(np.asarray(logits, dtype=np.float64) / self.T_)


def permutation_importance(
    score_fn: Callable[[np.ndarray, np.ndarray], float],
    X: np.ndarray,
    y: np.ndarray,
    n_repeats: int = 12,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Model-agnostic permutation importance (higher score_fn is better):
        importance_j = base_score - mean_r score_fn(X_permuted_j, y)

    Returns:
        (mean_importances, std_importances) each of shape (d,)
    """
    # TODO: evaluate baseline score, shuffle each feature column n_repeats times, return mean & std drop
    raise NotImplementedError("Implement permutation_importance")


def shapley_local_attribution(
    predict_fn: Callable[[np.ndarray], np.ndarray],
    X_bg: np.ndarray,
    x_instance: np.ndarray,
    n_samples: int = 120,
    seed: int = 42,
) -> Tuple[float, np.ndarray]:
    """
    Permutation Monte-Carlo Shapley attribution satisfying exact Local Accuracy (Efficiency):
        base_value + sum(phi) == predict_fn(x_instance[None, :])[0]

    For each sample m = 1..n_samples:
      1. Pick a background row b from X_bg (round-robin or uniform) and a random feature permutation perm.
      2. Walk j along perm, progressively replacing b[j] with x_instance[j]:
         marginal = f(z_after) - f(z_before); accumulate into phi[j].
      3. Record base_value as mean(f(b_m)) over the exact sampled background rows so telescoping sum is exact!

    Returns:
        (base_value, phi) where phi has shape (d,)
    """
    # TODO: implement exact telescoping Monte-Carlo Shapley attribution
    raise NotImplementedError("Implement shapley_local_attribution")
