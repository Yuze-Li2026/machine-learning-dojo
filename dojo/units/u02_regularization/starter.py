"""
Unit 02: Regularization, Collinearity & Coordinate Descent (Ridge & Lasso)
Primary Sources:
  - Hoerl & Kennard (1970), Technometrics — Ridge Regression
  - Tibshirani (1996), JRSS-B — Lasso
  - Efron, Hastie, Johnstone & Tibshirani (2004), Annals of Statistics
  - ESL (Hastie, Tibshirani & Friedman, 2009), Chapter 3.4 & 7.10

Implement the core modules below using NumPy only.
"""
from __future__ import annotations

from typing import Callable, Tuple
import numpy as np


def soft_threshold(z: float, gamma: float) -> float:
    """
    Soft-thresholding operator S(z, gamma) = sign(z) * max(|z| - gamma, 0).
    """
    # TODO: implement exact soft thresholding
    raise NotImplementedError("Implement soft_threshold")


def fit_ridge(X: np.ndarray, y: np.ndarray, lam: float) -> Tuple[np.ndarray, float]:
    """
    Closed-form Ridge regression minimizing:
        (1 / (2n)) * ||X w + b - y||_2^2 + (lam / 2) * ||w||_2^2
    Note: Intercept `b` is NOT penalized. Center X and y first, solve
    (X_c^T X_c + n * lam * I) w = X_c^T y_c, then recover b = y_mean - x_mean @ w.

    Returns:
        (w, b)
    """
    # TODO: implement unpenalized-intercept Ridge regression
    raise NotImplementedError("Implement fit_ridge")


def fit_lasso_cd(
    X: np.ndarray,
    y: np.ndarray,
    lam: float,
    max_iter: int = 1000,
    tol: float = 1e-6,
) -> Tuple[np.ndarray, float]:
    """
    Coordinate Descent solver for Lasso minimizing:
        (1 / (2n)) * ||X w + b - y||_2^2 + lam * ||w||_1
    Intercept `b` is NOT penalized (center X and y first, then recover b = y_mean - x_mean @ w).

    Returns:
        (w, b)
    """
    # TODO: implement cyclic coordinate descent using soft_threshold
    raise NotImplementedError("Implement fit_lasso_cd")


def kfold_cv_mse(
    X: np.ndarray,
    y: np.ndarray,
    fit_fn: Callable[[np.ndarray, np.ndarray], Tuple[np.ndarray, float]],
    k: int = 5,
) -> float:
    """
    Leakage-free K-fold cross-validation MSE:
    For each fold:
      1. Split into (X_tr, y_tr) and (X_val, y_val) deterministically (contiguous splits).
      2. Standardize X_tr using ONLY X_tr mean/std, apply same transform to X_val.
      3. Fit model with `w, b = fit_fn(X_tr_std, y_tr)`.
      4. Accumulate validation MSE on X_val_std.
    Return mean MSE across the k folds.
    """
    # TODO: implement leakage-free K-fold cross validation
    raise NotImplementedError("Implement kfold_cv_mse")
