"""
Unit 02 Reference Implementation: Ridge Regression, Coordinate Descent Lasso & K-Fold CV
"""
from __future__ import annotations

from typing import Callable, Tuple
import numpy as np


def soft_threshold(z: float, gamma: float) -> float:
    if z > gamma:
        return float(z - gamma)
    if z < -gamma:
        return float(z + gamma)
    return 0.0


def fit_ridge(X: np.ndarray, y: np.ndarray, lam: float) -> Tuple[np.ndarray, float]:
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    n, d = X.shape
    x_mean = np.mean(X, axis=0)
    y_mean = float(np.mean(y))
    Xc = X - x_mean
    yc = y - y_mean
    A = Xc.T @ Xc + (n * float(lam)) * np.eye(d, dtype=np.float64)
    w = np.linalg.solve(A, Xc.T @ yc)
    b = y_mean - float(x_mean @ w)
    return w, b


def fit_lasso_cd(
    X: np.ndarray,
    y: np.ndarray,
    lam: float,
    max_iter: int = 1000,
    tol: float = 1e-6,
) -> Tuple[np.ndarray, float]:
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    n, d = X.shape
    x_mean = np.mean(X, axis=0)
    y_mean = float(np.mean(y))
    Xc = X - x_mean
    yc = y - y_mean

    w = np.zeros(d, dtype=np.float64)
    residual = yc.copy()
    col_sq = np.sum(Xc ** 2, axis=0) / n

    for _ in range(max_iter):
        max_delta = 0.0
        for j in range(d):
            if col_sq[j] == 0.0:
                continue
            w_old = w[j]
            xj = Xc[:, j]
            # Partial residual r_(-j) = residual + x_j * w_old
            rho_j = float((xj @ residual) / n + col_sq[j] * w_old)
            w_new = soft_threshold(rho_j, float(lam)) / col_sq[j]
            delta = w_new - w_old
            if delta != 0.0:
                residual -= xj * delta
                w[j] = w_new
                if abs(delta) > max_delta:
                    max_delta = abs(delta)
        if max_delta < tol:
            break

    b = y_mean - float(x_mean @ w)
    return w, b


def kfold_cv_mse(
    X: np.ndarray,
    y: np.ndarray,
    fit_fn: Callable[[np.ndarray, np.ndarray], Tuple[np.ndarray, float]],
    k: int = 5,
) -> float:
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    n = X.shape[0]
    indices = np.arange(n)
    folds = np.array_split(indices, k)
    mses = []

    for i in range(k):
        val_idx = folds[i]
        tr_idx = np.concatenate([folds[j] for j in range(k) if j != i])
        X_tr, y_tr = X[tr_idx], y[tr_idx]
        X_val, y_val = X[val_idx], y[val_idx]

        mu = np.mean(X_tr, axis=0)
        sd = np.std(X_tr, axis=0)
        sd = np.where(sd == 0.0, 1.0, sd)
        X_tr_s = (X_tr - mu) / sd
        X_val_s = (X_val - mu) / sd

        w, b = fit_fn(X_tr_s, y_tr)
        preds = X_val_s @ w + b
        mses.append(float(np.mean((y_val - preds) ** 2)))

    return float(np.mean(mses))
