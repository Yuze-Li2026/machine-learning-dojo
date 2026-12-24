"""
Unit 06 Reference Implementation: RegressionTree, RandomForestRegressor & GradientBoostingRegressor
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple
import numpy as np


@dataclass
class RegNode:
    value: float
    n_samples: int
    feature: Optional[int] = None
    threshold: Optional[float] = None
    gain: float = 0.0
    left: Optional["RegNode"] = None
    right: Optional["RegNode"] = None


def _sse(y: np.ndarray) -> float:
    if len(y) == 0:
        return 0.0
    diff = y - np.mean(y)
    return float(diff @ diff)


class RegressionTree:
    """CART Regression Tree minimizing Sum of Squared Errors (SSE) with quantile candidate splits."""

    def __init__(
        self,
        max_depth: int = 3,
        min_samples_split: int = 6,
        max_features: Optional[int] = None,
        max_thresholds: int = 16,
        rng: Optional[np.random.Generator] = None,
    ) -> None:
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.max_features = max_features
        self.max_thresholds = max_thresholds
        self.rng = rng if rng is not None else np.random.default_rng(42)
        self.root_: Optional[RegNode] = None
        self.feature_importances_: Optional[np.ndarray] = None

    def _best_split(self, X: np.ndarray, y: np.ndarray) -> Tuple[Optional[int], Optional[float], float]:
        n, d = X.shape
        parent_sse = _sse(y)
        if parent_sse <= 1e-12:
            return None, None, 0.0

        if self.max_features is not None and self.max_features < d:
            feat_indices = self.rng.choice(d, size=self.max_features, replace=False)
        else:
            feat_indices = np.arange(d)

        best_feat: Optional[int] = None
        best_thr: Optional[float] = None
        best_gain = 0.0

        for j in feat_indices:
            col = X[:, j]
            c_min, c_max = float(np.min(col)), float(np.max(col))
            if c_max - c_min <= 1e-12:
                continue
            qs = np.linspace(0.08, 0.92, self.max_thresholds)
            thresholds = np.unique(np.quantile(col, qs))
            # Vectorized SSE evaluation across ALL thresholds simultaneously (zero inner Python loop!)
            left_masks = col[:, None] <= thresholds[None, :]  # (n, T)
            n_l = np.sum(left_masks, axis=0)
            n_r = n - n_l
            valid = (n_l >= 2) & (n_r >= 2)
            if not np.any(valid):
                continue
            sum_y = float(np.sum(y))
            sum_y2 = float(np.sum(y ** 2))
            sum_l = y @ left_masks
            sum_r = sum_y - sum_l
            # SSE(left) + SSE(right) = sum_y2 - (sum_l^2 / n_l + sum_r^2 / n_r)
            # Gain = parent_sse - (SSE_l + SSE_r) = (sum_l^2 / n_l + sum_r^2 / n_r) - sum_y^2 / n
            scores = np.full(len(thresholds), -1.0, dtype=np.float64)
            scores[valid] = (
                (sum_l[valid] ** 2) / n_l[valid] + (sum_r[valid] ** 2) / n_r[valid]
            ) - (sum_y ** 2) / n
            idx_best = int(np.argmax(scores))
            gain = float(scores[idx_best])
            if gain > best_gain + 1e-12:
                best_gain = gain
                best_feat = int(j)
                best_thr = float(thresholds[idx_best])

        return best_feat, best_thr, best_gain

    def _build(self, X: np.ndarray, y: np.ndarray, depth: int, importances: np.ndarray) -> RegNode:
        node = RegNode(value=float(np.mean(y)), n_samples=int(len(y)))
        if depth >= self.max_depth or len(y) < self.min_samples_split:
            return node
        feat, thr, gain = self._best_split(X, y)
        if feat is None or thr is None or gain <= 1e-9:
            return node
        importances[feat] += gain
        mask = X[:, feat] <= thr
        node.feature = feat
        node.threshold = thr
        node.gain = gain
        node.left = self._build(X[mask], y[mask], depth + 1, importances)
        node.right = self._build(X[~mask], y[~mask], depth + 1, importances)
        return node

    def fit(self, X: np.ndarray, y: np.ndarray) -> "RegressionTree":
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        imp = np.zeros(X.shape[1], dtype=np.float64)
        self.root_ = self._build(X, y, 0, imp)
        total = float(np.sum(imp))
        self.feature_importances_ = imp / total if total > 0 else imp
        return self

    def _predict_one(self, x: np.ndarray) -> float:
        node = self.root_
        assert node is not None
        while node.feature is not None and node.threshold is not None:
            if x[node.feature] <= node.threshold:
                assert node.left is not None
                node = node.left
            else:
                assert node.right is not None
                node = node.right
        return node.value

    def predict(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        return np.array([self._predict_one(row) for row in X], dtype=np.float64)


class RandomForestRegressor:
    """Breiman (2001) Random Forest: bootstrap sampling + per-node feature subsampling."""

    def __init__(
        self,
        n_estimators: int = 20,
        max_depth: int = 5,
        max_features: Optional[int] = None,
        seed: int = 42,
    ) -> None:
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.max_features = max_features
        self.seed = seed
        self.trees_: List[RegressionTree] = []
        self.feature_importances_: Optional[np.ndarray] = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "RandomForestRegressor":
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        n, d = X.shape
        mf = self.max_features if self.max_features is not None else max(1, int(round(d / 3)))
        rng = np.random.default_rng(self.seed)
        self.trees_ = []
        imp = np.zeros(d, dtype=np.float64)

        for _ in range(self.n_estimators):
            idx = rng.integers(0, n, size=n)
            tree_rng = np.random.default_rng(int(rng.integers(0, 1_000_000)))
            tree = RegressionTree(max_depth=self.max_depth, max_features=mf, rng=tree_rng)
            tree.fit(X[idx], y[idx])
            self.trees_.append(tree)
            if tree.feature_importances_ is not None:
                imp += tree.feature_importances_

        total = float(np.sum(imp))
        self.feature_importances_ = imp / total if total > 0 else imp
        return self

    def staged_predict(self, X: np.ndarray) -> List[np.ndarray]:
        X = np.asarray(X, dtype=np.float64)
        acc = np.zeros(X.shape[0], dtype=np.float64)
        out: List[np.ndarray] = []
        for i, tree in enumerate(self.trees_, start=1):
            acc += tree.predict(X)
            out.append(acc / i)
        return out

    def predict(self, X: np.ndarray) -> np.ndarray:
        staged = self.staged_predict(X)
        return staged[-1] if staged else np.zeros(X.shape[0], dtype=np.float64)


class GradientBoostingRegressor:
    """Friedman (2001) Stagewise Gradient Boosting for squared error loss."""

    def __init__(
        self,
        n_estimators: int = 24,
        learning_rate: float = 0.15,
        max_depth: int = 3,
        seed: int = 42,
    ) -> None:
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.seed = seed
        self.init_prediction_: float = 0.0
        self.trees_: List[RegressionTree] = []
        self.residual_stds_: List[float] = []
        self.feature_importances_: Optional[np.ndarray] = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "GradientBoostingRegressor":
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        d = X.shape[1]
        self.init_prediction_ = float(np.mean(y))
        F = np.full(X.shape[0], self.init_prediction_, dtype=np.float64)
        self.trees_ = []
        self.residual_stds_ = [float(np.std(y - F))]
        imp = np.zeros(d, dtype=np.float64)
        rng = np.random.default_rng(self.seed)

        for _ in range(self.n_estimators):
            residuals = y - F
            tree = RegressionTree(
                max_depth=self.max_depth,
                max_features=None,
                rng=np.random.default_rng(int(rng.integers(0, 1_000_000))),
            )
            tree.fit(X, residuals)
            F = F + self.learning_rate * tree.predict(X)
            self.trees_.append(tree)
            self.residual_stds_.append(float(np.std(y - F)))
            if tree.feature_importances_ is not None:
                imp += tree.feature_importances_

        total = float(np.sum(imp))
        self.feature_importances_ = imp / total if total > 0 else imp
        return self

    def staged_predict(self, X: np.ndarray) -> List[np.ndarray]:
        X = np.asarray(X, dtype=np.float64)
        F = np.full(X.shape[0], self.init_prediction_, dtype=np.float64)
        out: List[np.ndarray] = []
        for tree in self.trees_:
            F = F + self.learning_rate * tree.predict(X)
            out.append(F.copy())
        return out

    def predict(self, X: np.ndarray) -> np.ndarray:
        staged = self.staged_predict(X)
        return staged[-1] if staged else np.full(X.shape[0], self.init_prediction_, dtype=np.float64)
