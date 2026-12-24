"""
Unit 06: Random Forests & Gradient Boosting Machines
Primary Sources:
  - Leo Breiman (2001), Random Forests, Machine Learning 45(1):5-32
  - Jerome H. Friedman (2001), Greedy Function Approximation: A Gradient Boosting Machine
  - ESL (Hastie, Tibshirani & Friedman, 2009), Chapters 10 & 15
  - UCI Wine Quality — Red Vinho Verde (ID 186, Cortez et al., 2009)

Implement RegressionTree, RandomForestRegressor, and GradientBoostingRegressor using NumPy only.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional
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


class RegressionTree:
    """CART Regression Tree minimizing Sum of Squared Errors (SSE) with quantile thresholds."""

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

    def fit(self, X: np.ndarray, y: np.ndarray) -> "RegressionTree":
        # TODO: build CART regression tree minimizing SSE and accumulate feature_importances_
        raise NotImplementedError("Implement RegressionTree.fit")

    def predict(self, X: np.ndarray) -> np.ndarray:
        # TODO: traverse self.root_ for each row of X
        raise NotImplementedError("Implement RegressionTree.predict")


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
        # TODO: fit n_estimators bootstrap RegressionTrees with feature subsampling
        raise NotImplementedError("Implement RandomForestRegressor.fit")

    def predict(self, X: np.ndarray) -> np.ndarray:
        # TODO: average predictions across all fitted trees
        raise NotImplementedError("Implement RandomForestRegressor.predict")

    def staged_predict(self, X: np.ndarray) -> List[np.ndarray]:
        """Return cumulative ensemble predictions after 1, 2, ..., n_estimators trees."""
        # TODO: return list of running mean prediction arrays
        raise NotImplementedError("Implement RandomForestRegressor.staged_predict")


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
        # TODO: initialize F = mean(y); iteratively fit RegressionTree on residual (y - F)
        # and update F += learning_rate * tree.predict(X), recording residual_stds_
        raise NotImplementedError("Implement GradientBoostingRegressor.fit")

    def staged_predict(self, X: np.ndarray) -> List[np.ndarray]:
        """Return list of predictions F_1(X), F_2(X), ..., F_M(X)."""
        # TODO: accumulate init_prediction_ + learning_rate * tree.predict(X)
        raise NotImplementedError("Implement GradientBoostingRegressor.staged_predict")

    def predict(self, X: np.ndarray) -> np.ndarray:
        staged = self.staged_predict(X)
        return staged[-1] if staged else np.full(X.shape[0], self.init_prediction_, dtype=np.float64)
