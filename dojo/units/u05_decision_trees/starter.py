"""
Unit 05: CART Decision Trees & Impurity Splitting
Primary Sources:
  - Breiman, Friedman, Olshen & Stone (1984), Classification and Regression Trees
  - ISLP (James et al., 2023), Chapter 8.1
  - ESL (Hastie, Tibshirani & Friedman, 2009), Chapter 9.2
  - UCI Wine Cultivar Dataset (ID 109)

Implement the core CART modules below using NumPy only.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import numpy as np


def gini_impurity(y: np.ndarray) -> float:
    """Compute Gini impurity: 1 - sum_k p_k^2. Return 0.0 for empty y."""
    # TODO: implement Gini impurity
    raise NotImplementedError("Implement gini_impurity")


def entropy_impurity(y: np.ndarray) -> float:
    """Compute Shannon entropy (base 2): -sum_{p_k > 0} p_k * log2(p_k). Return 0.0 for empty y."""
    # TODO: implement Shannon entropy
    raise NotImplementedError("Implement entropy_impurity")


def find_best_split(
    X: np.ndarray,
    y: np.ndarray,
    criterion: str = "gini",
) -> Tuple[Optional[int], Optional[float], float]:
    """
    Exhaustively search all features and midpoint thresholds between sorted unique values
    to maximize weighted impurity decrease:
        gain = I(y) - (n_left / n) * I(y_left) - (n_right / n) * I(y_right)

    Returns:
        (best_feature, best_threshold, best_gain)
        If no valid split yields positive gain, return (None, None, 0.0).
    """
    # TODO: search features and midpoint thresholds for highest impurity decrease
    raise NotImplementedError("Implement find_best_split")


@dataclass
class TreeNode:
    n_samples: int
    impurity: float
    class_counts: Dict[int, int]
    prediction: int
    feature: Optional[int] = None
    threshold: Optional[float] = None
    gain: float = 0.0
    left: Optional["TreeNode"] = None
    right: Optional["TreeNode"] = None

    @property
    def is_leaf(self) -> bool:
        return self.feature is None


class DecisionTreeClassifier:
    def __init__(
        self,
        max_depth: int = 4,
        min_samples_split: int = 2,
        criterion: str = "gini",
    ) -> None:
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.criterion = criterion
        self.root_: Optional[TreeNode] = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "DecisionTreeClassifier":
        # TODO: recursively build TreeNode starting from depth 0
        raise NotImplementedError("Implement DecisionTreeClassifier.fit")

    def predict(self, X: np.ndarray) -> np.ndarray:
        # TODO: route each sample x in X down self.root_ to a leaf prediction
        raise NotImplementedError("Implement DecisionTreeClassifier.predict")
