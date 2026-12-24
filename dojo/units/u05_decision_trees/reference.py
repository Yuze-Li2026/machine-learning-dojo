"""
Unit 05 Reference Implementation: CART Decision Tree Classifier
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple
import numpy as np


def gini_impurity(y: np.ndarray) -> float:
    y = np.asarray(y, dtype=np.int64)
    n = len(y)
    if n == 0:
        return 0.0
    _, counts = np.unique(y, return_counts=True)
    probs = counts / n
    return float(1.0 - np.sum(probs ** 2))


def entropy_impurity(y: np.ndarray) -> float:
    y = np.asarray(y, dtype=np.int64)
    n = len(y)
    if n == 0:
        return 0.0
    _, counts = np.unique(y, return_counts=True)
    probs = counts / n
    probs = probs[probs > 0]
    return float(-np.sum(probs * np.log2(probs)))


def _impurity_fn(criterion: str):
    if criterion == "gini":
        return gini_impurity
    if criterion == "entropy":
        return entropy_impurity
    raise ValueError(f"Unsupported criterion: {criterion!r}")


def find_best_split(
    X: np.ndarray,
    y: np.ndarray,
    criterion: str = "gini",
) -> Tuple[Optional[int], Optional[float], float]:
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.int64)
    n, d = X.shape
    if n < 2:
        return None, None, 0.0

    imp_fn = _impurity_fn(criterion)
    parent_imp = imp_fn(y)
    if parent_imp == 0.0:
        return None, None, 0.0

    best_feat: Optional[int] = None
    best_thr: Optional[float] = None
    best_gain = 0.0

    for j in range(d):
        col = X[:, j]
        uniq = np.unique(col)
        if len(uniq) < 2:
            continue
        midpoints = 0.5 * (uniq[:-1] + uniq[1:])
        for thr in midpoints:
            left_mask = col <= thr
            n_left = int(np.sum(left_mask))
            n_right = n - n_left
            if n_left == 0 or n_right == 0:
                continue
            child_imp = (n_left / n) * imp_fn(y[left_mask]) + (n_right / n) * imp_fn(y[~left_mask])
            gain = parent_imp - child_imp
            if gain > best_gain + 1e-12:
                best_gain = float(gain)
                best_feat = j
                best_thr = float(thr)

    return best_feat, best_thr, best_gain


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

    def _build(self, X: np.ndarray, y: np.ndarray, depth: int) -> TreeNode:
        imp_fn = _impurity_fn(self.criterion)
        vals, cnts = np.unique(y, return_counts=True)
        class_counts = {int(v): int(c) for v, c in zip(vals, cnts)}
        prediction = int(vals[int(np.argmax(cnts))])
        node = TreeNode(
            n_samples=int(len(y)),
            impurity=imp_fn(y),
            class_counts=class_counts,
            prediction=prediction,
        )

        if depth >= self.max_depth or len(y) < self.min_samples_split or node.impurity == 0.0:
            return node

        feat, thr, gain = find_best_split(X, y, criterion=self.criterion)
        if feat is None or thr is None or gain <= 0.0:
            return node

        left_mask = X[:, feat] <= thr
        node.feature = feat
        node.threshold = thr
        node.gain = gain
        node.left = self._build(X[left_mask], y[left_mask], depth + 1)
        node.right = self._build(X[~left_mask], y[~left_mask], depth + 1)
        return node

    def fit(self, X: np.ndarray, y: np.ndarray) -> "DecisionTreeClassifier":
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.int64)
        self.root_ = self._build(X, y, depth=0)
        return self

    def _predict_one(self, x: np.ndarray) -> int:
        node = self.root_
        if node is None:
            raise RuntimeError("DecisionTreeClassifier must be fitted before predict().")
        while not node.is_leaf:
            assert node.feature is not None and node.threshold is not None
            if x[node.feature] <= node.threshold:
                assert node.left is not None
                node = node.left
            else:
                assert node.right is not None
                node = node.right
        return node.prediction

    def predict(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        return np.array([self._predict_one(row) for row in X], dtype=np.int64)
