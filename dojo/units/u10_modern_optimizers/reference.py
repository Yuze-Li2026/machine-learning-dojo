"""
Unit 10 Reference Implementation: SGD, Polyak Momentum, RMSProp, Adam & Cosine Annealing LR
"""
from __future__ import annotations

import math
from typing import Dict
import numpy as np


class SGD:
    """Vanilla Stochastic Gradient Descent."""

    def __init__(self, lr: float = 0.05) -> None:
        self.lr = lr

    def step(self, params: Dict[str, np.ndarray], grads: Dict[str, np.ndarray]) -> None:
        for k, p in params.items():
            p -= self.lr * grads[k]


class Momentum:
    """Polyak Heavy-Ball Momentum."""

    def __init__(self, lr: float = 0.05, beta: float = 0.9) -> None:
        self.lr = lr
        self.beta = beta
        self.v: Dict[str, np.ndarray] = {}

    def step(self, params: Dict[str, np.ndarray], grads: Dict[str, np.ndarray]) -> None:
        for k, p in params.items():
            g = grads[k]
            if k not in self.v:
                self.v[k] = np.zeros_like(p, dtype=np.float64)
            self.v[k] = self.beta * self.v[k] + g
            p -= self.lr * self.v[k]


class RMSProp:
    """RMSProp adaptive per-parameter step scaling."""

    def __init__(self, lr: float = 0.01, beta: float = 0.9, eps: float = 1e-8) -> None:
        self.lr = lr
        self.beta = beta
        self.eps = eps
        self.s: Dict[str, np.ndarray] = {}

    def step(self, params: Dict[str, np.ndarray], grads: Dict[str, np.ndarray]) -> None:
        for k, p in params.items():
            g = grads[k]
            if k not in self.s:
                self.s[k] = np.zeros_like(p, dtype=np.float64)
            self.s[k] = self.beta * self.s[k] + (1.0 - self.beta) * (g ** 2)
            p -= self.lr * g / (np.sqrt(self.s[k]) + self.eps)


class Adam:
    """Kingma & Ba (2015) Algorithm 1 — Adaptive Moment Estimation with bias correction."""

    def __init__(
        self,
        lr: float = 0.02,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
    ) -> None:
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.t: int = 0
        self.m: Dict[str, np.ndarray] = {}
        self.v: Dict[str, np.ndarray] = {}

    def step(self, params: Dict[str, np.ndarray], grads: Dict[str, np.ndarray]) -> None:
        self.t += 1
        bc1 = 1.0 - (self.beta1 ** self.t)
        bc2 = 1.0 - (self.beta2 ** self.t)
        for k, p in params.items():
            g = grads[k]
            if k not in self.m:
                self.m[k] = np.zeros_like(p, dtype=np.float64)
                self.v[k] = np.zeros_like(p, dtype=np.float64)
            self.m[k] = self.beta1 * self.m[k] + (1.0 - self.beta1) * g
            self.v[k] = self.beta2 * self.v[k] + (1.0 - self.beta2) * (g ** 2)
            m_hat = self.m[k] / bc1
            v_hat = self.v[k] / bc2
            p -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)


def cosine_annealing_lr(step: int, total_steps: int, lr_max: float, lr_min: float = 1e-4) -> float:
    if total_steps <= 0:
        return float(lr_max)
    progress = min(1.0, max(0.0, float(step) / float(total_steps)))
    return float(lr_min + 0.5 * (lr_max - lr_min) * (1.0 + math.cos(math.pi * progress)))
