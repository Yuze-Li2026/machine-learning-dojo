"""
Unit 10: Modern Deep Optimization — SGD, Polyak Momentum, RMSProp, Adam & Cosine LR
Primary Sources:
  - B. T. Polyak (1964), Heavy-Ball Momentum
  - D. P. Kingma & J. Ba (2015), Adam, arXiv:1412.6980 (Algorithm 1)
  - I. Loshchilov & F. Hutter (2017), SGDR Cosine Annealing, arXiv:1608.03983 (Eq. 5)
  - G. Goh (2017), Why Momentum Really Works, Distill

All optimizers update `params` IN-PLACE given matching dict `grads` (same keys & shapes).
"""
from __future__ import annotations

import math
from typing import Dict
import numpy as np


class SGD:
    """Vanilla Stochastic Gradient Descent: theta <- theta - lr * g."""

    def __init__(self, lr: float = 0.05) -> None:
        self.lr = lr

    def step(self, params: Dict[str, np.ndarray], grads: Dict[str, np.ndarray]) -> None:
        # TODO: in-place parameter update params[k] -= self.lr * grads[k]
        raise NotImplementedError("Implement SGD.step")


class Momentum:
    """Polyak Heavy-Ball Momentum: v <- beta * v + g; theta <- theta - lr * v."""

    def __init__(self, lr: float = 0.05, beta: float = 0.9) -> None:
        self.lr = lr
        self.beta = beta
        self.v: Dict[str, np.ndarray] = {}

    def step(self, params: Dict[str, np.ndarray], grads: Dict[str, np.ndarray]) -> None:
        # TODO: initialize velocity buffer per parameter key if absent, update v and params in-place
        raise NotImplementedError("Implement Momentum.step")


class RMSProp:
    """RMSProp: s <- beta * s + (1 - beta) * g^2; theta <- theta - lr * g / (sqrt(s) + eps)."""

    def __init__(self, lr: float = 0.01, beta: float = 0.9, eps: float = 1e-8) -> None:
        self.lr = lr
        self.beta = beta
        self.eps = eps
        self.s: Dict[str, np.ndarray] = {}

    def step(self, params: Dict[str, np.ndarray], grads: Dict[str, np.ndarray]) -> None:
        # TODO: maintain exponential moving average of squared gradients and update params in-place
        raise NotImplementedError("Implement RMSProp.step")


class Adam:
    """
    Kingma & Ba (2015) Algorithm 1 — Adaptive Moment Estimation with bias correction:
        t <- t + 1
        m <- beta1 * m + (1 - beta1) * g
        v <- beta2 * v + (1 - beta2) * g^2
        m_hat = m / (1 - beta1^t)
        v_hat = v / (1 - beta2^t)
        theta <- theta - lr * m_hat / (sqrt(v_hat) + eps)
    """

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
        # TODO: increment self.t, update first/second moments, apply bias correction, update params in-place
        raise NotImplementedError("Implement Adam.step")


def cosine_annealing_lr(step: int, total_steps: int, lr_max: float, lr_min: float = 1e-4) -> float:
    """
    Loshchilov & Hutter (2017) Eq. (5):
        lr(t) = lr_min + 0.5 * (lr_max - lr_min) * (1 + cos(pi * clip(step / total_steps, 0, 1)))
    """
    # TODO: implement smooth cosine annealing learning rate schedule
    raise NotImplementedError("Implement cosine_annealing_lr")
