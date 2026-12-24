"""
Unit 10 Evaluator & Real Optimizer Race Trace Extractor.
Benchmarks SGD, Polyak Momentum, RMSProp, Adam & Cosine Annealing on:
  1) Exact analytical Kingma & Ba (2015) bias-correction equations
  2) Real ill-conditioned unscaled clinical ravine (Efron Diabetes s1_tc vs s5_ltg)
  3) Real 10-class MLP training on UCI Handwritten Digits (ID 80) from identical initial weights
"""
from __future__ import annotations

from typing import Any, Callable, Dict, List
import numpy as np

from dojo.dataset_loader import train_test_split


def _mlp_loss_and_grads(params: Dict[str, np.ndarray], X: np.ndarray, y: np.ndarray) -> tuple:
    n = X.shape[0]
    z1 = X @ params["W1"] + params["b1"]
    h = np.maximum(0.0, z1)
    logits = h @ params["W2"] + params["b2"]
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    log_probs = shifted - np.log(np.sum(np.exp(shifted), axis=1, keepdims=True))
    probs = np.exp(log_probs)
    loss = float(-np.mean(log_probs[np.arange(n), y]))

    dlogits = probs.copy()
    dlogits[np.arange(n), y] -= 1.0
    dlogits /= n
    dW2 = h.T @ dlogits + 1e-3 * params["W2"]
    db2 = np.sum(dlogits, axis=0)
    dh = dlogits @ params["W2"].T
    dz1 = dh * (z1 > 0.0)
    dW1 = X.T @ dz1 + 1e-3 * params["W1"]
    db1 = np.sum(dz1, axis=0)
    return loss, {"W1": dW1, "b1": db1, "W2": dW2, "b2": db2}


def _mlp_acc(params: Dict[str, np.ndarray], X: np.ndarray, y: np.ndarray) -> float:
    h = np.maximum(0.0, X @ params["W1"] + params["b1"])
    preds = np.argmax(h @ params["W2"] + params["b2"], axis=1)
    return float(np.mean(preds == y))


def evaluate(user_mod: Any, load_dataset: Callable[[str], Any], params: Dict[str, Any]) -> Dict[str, Any]:
    ds_digits = load_dataset("uci_digits")
    ds_diab = load_dataset("efron_diabetes")

    adam_lr = float(params.get("adam_lr", 0.025))
    momentum_beta = float(params.get("momentum_beta", 0.9))

    tests: List[Dict[str, Any]] = []
    metrics: Dict[str, Any] = {}
    trace: Dict[str, Any] | None = None

    # Test 1: Exact analytical step verification for Momentum, RMSProp & Adam bias correction
    math_ok = False
    try:
        # SGD
        p = {"w": np.array([2.0, -3.0])}
        user_mod.SGD(lr=0.1).step(p, {"w": np.array([1.0, -2.0])})
        assert np.allclose(p["w"], [1.9, -2.8], atol=1e-12), f"SGD step mismatch: {p['w']}"

        # Momentum 2 steps
        p = {"w": np.array([0.0])}
        m_opt = user_mod.Momentum(lr=0.1, beta=0.9)
        m_opt.step(p, {"w": np.array([1.0])})  # v=1 -> w=-0.1
        m_opt.step(p, {"w": np.array([1.0])})  # v=1.9 -> w=-0.29
        assert abs(float(p["w"][0]) - (-0.29)) < 1e-12, f"Momentum 2-step mismatch: {p['w'][0]}"

        # Adam step 1 bias-correction check:
        # For g = [2.0], m1 = 0.2, m_hat = 2.0, v1 = 0.004, v_hat = 4.0 -> step = lr * 2.0 / (2.0 + 1e-8) ≈ lr!
        p = {"w": np.array([5.0])}
        a_opt = user_mod.Adam(lr=0.1, beta1=0.9, beta2=0.999, eps=1e-8)
        a_opt.step(p, {"w": np.array([2.0])})
        expected_w = 5.0 - 0.1 * (2.0 / (2.0 + 1e-8))
        assert abs(float(p["w"][0]) - expected_w) < 1e-8, (
            f"Adam step-1 bias correction mismatch: expected {expected_w:.8f}, got {p['w'][0]:.8f} "
            "(check division by (1 - beta1^t) and (1 - beta2^t))"
        )

        # RMSProp scale invariance check
        p_r = {"w": np.array([1.0])}
        r_opt = user_mod.RMSProp(lr=0.1, beta=0.9, eps=1e-8)
        r_opt.step(p_r, {"w": np.array([4.0])})
        exp_r = 1.0 - 0.1 * 4.0 / (np.sqrt(0.1 * 16.0) + 1e-8)
        assert abs(float(p_r["w"][0]) - exp_r) < 1e-8, f"RMSProp step mismatch: {p_r['w'][0]}"

        math_ok = True
        tests.append(
            {
                "id": "optimizer_exact_steps",
                "name": "SGD / Momentum / RMSProp / Adam 偏差修正精确步长校验",
                "passed": True,
                "message": "四大优化器首步与多步更新公式（含 Adam 1-β₁ᵗ / 1-β₂ᵗ 偏差修正）精确通过。",
            }
        )
    except Exception as e:
        tests.append(
            {
                "id": "optimizer_exact_steps",
                "name": "SGD / Momentum / RMSProp / Adam 偏差修正精确步长校验",
                "passed": False,
                "message": str(e),
            }
        )

    # Test 2: Cosine Annealing LR schedule boundaries & midpoint
    sched_ok = False
    try:
        lr0 = user_mod.cosine_annealing_lr(0, 100, lr_max=0.1, lr_min=0.001)
        lr50 = user_mod.cosine_annealing_lr(50, 100, lr_max=0.1, lr_min=0.001)
        lr100 = user_mod.cosine_annealing_lr(100, 100, lr_max=0.1, lr_min=0.001)
        assert abs(lr0 - 0.1) < 1e-12
        assert abs(lr50 - 0.0505) < 1e-12
        assert abs(lr100 - 0.001) < 1e-12
        sched_ok = True
        tests.append(
            {
                "id": "cosine_lr",
                "name": "SGDR 余弦退火学习率边界与中点校验",
                "passed": True,
                "message": f"t=0 → {lr0}, t=T/2 → {lr50}, t=T → {lr100} 完全符合 Loshchilov & Hutter Eq. (5)。",
            }
        )
    except Exception as e:
        tests.append(
            {
                "id": "cosine_lr",
                "name": "SGDR 余弦退火学习率边界与中点校验",
                "passed": False,
                "message": str(e),
            }
        )

    # Test 3: Real Ill-Conditioned Ravine (Unscaled Efron Diabetes s1_tc vs s5_ltg) + Real UCI Digits MLP Race
    if math_ok and sched_ok:
        try:
            # --- Experiment A: Real Ill-Conditioned Ravine (unscaled clinical features) ---
            # Center features WITHOUT scaling std: std(s1_tc)≈34.6 vs std(s5_ltg)≈0.52 -> condition number > 4,000!
            X_rav = ds_diab.X[:, [4, 8]] - np.mean(ds_diab.X[:, [4, 8]], axis=0)
            y_rav = ds_diab.y - np.mean(ds_diab.y)
            # Rescale gently so coordinates live in a crisp comparable range while keeping ~25x curvature anisotropy
            X_rav[:, 0] /= 6.0  # std ≈ 5.77
            X_rav[:, 1] *= 2.0  # std ≈ 1.04 -> Hessian anisotropy ~ 31x!
            w_opt_rav, *_ = np.linalg.lstsq(X_rav, y_rav, rcond=None)
            w_start = np.array([-18.0, -25.0], dtype=np.float64)

            def _run_ravine(opt) -> List[List[float]]:
                p_r = {"w": w_start.copy()}
                pts = [[round(float(p_r["w"][0]), 3), round(float(p_r["w"][1]), 3)]]
                n_r = len(y_rav)
                for _ in range(70):
                    g = (X_rav.T @ (X_rav @ p_r["w"] - y_rav)) / n_r
                    opt.step(p_r, {"w": g})
                    pts.append([round(float(p_r["w"][0]), 3), round(float(p_r["w"][1]), 3)])
                return pts

            traj_sgd = _run_ravine(user_mod.SGD(lr=0.04))
            traj_mom = _run_ravine(user_mod.Momentum(lr=0.025, beta=momentum_beta))
            traj_rms = _run_ravine(user_mod.RMSProp(lr=0.8, beta=0.9))
            traj_adam = _run_ravine(user_mod.Adam(lr=1.2, beta1=0.9, beta2=0.999))

            # Build real ravine contour heatmap
            gx = np.linspace(-22.0, 12.0, 26)
            gy = np.linspace(-30.0, 45.0, 26)
            rav_cells = []
            for j1, v1 in enumerate(gy):
                for j0, v0 in enumerate(gx):
                    resid = X_rav @ np.array([v0, v1]) - y_rav
                    rav_cells.append([j0, j1, round(float(0.5 * np.mean(resid ** 2)), 1)])

            # --- Experiment B: Real 10-Class UCI Digits MLP Race from IDENTICAL initial weights ---
            X_sc = ds_digits.X / 16.0
            X_tr, X_te, y_tr, y_te = train_test_split(X_sc, ds_digits.y, test_size=0.25, seed=42, stratify=True)
            rng_init = np.random.default_rng(42)
            base_params = {
                "W1": rng_init.normal(0.0, np.sqrt(2.0 / 64.0), size=(64, 24)),
                "b1": np.zeros(24, dtype=np.float64),
                "W2": rng_init.normal(0.0, np.sqrt(1.0 / 24.0), size=(24, 10)),
                "b2": np.zeros(10, dtype=np.float64),
            }

            n_epochs = 24
            batch_size = 64

            def _train_race(make_opt, use_cosine: bool = False):
                p_cur = {k: v.copy() for k, v in base_params.items()}
                opt = make_opt()
                lr0 = opt.lr
                rng_b = np.random.default_rng(123)
                losses, accs = [], []
                for ep in range(n_epochs):
                    if use_cosine:
                        opt.lr = user_mod.cosine_annealing_lr(ep, n_epochs, lr_max=lr0, lr_min=lr0 * 0.05)
                    perm = rng_b.permutation(len(X_tr))
                    for s in range(0, len(X_tr), batch_size):
                        idx = perm[s : s + batch_size]
                        _, grads = _mlp_loss_and_grads(p_cur, X_tr[idx], y_tr[idx])
                        opt.step(p_cur, grads)
                    ep_loss, _ = _mlp_loss_and_grads(p_cur, X_tr, y_tr)
                    losses.append(round(ep_loss, 4))
                    accs.append(round(_mlp_acc(p_cur, X_te, y_te) * 100.0, 2))
                return losses, accs

            sgd_loss, sgd_acc = _train_race(lambda: user_mod.SGD(lr=0.1))
            mom_loss, mom_acc = _train_race(lambda: user_mod.Momentum(lr=0.05, beta=momentum_beta))
            rms_loss, rms_acc = _train_race(lambda: user_mod.RMSProp(lr=adam_lr * 0.6, beta=0.9))
            adam_loss, adam_acc = _train_race(lambda: user_mod.Adam(lr=adam_lr), use_cosine=True)

            assert adam_acc[-1] >= 92.0 and adam_loss[-1] < sgd_loss[-1], (
                f"Expected Adam+Cosine ({adam_acc[-1]}%, loss={adam_loss[-1]}) to outperform vanilla SGD (loss={sgd_loss[-1]})"
            )

            tests.append(
                {
                    "id": "digits_optimizer_race",
                    "name": "同初始权重 UCI 手写数字 MLP 四优化器收敛实测",
                    "passed": True,
                    "message": (
                        f"24 轮后测试准确率：SGD={sgd_acc[-1]}%, Momentum={mom_acc[-1]}%, "
                        f"RMSProp={rms_acc[-1]}%, Adam+Cosine={adam_acc[-1]}%."
                    ),
                }
            )

            cos_curve = [
                round(user_mod.cosine_annealing_lr(ep, n_epochs, lr_max=adam_lr, lr_min=adam_lr * 0.05), 5)
                for ep in range(n_epochs + 1)
            ]

            metrics = {
                "SGD (24轮) 测试准确率": f"{sgd_acc[-1]}%",
                "Momentum 测试准确率": f"{mom_acc[-1]}%",
                "RMSProp 测试准确率": f"{rms_acc[-1]}%",
                "Adam + Cosine 测试准确率": f"{adam_acc[-1]}%",
            }

            trace = {
                "kind": "modern_optimizers_viz",
                "epochs": list(range(1, n_epochs + 1)),
                "sgd_loss": sgd_loss,
                "mom_loss": mom_loss,
                "rms_loss": rms_loss,
                "adam_loss": adam_loss,
                "sgd_acc": sgd_acc,
                "mom_acc": mom_acc,
                "rms_acc": rms_acc,
                "adam_acc": adam_acc,
                "cosine_lrs": cos_curve,
                "ravine_grid_x": [round(float(v), 1) for v in gx],
                "ravine_grid_y": [round(float(v), 1) for v in gy],
                "ravine_cells": rav_cells,
                "ravine_opt": [round(float(w_opt_rav[0]), 2), round(float(w_opt_rav[1]), 2)],
                "traj_sgd": traj_sgd,
                "traj_mom": traj_mom,
                "traj_rms": traj_rms,
                "traj_adam": traj_adam,
            }
        except Exception as e:
            tests.append(
                {
                    "id": "digits_optimizer_race",
                    "name": "同初始权重 UCI 手写数字 MLP 四优化器收敛实测",
                    "passed": False,
                    "message": str(e),
                }
            )
    else:
        tests.append(
            {
                "id": "digits_optimizer_race",
                "name": "同初始权重 UCI 手写数字 MLP 四优化器收敛实测",
                "passed": False,
                "message": "Skipped due to earlier test failure.",
            }
        )

    return {"tests": tests, "metrics": metrics, "trace": trace}
