"""
Unit 09 Evaluator & Real Autograd DAG + MLP Receptive Fields Trace Extractor.
Runs on UCI Optical Recognition of Handwritten Digits (ID 80).
"""
from __future__ import annotations

from typing import Any, Callable, Dict, List
import numpy as np

from dojo.dataset_loader import train_test_split


def _extract_dag(root: Any) -> Dict[str, Any]:
    nodes_list: List[Dict[str, Any]] = []
    edges_list: List[Dict[str, str]] = []
    id_map: Dict[int, str] = {}

    def walk(v: Any) -> str:
        vid = id(v)
        if vid in id_map:
            return id_map[vid]
        nid = f"n{len(id_map)}"
        id_map[vid] = nid
        for child in getattr(v, "_prev", ()):
            cid = walk(child)
            edges_list.append({"source": cid, "target": nid})
        nodes_list.append(
            {
                "id": nid,
                "label": getattr(v, "label", "") or getattr(v, "_op", "") or "val",
                "op": getattr(v, "_op", ""),
                "data": round(float(v.data), 4),
                "grad": round(float(v.grad), 4),
            }
        )
        return nid

    walk(root)
    return {"nodes": nodes_list, "edges": edges_list}


def evaluate(user_mod: Any, load_dataset: Callable[[str], Any], params: Dict[str, Any]) -> Dict[str, Any]:
    ds = load_dataset("uci_digits")
    # Scale real pixel intensities [0, 16] -> [0, 1]
    X_scaled = ds.X / 16.0
    X_tr, X_te, y_tr, y_te = train_test_split(X_scaled, ds.y, test_size=0.25, seed=42, stratify=True)

    hidden_dim = int(params.get("hidden_dim", 32))
    lr = float(params.get("lr", 0.2))

    tests: List[Dict[str, Any]] = []
    metrics: Dict[str, Any] = {}
    trace: Dict[str, Any] | None = None
    dag_trace: Dict[str, Any] | None = None

    # Test 1: Scalar Autograd DAG with fan-out gradient accumulation (+=)
    autograd_ok = False
    try:
        V = user_mod.Value
        x1 = V(2.0, label="x₁")
        w1 = V(-0.5, label="w₁")
        x2 = V(3.0, label="x₂")
        w2 = V(1.5, label="w₂")
        b = V(0.5, label="b")

        p1 = x1 * w1
        p1.label = "x₁·w₁"
        p2 = x2 * w2
        p2.label = "x₂·w₂"
        s1 = p1 + p2
        s1.label = "Σwx"
        z = s1 + b
        z.label = "z"
        a = z.relu()
        a.label = "ReLU(z)"
        # Fan-out reuse of x1 to verify += accumulation!
        out = (a * x1) + a
        out.label = "L = a·x₁ + a"
        out.backward()

        # Analytical check: z = 2*(-0.5) + 3*(1.5) + 0.5 = 4.0 > 0 -> a = 4.0, L = 4*2 + 4 = 12.0
        # dL/da = x1 + 1 = 3.0; dL/dx1 = a + (dL/da)*w1 = 4.0 + 3.0*(-0.5) = 2.5
        # dL/dw1 = 3.0 * 2.0 = 6.0; dL/dw2 = 3.0 * 3.0 = 9.0; dL/db = 3.0
        assert abs(out.data - 12.0) < 1e-10, f"Forward output mismatch: {out.data}"
        assert abs(x1.grad - 2.5) < 1e-10, f"Fan-out gradient x1.grad should be 2.5 (check += accumulation), got {x1.grad}"
        assert abs(w1.grad - 6.0) < 1e-10, f"w1.grad expected 6.0, got {w1.grad}"
        assert abs(w2.grad - 9.0) < 1e-10, f"w2.grad expected 9.0, got {w2.grad}"
        assert abs(b.grad - 3.0) < 1e-10, f"b.grad expected 3.0, got {b.grad}"

        # Also check Dead ReLU branch gives 0 gradient
        neg = V(-3.0)
        dead = neg.relu()
        dead.backward()
        assert abs(neg.grad) < 1e-12, f"Dead ReLU grad should be 0.0, got {neg.grad}"

        dag_trace = _extract_dag(out)
        autograd_ok = True
        tests.append(
            {
                "id": "autograd_dag",
                "name": "标量 Autograd DAG 拓扑反向传播与扇出累加校验",
                "passed": True,
                "message": "多分支扇出节点 ∂L/∂x₁ = 2.5000 精确累加，ReLU 死区门控梯度为 0。",
            }
        )
    except Exception as e:
        tests.append(
            {
                "id": "autograd_dag",
                "name": "标量 Autograd DAG 拓扑反向传播与扇出累加校验",
                "passed": False,
                "message": str(e),
            }
        )

    # Test 2: Softmax Cross-Entropy numerical stability & gradient check
    sce_ok = False
    try:
        rng = np.random.default_rng(7)
        logits_big = rng.normal(0.0, 2.0, size=(12, 10)) + 1000.0
        y_small = rng.integers(0, 10, size=12)
        loss, dlogits = user_mod.softmax_cross_entropy_and_grad(logits_big, y_small)
        assert np.isfinite(loss) and np.all(np.isfinite(dlogits)), "Softmax CE overflowed at logits ~ 1000"

        eps = 1e-6
        num_grad = np.zeros_like(logits_big)
        for i in range(logits_big.shape[0]):
            for j in range(logits_big.shape[1]):
                lp_mat = logits_big.copy()
                lm_mat = logits_big.copy()
                lp_mat[i, j] += eps
                lm_mat[i, j] -= eps
                lp, _ = user_mod.softmax_cross_entropy_and_grad(lp_mat, y_small)
                lm, _ = user_mod.softmax_cross_entropy_and_grad(lm_mat, y_small)
                num_grad[i, j] = (lp - lm) / (2 * eps)
        rel_err = float(np.linalg.norm(dlogits - num_grad) / (np.linalg.norm(num_grad) + 1e-12))
        assert rel_err < 1e-6, f"Softmax CE dlogits mismatch: rel_err={rel_err:.2e}"
        sce_ok = True
        tests.append(
            {
                "id": "softmax_ce",
                "name": "数值稳定 Softmax 交叉熵损失与梯度校验",
                "passed": True,
                "message": f"logits + 1000 无上溢，梯度相对误差={rel_err:.2e}.",
            }
        )
    except Exception as e:
        tests.append(
            {
                "id": "softmax_ce",
                "name": "数值稳定 Softmax 交叉熵损失与梯度校验",
                "passed": False,
                "message": str(e),
            }
        )

    # Test 3: MLP analytical backprop numerical gradient check
    bp_ok = False
    if sce_ok:
        try:
            mlp_chk = user_mod.MLPClassifier(hidden_dim=8, weight_decay=1e-2, seed=11)
            rng = np.random.default_rng(11)
            mlp_chk.W1_ = rng.normal(0.0, 0.3, size=(64, 8))
            mlp_chk.b1_ = np.zeros(8)
            mlp_chk.W2_ = rng.normal(0.0, 0.3, size=(8, 10))
            mlp_chk.b2_ = np.zeros(10)
            Xb, yb = X_tr[:16], y_tr[:16]
            logits, cache = mlp_chk.forward_cache(Xb)
            _, dlogits = user_mod.softmax_cross_entropy_and_grad(logits, yb)
            grads = mlp_chk.backward(cache, dlogits)

            def _full_loss() -> float:
                lg, _ = mlp_chk.forward_cache(Xb)
                ce, _ = user_mod.softmax_cross_entropy_and_grad(lg, yb)
                reg = 0.5 * mlp_chk.weight_decay * (
                    float(np.sum(mlp_chk.W1_ ** 2)) + float(np.sum(mlp_chk.W2_ ** 2))
                )
                return ce + reg

            eps = 1e-6
            max_rel = 0.0
            for pname, gkey in (("W1_", "dW1"), ("W2_", "dW2")):
                P = getattr(mlp_chk, pname)
                G = grads[gkey]
                for _ in range(12):
                    r = int(rng.integers(0, P.shape[0]))
                    c = int(rng.integers(0, P.shape[1]))
                    orig = P[r, c]
                    P[r, c] = orig + eps
                    lp = _full_loss()
                    P[r, c] = orig - eps
                    lm = _full_loss()
                    P[r, c] = orig
                    num = (lp - lm) / (2 * eps)
                    rel = abs(float(G[r, c]) - num) / (abs(num) + abs(float(G[r, c])) + 1e-8)
                    max_rel = max(max_rel, rel)
            assert max_rel < 1e-5, f"MLP analytical backprop mismatch: max_rel={max_rel:.2e}"
            bp_ok = True
            tests.append(
                {
                    "id": "mlp_grad_check",
                    "name": "两层 MLP 矩阵级解析反向传播数值校验",
                    "passed": True,
                    "message": f"W₁ 与 W₂ 随机坐标数值梯度检查最大相对误差={max_rel:.2e} (<1e-5).",
                }
            )
        except Exception as e:
            tests.append(
                {
                    "id": "mlp_grad_check",
                    "name": "两层 MLP 矩阵级解析反向传播数值校验",
                    "passed": False,
                    "message": str(e),
                }
            )
    else:
        tests.append(
            {
                "id": "mlp_grad_check",
                "name": "两层 MLP 矩阵级解析反向传播数值校验",
                "passed": False,
                "message": "Skipped because softmax_cross_entropy_and_grad failed.",
            }
        )

    # Test 4: Train MLP on real UCI Digits (1,797 real NIST bitmaps)
    if bp_ok:
        try:
            mlp = user_mod.MLPClassifier(
                hidden_dim=hidden_dim, lr=lr, epochs=45, batch_size=64, weight_decay=1e-3, seed=42
            )
            mlp.fit(X_tr, y_tr)
            tr_acc = float(np.mean(mlp.predict(X_tr) == y_tr))
            probs_te = mlp.predict_proba(X_te)
            preds_te = np.argmax(probs_te, axis=1)
            te_acc = float(np.mean(preds_te == y_te))
            assert te_acc >= 0.92, f"Expected MLP test accuracy >= 92% on UCI Digits, got {te_acc * 100:.2f}%"

            tests.append(
                {
                    "id": "digits_mlp_acc",
                    "name": "UCI 1,797 例真实手写数字十分类泛化校验",
                    "passed": True,
                    "message": f"训练集准确率={tr_acc * 100:.2f}%, 测试集准确率={te_acc * 100:.2f}% (基准 ≥92%).",
                }
            )

            # Extract top-12 highest-norm learned 8x8 first-layer receptive fields
            col_norms = np.linalg.norm(mlp.W1_, axis=0)
            top_units = np.argsort(-col_norms)[: min(12, hidden_dim)]
            filters = [
                {
                    "unit": int(u),
                    "norm": round(float(col_norms[u]), 3),
                    "grid": [[round(float(v), 3) for v in row] for row in mlp.W1_[:, u].reshape(8, 8)],
                }
                for u in top_units
            ]

            # Sample 10 test digits (one per digit class 0..9) with real softmax predictions
            sample_preds = []
            for d in range(10):
                idxs = np.where(y_te == d)[0]
                if len(idxs) == 0:
                    continue
                idx = int(idxs[0])
                pred_c = int(preds_te[idx])
                conf = float(probs_te[idx, pred_c])
                sample_preds.append(
                    {
                        "true_label": d,
                        "pred_label": pred_c,
                        "confidence": round(conf * 100.0, 1),
                        "correct": pred_c == d,
                        "grid": [[round(float(v * 16.0), 1) for v in row] for row in X_te[idx].reshape(8, 8)],
                    }
                )

            metrics = {
                "训练集准确率": f"{tr_acc * 100:.2f}%",
                "测试集准确率 (10类)": f"{te_acc * 100:.2f}%",
                "最终交叉熵损失": round(float(mlp.loss_history_[-1]), 4),
                "可训练参数量": int(64 * hidden_dim + hidden_dim + hidden_dim * 10 + 10),
            }

            trace = {
                "kind": "neural_backprop_dag",
                "hidden_dim": hidden_dim,
                "lr": lr,
                "dag": dag_trace,
                "epochs": list(range(1, len(mlp.loss_history_) + 1)),
                "loss_history": [round(float(v), 4) for v in mlp.loss_history_],
                "grad_norm_w1": [round(float(v), 4) for v in mlp.grad_norm_w1_],
                "grad_norm_w2": [round(float(v), 4) for v in mlp.grad_norm_w2_],
                "filters": filters,
                "sample_predictions": sample_preds,
            }
        except Exception as e:
            tests.append(
                {
                    "id": "digits_mlp_acc",
                    "name": "UCI 1,797 例真实手写数字十分类泛化校验",
                    "passed": False,
                    "message": str(e),
                }
            )
    else:
        tests.append(
            {
                "id": "digits_mlp_acc",
                "name": "UCI 1,797 例真实手写数字十分类泛化校验",
                "passed": False,
                "message": "Skipped because MLP backprop check failed.",
            }
        )

    # Even if MLP failed, expose DAG trace if Value autograd succeeded so learner can inspect it!
    if trace is None and dag_trace is not None:
        trace = {
            "kind": "neural_backprop_dag",
            "hidden_dim": hidden_dim,
            "lr": lr,
            "dag": dag_trace,
            "epochs": [],
            "loss_history": [],
            "grad_norm_w1": [],
            "grad_norm_w2": [],
            "filters": [],
            "sample_predictions": [],
        }

    return {"tests": tests, "metrics": metrics, "trace": trace}
