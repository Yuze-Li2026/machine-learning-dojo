"""
Unit 11 Evaluator & Real CNN Kernel / Feature Map Trace Extractor.
Runs on UCI Optical Recognition of Handwritten Digits (ID 80, reshaped to N x 1 x 8 x 8).
"""
from __future__ import annotations

from typing import Any, Callable, Dict, List
import numpy as np

from dojo.dataset_loader import train_test_split


def evaluate(user_mod: Any, load_dataset: Callable[[str], Any], params: Dict[str, Any]) -> Dict[str, Any]:
    ds = load_dataset("uci_digits")
    X_img = (ds.X / 16.0).reshape(-1, 1, 8, 8)
    X_tr, X_te, y_tr, y_te = train_test_split(X_img, ds.y, test_size=0.25, seed=42, stratify=True)

    n_filters = int(params.get("n_filters", 6))
    inspect_digit = int(params.get("inspect_digit", 3)) % 10

    tests: List[Dict[str, Any]] = []
    metrics: Dict[str, Any] = {}
    trace: Dict[str, Any] | None = None

    # Test 1: Conv2D forward & exact analytical backward numerical gradient check
    conv_ok = False
    try:
        rng = np.random.default_rng(1998)
        Xc = rng.normal(0.0, 1.0, size=(3, 2, 6, 6))
        Wc = rng.normal(0.0, 0.5, size=(4, 2, 3, 3))
        bc = rng.normal(0.0, 0.2, size=(4,))
        out = user_mod.conv2d_forward(Xc, Wc, bc)
        assert out.shape == (3, 4, 4, 4), f"Expected conv2d shape (3, 4, 4, 4), got {out.shape}"

        dout = rng.normal(0.0, 1.0, size=out.shape)
        dX, dW, db = user_mod.conv2d_backward(dout, Xc, Wc)
        assert dX.shape == Xc.shape and dW.shape == Wc.shape and db.shape == bc.shape

        eps = 1e-6
        # Check dW numerically
        num_dW = np.zeros_like(Wc)
        for idx in np.ndindex(Wc.shape):
            Wp, Wm = Wc.copy(), Wc.copy()
            Wp[idx] += eps
            Wm[idx] -= eps
            num_dW[idx] = float(np.sum((user_mod.conv2d_forward(Xc, Wp, bc) - user_mod.conv2d_forward(Xc, Wm, bc)) * dout)) / (2 * eps)
        rel_W = float(np.linalg.norm(dW - num_dW) / (np.linalg.norm(num_dW) + 1e-12))

        # Check dX numerically on 16 random positions
        max_rel_X = 0.0
        for _ in range(16):
            idx = tuple(int(rng.integers(0, s)) for s in Xc.shape)
            Xp, Xm = Xc.copy(), Xc.copy()
            Xp[idx] += eps
            Xm[idx] -= eps
            num = float(np.sum((user_mod.conv2d_forward(Xp, Wc, bc) - user_mod.conv2d_forward(Xm, Wc, bc)) * dout)) / (2 * eps)
            rel = abs(float(dX[idx]) - num) / (abs(num) + abs(float(dX[idx])) + 1e-8)
            max_rel_X = max(max_rel_X, rel)

        # Check db numerically
        num_db = np.sum(dout, axis=(0, 2, 3))
        rel_b = float(np.linalg.norm(db - num_db) / (np.linalg.norm(num_db) + 1e-12))

        assert rel_W < 1e-6 and max_rel_X < 1e-6 and rel_b < 1e-10, (
            f"Conv2D backward mismatch: rel_W={rel_W:.2e}, max_rel_X={max_rel_X:.2e}, rel_b={rel_b:.2e}"
        )
        conv_ok = True
        tests.append(
            {
                "id": "conv2d_grad_check",
                "name": "二维卷积前向形状与 ∂L/∂W、∂L/∂X 中心差分校验",
                "passed": True,
                "message": f"rel_dW={rel_W:.2e}, max_rel_dX={max_rel_X:.2e}, rel_db={rel_b:.2e} (全项 < 1e-6).",
            }
        )
    except Exception as e:
        tests.append(
            {
                "id": "conv2d_grad_check",
                "name": "二维卷积前向形状与 ∂L/∂W、∂L/∂X 中心差分校验",
                "passed": False,
                "message": str(e),
            }
        )

    # Test 2: MaxPool2D forward & exact argmax routing backward check
    pool_ok = False
    try:
        rng = np.random.default_rng(7)
        Xp = rng.normal(0.0, 1.0, size=(2, 3, 6, 6))
        pout, cache = user_mod.maxpool2d_forward(Xp, pool_size=2)
        assert pout.shape == (2, 3, 3, 3), f"Expected pool shape (2, 3, 3, 3), got {pout.shape}"
        dout_p = rng.normal(0.0, 1.0, size=pout.shape)
        dXp = user_mod.maxpool2d_backward(dout_p, cache)
        assert dXp.shape == Xp.shape

        eps = 1e-6
        max_rel_p = 0.0
        for _ in range(18):
            idx = tuple(int(rng.integers(0, s)) for s in Xp.shape)
            X1, X2 = Xp.copy(), Xp.copy()
            X1[idx] += eps
            X2[idx] -= eps
            o1, _ = user_mod.maxpool2d_forward(X1, pool_size=2)
            o2, _ = user_mod.maxpool2d_forward(X2, pool_size=2)
            num = float(np.sum((o1 - o2) * dout_p)) / (2 * eps)
            rel = abs(float(dXp[idx]) - num) / (abs(num) + abs(float(dXp[idx])) + 1e-8)
            max_rel_p = max(max_rel_p, rel)
        assert max_rel_p < 1e-6, f"MaxPool2D backward mismatch: max_rel={max_rel_p:.2e}"
        pool_ok = True
        tests.append(
            {
                "id": "maxpool_grad_check",
                "name": "MaxPool2D 稀疏 Argmax 梯度路由数值校验",
                "passed": True,
                "message": f"非最大值像素精确阻断，胜出像素反传相对误差 max_rel={max_rel_p:.2e}.",
            }
        )
    except Exception as e:
        tests.append(
            {
                "id": "maxpool_grad_check",
                "name": "MaxPool2D 稀疏 Argmax 梯度路由数值校验",
                "passed": False,
                "message": str(e),
            }
        )

    # Test 3: End-to-end MiniLeNet on real UCI/NIST 8x8 Handwritten Digits
    if conv_ok and pool_ok:
        try:
            cnn = user_mod.MiniLeNet(n_filters=n_filters, lr=0.025, epochs=22, batch_size=64, seed=42)
            cnn.fit(X_tr, y_tr)
            tr_acc = float(np.mean(cnn.predict(X_tr) == y_tr))
            te_acc = float(np.mean(cnn.predict(X_te) == y_te))
            assert te_acc >= 0.91, f"Expected MiniLeNet test accuracy >= 91% on UCI Digits, got {te_acc * 100:.2f}%"

            n_params = int(cnn.W_conv_.size + cnn.b_conv_.size + cnn.W_fc_.size + cnn.b_fc_.size)
            tests.append(
                {
                    "id": "minilenet_digits",
                    "name": "MiniLeNet 端到端 UCI 手写数字识别与参数效率校验",
                    "passed": True,
                    "message": f"仅 {n_params} 个参数达成测试集准确率 {te_acc * 100:.2f}% (训练集 {tr_acc * 100:.2f}%).",
                }
            )

            # Inspect a real held-out test digit through every CNN layer!
            idxs = np.where(y_te == inspect_digit)[0]
            sample_idx = int(idxs[0]) if len(idxs) > 0 else 0
            x_one = X_te[sample_idx : sample_idx + 1]
            insp = cnn.forward_inspect(x_one)

            kernels = [
                {
                    "channel": c,
                    "grid": [[round(float(v), 3) for v in row] for row in cnn.W_conv_[c, 0]],
                }
                for c in range(n_filters)
            ]
            feature_maps = [
                {
                    "channel": c,
                    "relu_6x6": [[round(float(v), 3) for v in row] for row in insp["relu_out"][0, c]],
                    "pool_3x3": [[round(float(v), 3) for v in row] for row in insp["pool_out"][0, c]],
                }
                for c in range(n_filters)
            ]

            probs_one = insp["probs"][0]
            pred_digit = int(np.argmax(probs_one))

            metrics = {
                "MiniLeNet 测试集准确率": f"{te_acc * 100:.2f}%",
                "总可训练参数量": f"{n_params} (vs MLP 2,410)",
                "卷积核参数占比": f"{cnn.W_conv_.size + cnn.b_conv_.size} ({(cnn.W_conv_.size + cnn.b_conv_.size) / n_params * 100:.1f}%)",
                f"抽检数字 {inspect_digit} 预测": f"{pred_digit} ({float(probs_one[pred_digit]) * 100:.1f}%)",
            }

            trace = {
                "kind": "cnn_feature_maps",
                "n_filters": n_filters,
                "inspect_digit": inspect_digit,
                "pred_digit": pred_digit,
                "input_8x8": [[round(float(v * 16.0), 1) for v in row] for row in x_one[0, 0]],
                "kernels": kernels,
                "feature_maps": feature_maps,
                "class_probs": [round(float(p) * 100.0, 2) for p in probs_one],
                "epochs": list(range(1, len(cnn.loss_history_) + 1)),
                "loss_history": [round(float(l), 4) for l in cnn.loss_history_],
            }
        except Exception as e:
            tests.append(
                {
                    "id": "minilenet_digits",
                    "name": "MiniLeNet 端到端 UCI 手写数字识别与参数效率校验",
                    "passed": False,
                    "message": str(e),
                }
            )
    else:
        tests.append(
            {
                "id": "minilenet_digits",
                "name": "MiniLeNet 端到端 UCI 手写数字识别与参数效率校验",
                "passed": False,
                "message": "Skipped because Conv2D or MaxPool2D gradient check failed.",
            }
        )

    return {"tests": tests, "metrics": metrics, "trace": trace}
