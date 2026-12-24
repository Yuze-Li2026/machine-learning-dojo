"""
Unit 05 Evaluator & Real CART Tree Structure Trace Extractor.
Runs on UCI Wine Cultivar Dataset (ID 109).
"""
from __future__ import annotations

from typing import Any, Callable, Dict, List
import numpy as np

from dojo.dataset_loader import train_test_split


def _serialize_tree(node: Any, feature_names: List[str], branch: str = "root") -> Dict[str, Any]:
    counts = getattr(node, "class_counts", {})
    n_samples = int(getattr(node, "n_samples", sum(counts.values()) if counts else 0))
    imp = round(float(getattr(node, "impurity", 0.0)), 4)
    pred = int(getattr(node, "prediction", 0))
    feat = getattr(node, "feature", None)
    thr = getattr(node, "threshold", None)
    gain = round(float(getattr(node, "gain", 0.0)), 4)

    if feat is None or thr is None:
        return {
            "name": f"Leaf → Cultivar {pred}",
            "branch": branch,
            "is_leaf": True,
            "prediction": pred,
            "n_samples": n_samples,
            "impurity": imp,
            "class_counts": {str(k): int(v) for k, v in counts.items()},
        }

    fname = feature_names[int(feat)] if int(feat) < len(feature_names) else f"f{feat}"
    children = []
    if getattr(node, "left", None) is not None:
        children.append(_serialize_tree(node.left, feature_names, branch="<= thr"))
    if getattr(node, "right", None) is not None:
        children.append(_serialize_tree(node.right, feature_names, branch="> thr"))

    return {
        "name": f"{fname} <= {float(thr):.2f}",
        "branch": branch,
        "is_leaf": False,
        "feature": fname,
        "threshold": round(float(thr), 3),
        "gain": gain,
        "n_samples": n_samples,
        "impurity": imp,
        "prediction": pred,
        "class_counts": {str(k): int(v) for k, v in counts.items()},
        "children": children,
    }


def _count_nodes(tree_dict: Dict[str, Any]) -> int:
    return 1 + sum(_count_nodes(c) for c in tree_dict.get("children", []))


def evaluate(user_mod: Any, load_dataset: Callable[[str], Any], params: Dict[str, Any]) -> Dict[str, Any]:
    ds = load_dataset("uci_wine")
    X_tr, X_te, y_tr, y_te = train_test_split(ds.X, ds.y, test_size=0.25, seed=42, stratify=True)

    max_depth = int(params.get("max_depth", 3))
    criterion = str(params.get("criterion", "gini"))
    if criterion not in ("gini", "entropy"):
        criterion = "gini"

    tests: List[Dict[str, Any]] = []
    metrics: Dict[str, Any] = {}
    trace: Dict[str, Any] | None = None

    # Test 1: Impurity functions
    imp_ok = False
    try:
        assert abs(user_mod.gini_impurity(np.array([1, 1, 1])) - 0.0) < 1e-12
        assert abs(user_mod.gini_impurity(np.array([0, 1])) - 0.5) < 1e-12
        assert abs(user_mod.gini_impurity(np.array([0, 1, 2])) - (2.0 / 3.0)) < 1e-12
        assert abs(user_mod.entropy_impurity(np.array([0, 0])) - 0.0) < 1e-12
        assert abs(user_mod.entropy_impurity(np.array([0, 1])) - 1.0) < 1e-12
        imp_ok = True
        tests.append(
            {
                "id": "impurity_math",
                "name": "Gini 不纯度与香农熵精确公式校验",
                "passed": True,
                "message": "纯节点 (=0)、二类均衡 (Gini=0.5, H=1.0) 与三类均衡 (Gini=2/3) 全部准确。",
            }
        )
    except Exception as e:
        tests.append(
            {
                "id": "impurity_math",
                "name": "Gini 不纯度与香农熵精确公式校验",
                "passed": False,
                "message": str(e),
            }
        )

    # Test 2: Best split search
    split_ok = False
    if imp_ok:
        try:
            feat, thr, gain = user_mod.find_best_split(X_tr, y_tr, criterion="gini")
            assert feat is not None and thr is not None and gain > 0.20, (
                f"Expected strong root split gain > 0.20 on UCI Wine, got feat={feat}, gain={gain}"
            )
            split_ok = True
            tests.append(
                {
                    "id": "best_split",
                    "name": "根节点最优贪心分裂搜索校验",
                    "passed": True,
                    "message": f"根节点选出特征 '{ds.feature_names[feat]}' <= {thr:.3f}, Gini 下降 ΔI={gain:.4f}.",
                }
            )
        except Exception as e:
            tests.append(
                {
                    "id": "best_split",
                    "name": "根节点最优贪心分裂搜索校验",
                    "passed": False,
                    "message": str(e),
                }
            )
    else:
        tests.append(
            {
                "id": "best_split",
                "name": "根节点最优贪心分裂搜索校验",
                "passed": False,
                "message": "Skipped because impurity functions failed.",
            }
        )

    # Test 3: Full DecisionTreeClassifier generalization on UCI Wine
    if split_ok:
        try:
            clf_eval = user_mod.DecisionTreeClassifier(max_depth=4, min_samples_split=2, criterion="gini")
            clf_eval.fit(X_tr, y_tr)
            acc_te_ref = float(np.mean(clf_eval.predict(X_te) == y_te))
            assert acc_te_ref >= 0.84, f"Expected UCI Wine test accuracy >= 84%, got {acc_te_ref:.4f}"

            clf_ent = user_mod.DecisionTreeClassifier(max_depth=4, min_samples_split=2, criterion="entropy")
            clf_ent.fit(X_tr, y_tr)
            acc_ent = float(np.mean(clf_ent.predict(X_te) == y_te))
            assert acc_ent >= 0.84, f"Expected UCI Wine entropy test accuracy >= 84%, got {acc_ent:.4f}"

            tests.append(
                {
                    "id": "wine_tree_acc",
                    "name": "UCI 葡萄酒三分类 CART 树泛化准确率校验",
                    "passed": True,
                    "message": f"Gini 树测试集准确率={acc_te_ref * 100:.1f}%, Entropy 树={acc_ent * 100:.1f}% (基准 ≥84%).",
                }
            )

            # Live trace with interactive max_depth & criterion
            clf_live = user_mod.DecisionTreeClassifier(max_depth=max_depth, min_samples_split=2, criterion=criterion)
            clf_live.fit(X_tr, y_tr)
            tr_acc = float(np.mean(clf_live.predict(X_tr) == y_tr))
            te_acc = float(np.mean(clf_live.predict(X_te) == y_te))
            tree_dict = _serialize_tree(clf_live.root_, ds.feature_names)

            # Depth curve 1..6
            depths = list(range(1, 7))
            depth_train = []
            depth_test = []
            for d in depths:
                m = user_mod.DecisionTreeClassifier(max_depth=d, min_samples_split=2, criterion=criterion)
                m.fit(X_tr, y_tr)
                depth_train.append(round(float(np.mean(m.predict(X_tr) == y_tr)) * 100.0, 2))
                depth_test.append(round(float(np.mean(m.predict(X_te) == y_te)) * 100.0, 2))

            # 2D axis-aligned decision map on (flavanoids idx=6, color_intensity idx=9)
            f2 = [6, 9]
            clf2 = user_mod.DecisionTreeClassifier(max_depth=max_depth, min_samples_split=2, criterion=criterion)
            clf2.fit(X_tr[:, f2], y_tr)
            x0_lo, x0_hi = float(np.min(ds.X[:, f2[0]]) - 0.3), float(np.max(ds.X[:, f2[0]]) + 0.3)
            x1_lo, x1_hi = float(np.min(ds.X[:, f2[1]]) - 0.5), float(np.max(ds.X[:, f2[1]]) + 0.5)
            gx = np.linspace(x0_lo, x0_hi, 30)
            gy = np.linspace(x1_lo, x1_hi, 30)
            xx, yy = np.meshgrid(gx, gy)
            preds_grid = clf2.predict(np.column_stack([xx.ravel(), yy.ravel()])).reshape(len(gy), len(gx))
            partition_cells = [
                [j0, j1, int(preds_grid[j1, j0])]
                for j1 in range(len(gy))
                for j0 in range(len(gx))
            ]

            def _to_grid(val: float, lo: float, hi: float, nb: int) -> float:
                return (val - lo) / (hi - lo) * (nb - 1)

            scatter_by_class = {str(c): [] for c in range(3)}
            for i in range(len(y_te)):
                scatter_by_class[str(int(y_te[i]))].append(
                    [
                        round(_to_grid(float(X_te[i, f2[0]]), x0_lo, x0_hi, len(gx)), 2),
                        round(_to_grid(float(X_te[i, f2[1]]), x1_lo, x1_hi, len(gy)), 2),
                    ]
                )

            metrics = {
                f"训练集准确率 (depth={max_depth})": f"{tr_acc * 100:.1f}%",
                f"测试集准确率 (depth={max_depth})": f"{te_acc * 100:.1f}%",
                "真实树节点总数": _count_nodes(tree_dict),
                "分裂准则": criterion,
            }

            trace = {
                "kind": "decision_tree_structure",
                "max_depth": max_depth,
                "criterion": criterion,
                "tree": tree_dict,
                "depths": depths,
                "depth_train_acc": depth_train,
                "depth_test_acc": depth_test,
                "feature_pair": [ds.feature_names[f2[0]], ds.feature_names[f2[1]]],
                "grid_x": [round(float(v), 2) for v in gx],
                "grid_y": [round(float(v), 2) for v in gy],
                "partition_cells": partition_cells,
                "scatter_by_class": scatter_by_class,
            }
        except Exception as e:
            tests.append(
                {
                    "id": "wine_tree_acc",
                    "name": "UCI 葡萄酒三分类 CART 树泛化准确率校验",
                    "passed": False,
                    "message": str(e),
                }
            )
    else:
        tests.append(
            {
                "id": "wine_tree_acc",
                "name": "UCI 葡萄酒三分类 CART 树泛化准确率校验",
                "passed": False,
                "message": "Skipped because split search failed.",
            }
        )

    return {"tests": tests, "metrics": metrics, "trace": trace}
