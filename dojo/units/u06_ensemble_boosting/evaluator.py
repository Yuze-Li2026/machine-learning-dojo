"""
Unit 06 Evaluator & Real Ensemble Stagewise Trace Extractor.
Runs on UCI Wine Quality (Red Vinho Verde) ID 186 (Cortez et al., 2009).
"""
from __future__ import annotations

from typing import Any, Callable, Dict, List
import numpy as np

from dojo.dataset_loader import train_test_split


def _rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def evaluate(user_mod: Any, load_dataset: Callable[[str], Any], params: Dict[str, Any]) -> Dict[str, Any]:
    ds = load_dataset("uci_wine_quality_red")
    # Runs on 100% of all 1,599 authentic UCI Red Wine Quality samples (zero subsampling!)
    X_tr, X_te, y_tr, y_te = train_test_split(ds.X, ds.y, test_size=0.25, seed=42)

    n_estimators = int(params.get("n_estimators", 24))
    learning_rate = float(params.get("learning_rate", 0.15))

    tests: List[Dict[str, Any]] = []
    metrics: Dict[str, Any] = {}
    trace: Dict[str, Any] | None = None

    # Test 1: Single RegressionTree beats naive mean baseline
    baseline_rmse = _rmse(y_te, np.full_like(y_te, np.mean(y_tr)))
    tree_ok = False
    single_rmse = baseline_rmse
    try:
        stree = user_mod.RegressionTree(max_depth=4)
        stree.fit(X_tr, y_tr)
        single_rmse = _rmse(y_te, stree.predict(X_te))
        assert single_rmse < baseline_rmse * 0.92, (
            f"Single RegressionTree RMSE ({single_rmse:.4f}) should clearly beat mean baseline ({baseline_rmse:.4f})"
        )
        tree_ok = True
        tests.append(
            {
                "id": "regression_tree",
                "name": "单棵 CART 回归树 SSE 分裂校验",
                "passed": True,
                "message": f"单树测试集 RMSE={single_rmse:.4f}，显著优于均值基线 {baseline_rmse:.4f}.",
            }
        )
    except Exception as e:
        tests.append(
            {
                "id": "regression_tree",
                "name": "单棵 CART 回归树 SSE 分裂校验",
                "passed": False,
                "message": str(e),
            }
        )

    # Test 2: RandomForestRegressor variance reduction
    rf_ok = False
    rf = None
    rf_rmse = baseline_rmse
    if tree_ok:
        try:
            rf = user_mod.RandomForestRegressor(n_estimators=n_estimators, max_depth=5, seed=42)
            rf.fit(X_tr, y_tr)
            rf_staged_te = rf.staged_predict(X_te)
            assert len(rf_staged_te) == n_estimators
            rf_rmse = _rmse(y_te, rf_staged_te[-1])
            first_tree_rmse = _rmse(y_te, rf_staged_te[0])
            assert rf_rmse < first_tree_rmse and rf_rmse < 0.72, (
                f"Expected RF RMSE ({rf_rmse:.4f}) < single bootstrap tree ({first_tree_rmse:.4f}) and < 0.72"
            )
            rf_ok = True
            tests.append(
                {
                    "id": "random_forest",
                    "name": "Random Forest 自助集成降方差校验",
                    "passed": True,
                    "message": f"首棵 Bootstrap 树 RMSE={first_tree_rmse:.4f} → {n_estimators} 棵森林降至 {rf_rmse:.4f}.",
                }
            )
        except Exception as e:
            tests.append(
                {
                    "id": "random_forest",
                    "name": "Random Forest 自助集成降方差校验",
                    "passed": False,
                    "message": str(e),
                }
            )
    else:
        tests.append(
            {
                "id": "random_forest",
                "name": "Random Forest 自助集成降方差校验",
                "passed": False,
                "message": "Skipped because RegressionTree failed.",
            }
        )

    # Test 3: GradientBoostingRegressor stagewise residual reduction (canonical benchmark + live ablation)
    gbdt_ok = False
    gbdt = None
    gbdt_rmse = baseline_rmse
    if tree_ok:
        try:
            gbdt_grade = user_mod.GradientBoostingRegressor(
                n_estimators=24, learning_rate=0.15, max_depth=3, seed=42
            ).fit(X_tr, y_tr)
            g_tr_s = gbdt_grade.staged_predict(X_tr)
            g_te_s = gbdt_grade.staged_predict(X_te)
            assert len(g_te_s) == 24
            assert _rmse(y_tr, g_tr_s[-1]) < _rmse(y_tr, g_tr_s[0]) * 0.85, "GBDT training error must steadily drop across stages"
            grade_rmse = _rmse(y_te, g_te_s[-1])
            assert grade_rmse < 0.72, f"Expected GBDT test RMSE < 0.72 on UCI Red Wine Quality, got {grade_rmse:.4f}"

            # Live ablation model with learner's interactive (n_estimators, learning_rate)
            gbdt = (
                gbdt_grade
                if (n_estimators == 24 and abs(learning_rate - 0.15) < 1e-9)
                else user_mod.GradientBoostingRegressor(
                    n_estimators=n_estimators, learning_rate=learning_rate, max_depth=3, seed=42
                ).fit(X_tr, y_tr)
            )
            gb_staged_tr = gbdt.staged_predict(X_tr)
            gb_staged_te = gbdt.staged_predict(X_te)
            gbdt_tr_start = _rmse(y_tr, gb_staged_tr[0])
            gbdt_tr_end = _rmse(y_tr, gb_staged_tr[-1])
            gbdt_rmse = _rmse(y_te, gb_staged_te[-1])
            gbdt_ok = True
            tests.append(
                {
                    "id": "gradient_boosting",
                    "name": "GBDT 前向分步残差下降与测试泛化校验",
                    "passed": True,
                    "message": f"基准 Test RMSE={grade_rmse:.4f} | 当前消融 (M={n_estimators}, η={learning_rate}): 训练 {gbdt_tr_start:.4f}→{gbdt_tr_end:.4f}, 测试={gbdt_rmse:.4f}.",
                }
            )
        except Exception as e:
            tests.append(
                {
                    "id": "gradient_boosting",
                    "name": "GBDT 前向分步残差下降与测试泛化校验",
                    "passed": False,
                    "message": str(e),
                }
            )
    else:
        tests.append(
            {
                "id": "gradient_boosting",
                "name": "GBDT 前向分步残差下降与测试泛化校验",
                "passed": False,
                "message": "Skipped because RegressionTree failed.",
            }
        )

    if rf_ok and gbdt_ok and rf is not None and gbdt is not None:
        rf_tr_curve = [round(_rmse(y_tr, p), 4) for p in rf.staged_predict(X_tr)]
        rf_te_curve = [round(_rmse(y_te, p), 4) for p in rf.staged_predict(X_te)]
        gb_tr_curve = [round(_rmse(y_tr, p), 4) for p in gbdt.staged_predict(X_tr)]
        gb_te_curve = [round(_rmse(y_te, p), 4) for p in gbdt.staged_predict(X_te)]

        gb_imp = gbdt.feature_importances_ if gbdt.feature_importances_ is not None else np.zeros(len(ds.feature_names))
        rf_imp = rf.feature_importances_ if rf.feature_importances_ is not None else np.zeros(len(ds.feature_names))

        imp_rows = sorted(
            [
                {
                    "feature": name,
                    "gbdt": round(float(gi), 4),
                    "rf": round(float(ri), 4),
                }
                for name, gi, ri in zip(ds.feature_names, gb_imp, rf_imp)
            ],
            key=lambda r: r["gbdt"],
            reverse=True,
        )

        metrics = {
            "均值基线 Test RMSE": round(baseline_rmse, 4),
            "单棵树 Test RMSE": round(single_rmse, 4),
            f"Random Forest ({n_estimators}棵) RMSE": round(rf_rmse, 4),
            f"GBDT (η={learning_rate}) RMSE": round(gbdt_rmse, 4),
        }

        trace = {
            "kind": "ensemble_boosting_trace",
            "n_estimators": n_estimators,
            "learning_rate": learning_rate,
            "stages": list(range(1, n_estimators + 1)),
            "single_tree_rmse": round(single_rmse, 4),
            "baseline_rmse": round(baseline_rmse, 4),
            "rf_train_rmse": rf_tr_curve,
            "rf_test_rmse": rf_te_curve,
            "gbdt_train_rmse": gb_tr_curve,
            "gbdt_test_rmse": gb_te_curve,
            "residual_stds": [round(float(s), 4) for s in getattr(gbdt, "residual_stds_", [])],
            "feature_importances": imp_rows,
        }

    return {"tests": tests, "metrics": metrics, "trace": trace}
