"""
Industrial-grade automated verification & grader mutation test suite for Machine Learning Dojo.

Uses Python standard library `unittest` + NumPy only.
Run via: python -m unittest discover -s tests -v
"""
from __future__ import annotations

import ast
import json
import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from dojo import dataset_loader, harness, verifier  # noqa: E402
from server import runner_server  # noqa: E402


class TestProvenanceAndDatasets(unittest.TestCase):
    def test_provenance_and_sha256_integrity(self) -> None:
        report = verifier.verify_all(PROJECT_ROOT)
        self.assertTrue(report.ok, f"Provenance errors: {report.errors}")
        self.assertGreaterEqual(report.checks_passed, 23)

    def test_all_datasets_load_and_compute_eda(self) -> None:
        manifest = json.loads((PROJECT_ROOT / "datasets" / "MANIFEST.json").read_text(encoding="utf-8"))
        for ds in manifest["datasets"]:
            bundle = dataset_loader.load_dataset(ds["id"])
            self.assertEqual(bundle.X.shape[0], ds["instances"])
            if ds["id"] != "tiny_shakespeare":
                self.assertEqual(bundle.X.shape[1], ds["features"])
            eda = bundle.compute_eda()
            self.assertEqual(eda["n_samples"], ds["instances"])
            self.assertGreater(len(eda["feature_stats"]), 0)
            self.assertGreater(len(eda["corr_cells"]), 0)


class TestAllCurriculumUnits(unittest.TestCase):
    def test_discover_ordered_units(self) -> None:
        units = harness.discover_units()
        self.assertGreaterEqual(len(units), 15)
        self.assertEqual([u["order"] for u in units], list(range(1, len(units) + 1)))

    def test_starter_reference_api_signature_parity(self) -> None:
        def _extract_public_api(source: str) -> dict:
            tree = ast.parse(source)
            api = {}
            for node in tree.body:
                if isinstance(node, ast.FunctionDef) and not node.name.startswith("_"):
                    api[f"def {node.name}"] = (
                        [a.arg for a in node.args.args],
                        [ast.unparse(d) for d in node.args.defaults],
                    )
                elif isinstance(node, ast.ClassDef) and not node.name.startswith("_"):
                    methods = {}
                    for item in node.body:
                        if isinstance(item, ast.FunctionDef) and (
                            item.name == "__init__" or not item.name.startswith("_")
                        ):
                            methods[item.name] = (
                                [a.arg for a in item.args.args],
                                [ast.unparse(d) for d in item.args.defaults],
                            )
                    api[f"class {node.name}"] = methods
            return api

        for u in harness.discover_units():
            udir = Path(u["_dir"])
            s_api = _extract_public_api((udir / "starter.py").read_text(encoding="utf-8"))
            r_api = _extract_public_api((udir / "reference.py").read_text(encoding="utf-8"))
            with self.subTest(unit=u["id"]):
                self.assertEqual(s_api, r_api, f"Starter/reference API mismatch in {u['id']}")

    def test_all_reference_solutions_pass_with_traces(self) -> None:
        for u in harness.discover_units():
            udir = Path(u["_dir"])
            code = (udir / "reference.py").read_text(encoding="utf-8")
            res = harness.evaluate_code(u["id"], code)
            with self.subTest(unit=u["id"]):
                self.assertTrue(res["passed"], f"Reference failed on {u['id']}: {res['tests']} | {res.get('error')}")
                self.assertIsNotNone(res["trace"], f"Missing trace for {u['id']}")
                # Verify strict JSON round-trip with no NaN/Infinity
                encoded = json.dumps(res, allow_nan=False)
                self.assertGreater(len(encoded), 50)

    def test_all_starter_templates_fail_gracefully(self) -> None:
        for u in harness.discover_units():
            udir = Path(u["_dir"])
            code = (udir / "starter.py").read_text(encoding="utf-8")
            res = harness.evaluate_code(u["id"], code)
            with self.subTest(unit=u["id"]):
                self.assertFalse(res["passed"], f"Starter unexpectedly passed on {u['id']}")
                self.assertGreater(len(res["tests"]), 0)


class TestGraderMutationResistance(unittest.TestCase):
    """Prove our evaluators catch subtle ML & numerical bugs instead of passing rubber-stamp code."""

    def _ref(self, unit_id: str) -> str:
        udir = harness.find_unit_dir(unit_id)
        return (udir / "reference.py").read_text(encoding="utf-8")

    def test_catches_scaler_test_leakage(self) -> None:
        buggy = self._ref("linear-regression").replace(
            "return (X - self.mean_) / self.std_",
            "return (X - np.mean(X, axis=0)) / np.where(np.std(X, axis=0) == 0, 1.0, np.std(X, axis=0))",
        )
        res = harness.evaluate_code("linear-regression", buggy)
        self.assertFalse(res["passed"])
        t0 = next(t for t in res["tests"] if t["id"] == "standard_scaler")
        self.assertFalse(t0["passed"])

    def test_catches_naive_sigmoid_overflow(self) -> None:
        buggy = self._ref("logistic-regression").replace(
            "pos = z >= 0\n    out = np.empty_like(z, dtype=np.float64)\n    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))\n    ez = np.exp(z[~pos])\n    out[~pos] = ez / (1.0 + ez)\n    return out",
            "return 1.0 / (1.0 + np.exp(-z))",
        )
        res = harness.evaluate_code("logistic-regression", buggy)
        t0 = next(t for t in res["tests"] if t["id"] == "sigmoid_stability")
        self.assertFalse(t0["passed"])

    def test_catches_autograd_fanout_overwrite_bug(self) -> None:
        buggy = self._ref("neural-backprop").replace("self.grad += out.grad", "self.grad = out.grad").replace(
            "self.grad += other_v.data * out.grad", "self.grad = other_v.data * out.grad"
        )
        res = harness.evaluate_code("neural-backprop", buggy)
        t0 = next(t for t in res["tests"] if t["id"] == "autograd_dag")
        self.assertFalse(t0["passed"])

    def test_catches_adam_missing_bias_correction(self) -> None:
        buggy = self._ref("modern-optimizers").replace("m_hat = self.m[k] / bc1", "m_hat = self.m[k]").replace(
            "v_hat = self.v[k] / bc2", "v_hat = self.v[k]"
        )
        res = harness.evaluate_code("modern-optimizers", buggy)
        t0 = next(t for t in res["tests"] if t["id"] == "optimizer_exact_steps")
        self.assertFalse(t0["passed"])

    def test_catches_conv2d_backward_sign_bug(self) -> None:
        buggy = self._ref("cnn-conv2d").replace(
            'dW[:, :, u, v] = np.einsum("noiy,nciy->oc", dout, patch)',
            'dW[:, :, u, v] = -np.einsum("noiy,nciy->oc", dout, patch)',
        )
        res = harness.evaluate_code("cnn-conv2d", buggy)
        t0 = next(t for t in res["tests"] if t["id"] == "conv2d_grad_check")
        self.assertFalse(t0["passed"])

    def test_catches_causal_mask_leak(self) -> None:
        buggy = self._ref("self-attention").replace("scores = np.where(mask_arr, scores, -1e9)", "pass")
        res = harness.evaluate_code("self-attention", buggy)
        t = next(t for t in res["tests"] if t["id"] == "sdpa_conservation")
        self.assertFalse(t["passed"])

    def test_catches_gmm_broken_m_step(self) -> None:
        buggy = self._ref("gmm-em").replace("self.means_ = (resp.T @ X) / nk[:, None]", "self.means_ = -((resp.T @ X) / nk[:, None])")
        res = harness.evaluate_code("gmm-em", buggy)
        t = next(t for t in res["tests"] if t["id"] == "em_monotonicity")
        self.assertFalse(t["passed"])

    def test_catches_shapley_efficiency_violation(self) -> None:
        buggy = self._ref("calibration-shap").replace("phi /= float(n_samples)", "phi /= float(n_samples * 2.0)")
        res = harness.evaluate_code("calibration-shap", buggy)
        t = next(t for t in res["tests"] if t["id"] == "shapley_efficiency")
        self.assertFalse(t["passed"])

    def test_catches_microgpt_embedding_overwrite_bug(self) -> None:
        buggy = self._ref("micro-gpt-lm").replace("np.add.at(dW_tok, idx, dX)", "dW_tok[idx] += dX")
        res = harness.evaluate_code("micro-gpt-lm", buggy)
        t = next(t for t in res["tests"] if t["id"] == "microgpt_gradcheck")
        self.assertFalse(t["passed"])


class TestSandboxTimeoutGuard(unittest.TestCase):
    def test_infinite_loop_terminated_cleanly(self) -> None:
        orig_timeout = runner_server.EVAL_TIMEOUT_SEC
        try:
            runner_server.EVAL_TIMEOUT_SEC = 1.5
            res = runner_server.evaluate_in_subprocess("linear-regression", "while True:\n    pass\n", {})
            self.assertFalse(res["passed"])
            self.assertEqual(res["tests"][0]["id"], "timeout_guard")
            self.assertIn("TimeoutError", res["error"])
        finally:
            runner_server.EVAL_TIMEOUT_SEC = orig_timeout


class TestInteractiveControlBoundaries(unittest.TestCase):
    """Ensure dragging ANY unit's ablation sliders/selects to min or max NEVER breaks tests or charts."""

    def test_all_units_min_max_control_extremes(self) -> None:
        for u in harness.discover_units():
            code = (Path(u["_dir"]) / "reference.py").read_text(encoding="utf-8")
            ctrls = u["visualizer"]["controls"]
            min_params = {c["key"]: (c["min"] if c["type"] == "slider" else c["options"][0]["value"]) for c in ctrls}
            max_params = {c["key"]: (c["max"] if c["type"] == "slider" else c["options"][-1]["value"]) for c in ctrls}
            for tag, params in (("min", min_params), ("max", max_params)):
                res = harness.evaluate_code(u["id"], code, params=params)
                with self.subTest(unit=u["id"], boundary=tag, params=params):
                    self.assertIsNone(res["error"], f"Unhandled error on {u['id']} ({tag}={params}): {res['error']}")
                    self.assertTrue(res["passed"], f"Tests broke on {u['id']} ({tag}={params}): {res['tests']}")
                    self.assertIsNotNone(res["trace"], f"Trace disappeared on {u['id']} ({tag}={params})")
                    json.dumps(res, allow_nan=False)


if __name__ == "__main__":
    unittest.main()
