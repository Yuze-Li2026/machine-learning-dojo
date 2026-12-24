#!/usr/bin/env python3
"""
Scaffold a new progressive curriculum unit under `dojo/units/uXX_<slug>/`.

Usage:
  python scripts/new_unit.py 16 q-learning "Q-Learning 与贝尔曼方程"
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
UNITS_DIR = PROJECT_ROOT / "dojo" / "units"


def main() -> int:
    parser = argparse.ArgumentParser(description="Scaffold a new Machine Learning Dojo unit")
    parser.add_argument("order", type=int, help="Unit order number (e.g., 16)")
    parser.add_argument("slug", help="Kebab-case unit ID (e.g., q-learning)")
    parser.add_argument("title", help="Chinese display title for the unit")
    parser.add_argument("--title-en", default="", help="English title (defaults to slug)")
    parser.add_argument("--dataset", default="uci_digits", help="Existing dataset_id from datasets/MANIFEST.json")
    parser.add_argument("--difficulty", choices=["Foundation", "Intermediate", "Advanced"], default="Advanced")
    parser.add_argument("--stage", default="阶段七 · 扩展前沿专题", help="Stage label (Chinese)")
    parser.add_argument("--stage-en", default="Stage VII · Advanced Extensions", help="Stage label (English)")
    args = parser.parse_args()

    if args.order < 1:
        print(f"[ERROR] Unit order must be >= 1, got {args.order}", file=sys.stderr)
        return 1
    slug = re.sub(r"[^a-z0-9-]+", "-", args.slug.lower()).strip("-")
    if not slug:
        print(f"[ERROR] Slug must contain at least one ASCII letter or digit: {args.slug!r}", file=sys.stderr)
        return 1
    folder = f"u{args.order:02d}_{slug.replace('-', '_')}"
    target = UNITS_DIR / folder
    if target.exists():
        print(f"[ERROR] Unit directory already exists: {target}", file=sys.stderr)
        return 1

    trace_kind = f"{slug.replace('-', '_')}_viz"
    title_en = args.title_en or slug.replace("-", " ").title()

    unit_meta = {
        "id": slug,
        "order": args.order,
        "stage": args.stage,
        "stage_en": args.stage_en,
        "title": args.title,
        "title_en": title_en,
        "subtitle": "TODO: 简述本单元的一手文献来源、真实数据集与核心算法目标",
        "difficulty": args.difficulty,
        "estimated_minutes": 60,
        "prerequisites": ["完成前置基础单元与 NumPy 向量化"],
        "dataset_id": args.dataset,
        "business_scenario": {
            "title": "TODO: 真实业务场景标题",
            "domain": "Machine Learning",
            "problem": "TODO: 描述真实业务与数学建模问题",
            "decision_impact": "TODO: 说明算法核心设计如何影响实际指标",
            "evaluation_focus": "TODO: 明确自动化数学校验与测试集指标门槛",
        },
        "primary_readings": [
            {
                "source_id": "cs229_notes",
                "section": "TODO: Exact Chapter / Section Anchor",
                "focus": "TODO: 替换为本单元真实的经典论文或开源教材出处（至少 2 篇免费开放获取文献）",
                "essential": True,
            },
            {
                "source_id": "mml_2020",
                "section": "TODO: Exact Chapter / Section Anchor",
                "focus": "TODO: 替换为第二篇免费开放获取权威出处",
                "essential": True,
            },
        ],
        "canonical_equations": [
            {
                "label": "核心目标函数 (Core Objective)",
                "latex": "\\mathcal{L}(\\theta) = \\frac{1}{n} \\sum_{i=1}^{n} \\ell(f_\\theta(x_i), y_i)",
                "source_id": "cs229_notes",
                "citation_tag": "TODO: Author Year, Eq. (1)",
            }
        ],
        "derivation_steps": [
            "TODO: 推导步骤 1（附一手文献章节号）",
            "TODO: 推导步骤 2",
        ],
        "complexity": {
            "train": "O(...)",
            "inference": "O(...)",
            "memory": "O(...)",
            "note": "TODO: 工程尺度与数值稳定性注记",
        },
        "industrial_pitfalls": [
            "数值边界陷阱：TODO 描述常见生产实现错误与防御措施",
        ],
        "reading_checkpoints": [
            "TODO: 概念自检问题 1",
        ],
        "implementation_tasks": [
            "实现 `solve_core(X, y)`：完成核心算法纯 NumPy 求解。",
        ],
        "research_questions": [
            "TODO: 结合右侧参数滑块提出消融分析问题。",
        ],
        "visualizer": {
            "kind": trace_kind,
            "title": f"{args.title} 计算可视化",
            "description": "实时渲染学习者代码在真实数据集上的内部计算轨迹。",
            "controls": [
                {
                    "key": "alpha",
                    "label": "超参数 α",
                    "type": "slider",
                    "min": 0.1,
                    "max": 2.0,
                    "step": 0.1,
                    "default": 1.0,
                }
            ],
        },
    }

    starter_py = f'''"""
Unit {args.order:02d}: {title_en}

Implement the core algorithm from scratch using pure NumPy.
"""
from __future__ import annotations

import numpy as np


def solve_core(X: np.ndarray, y: np.ndarray, alpha: float = 1.0) -> np.ndarray:
    """TODO: Document inputs, outputs, and mathematical contract."""
    raise NotImplementedError("Implement solve_core")
'''

    reference_py = f'''"""
Unit {args.order:02d} Reference Implementation: {title_en}
"""
from __future__ import annotations

import numpy as np


def solve_core(X: np.ndarray, y: np.ndarray, alpha: float = 1.0) -> np.ndarray:
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    return np.zeros(X.shape[1], dtype=np.float64) * float(alpha) + float(np.mean(y)) * 0.0
'''

    evaluator_py = f'''"""
Unit {args.order:02d} Evaluator & Real Computation Trace Extractor.
"""
from __future__ import annotations

from typing import Any, Callable, Dict

import numpy as np


def evaluate(user_mod: Any, load_dataset: Callable[[str], Any], params: Dict[str, Any]) -> Dict[str, Any]:
    ds = load_dataset("{args.dataset}")
    alpha = float(params.get("alpha", 1.0))
    tests = []

    try:
        out = np.asarray(user_mod.solve_core(ds.X[:32], ds.y[:32], alpha=alpha), dtype=np.float64)
        ok = out.shape == (ds.X.shape[1],) and bool(np.all(np.isfinite(out)))
        tests.append({{
            "id": "core_shape_finite",
            "name": "输出维度与数值有限性校验",
            "passed": ok,
            "message": f"shape={{out.shape}}, finite={{bool(np.all(np.isfinite(out)))}}",
        }})
    except Exception as exc:
        tests.append({{
            "id": "core_shape_finite",
            "name": "输出维度与数值有限性校验",
            "passed": False,
            "message": f"Raised {{type(exc).__name__}}: {{exc}}",
        }})
        return {{"tests": tests, "metrics": {{}}, "trace": None}}

    return {{
        "tests": tests,
        "metrics": {{"alpha": round(alpha, 3), "Samples": int(ds.X.shape[0])}},
        "trace": {{"kind": "{trace_kind}", "alpha": alpha}},
    }}
'''

    target.mkdir(parents=True, exist_ok=False)
    (target / "unit.json").write_text(json.dumps(unit_meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (target / "starter.py").write_text(starter_py, encoding="utf-8")
    (target / "reference.py").write_text(reference_py, encoding="utf-8")
    (target / "evaluator.py").write_text(evaluator_py, encoding="utf-8")

    print(f"[scaffold] Created {target}")
    print("Next steps:")
    print(f"  1. Add primary sources to registry/provenance.json and complete {folder}/unit.json")
    print(f"  2. Implement starter.py, reference.py & evaluator.py (with real mathematical & benchmark checks)")
    print(f"  3. Add visualizer component and register `{trace_kind}` in src/components/ComputationVisualizer.tsx")
    print("  4. Run `npm run verify && npm run build`")
    return 0


if __name__ == "__main__":
    sys.exit(main())
