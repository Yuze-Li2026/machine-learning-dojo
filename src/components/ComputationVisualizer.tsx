import React from 'react';
import type { DojoUnit, EvaluationResult } from '../types/dojo';
import {
  Unit01LinearViz,
  Unit02RegularizationViz,
  Unit03LogisticViz,
} from './visualizers/Stage1Visualizers';
import {
  Unit05TreeViz,
  Unit06EnsembleViz,
  Unit07SvmViz,
} from './visualizers/Stage2Visualizers';
import {
  Unit08PcaKmeansViz,
  Unit09NeuralViz,
  Unit12AttentionViz,
} from './visualizers/Stage34Visualizers';
import {
  Unit04GenerativeViz,
  Unit10OptimizersViz,
  Unit11CnnViz,
} from './visualizers/HardcoreVisualizers';
import {
  Unit13GmmViz,
  Unit14CalibrationShapViz,
  Unit15MicroGptViz,
} from './visualizers/Stage6Visualizers';

interface ComputationVisualizerProps {
  unit: DojoUnit;
  result: EvaluationResult | null;
  params: Record<string, number | string>;
  running: boolean;
  onChangeParam: (key: string, value: number | string) => void;
  onOpenCode: () => void;
  onPreviewReference: () => void;
}

export const ComputationVisualizer: React.FC<ComputationVisualizerProps> = ({
  unit,
  result,
  params,
  running,
  onChangeParam,
  onOpenCode,
  onPreviewReference,
}) => {
  const trace = result?.trace ?? null;
  const metricsEntries = Object.entries(result?.metrics ?? {});

  const renderChart = () => {
    if (!trace) return null;
    switch (trace.kind) {
      case 'linear_regression_contour':
        return <Unit01LinearViz trace={trace} />;
      case 'regularization_path':
        return <Unit02RegularizationViz trace={trace} />;
      case 'logistic_boundary_roc':
        return <Unit03LogisticViz trace={trace} />;
      case 'generative_bayes_viz':
        return <Unit04GenerativeViz trace={trace} />;
      case 'decision_tree_structure':
        return <Unit05TreeViz trace={trace} />;
      case 'ensemble_boosting_trace':
        return <Unit06EnsembleViz trace={trace} />;
      case 'svm_margin_kernel':
        return <Unit07SvmViz trace={trace} />;
      case 'pca_kmeans_digits':
        return <Unit08PcaKmeansViz trace={trace} />;
      case 'neural_backprop_dag':
        return <Unit09NeuralViz trace={trace} />;
      case 'modern_optimizers_viz':
        return <Unit10OptimizersViz trace={trace} />;
      case 'cnn_feature_maps':
        return <Unit11CnnViz trace={trace} />;
      case 'self_attention_matrix':
        return <Unit12AttentionViz trace={trace} />;
      case 'gmm_em_viz':
        return <Unit13GmmViz trace={trace} />;
      case 'calibration_shap_viz':
        return <Unit14CalibrationShapViz trace={trace} />;
      case 'micro_gpt_lm_viz':
        return <Unit15MicroGptViz trace={trace} />;
      default:
        return null;
    }
  };

  const pillClass = running ? '' : result ? (result.passed ? 'pass' : 'fail') : '';
  const pillText = running
    ? 'RUNNING'
    : result
      ? `${result.passed ? 'PASS' : 'FAIL'} · ${result.duration_ms.toFixed(1)} ms`
      : 'IDLE';

  return (
    <div className="pane-scroll viz-scroll">
      <div className="viz-header">
        <div className="viz-title">{unit.visualizer.title}</div>
        <span className={`run-pill ${pillClass}`}>{pillText}</span>
      </div>

      {unit.visualizer.controls.length > 0 && (
        <div className="controls-bar">
          {unit.visualizer.controls.map((ctrl) => {
            const val = params[ctrl.key] ?? ctrl.default;
            return (
              <div key={ctrl.key} className="control-item">
                <div className="control-label">
                  <span>{ctrl.label}</span>
                  <span className="control-val">{String(val)}</span>
                </div>
                {ctrl.type === 'slider' ? (
                  <input
                    type="range"
                    min={ctrl.min}
                    max={ctrl.max}
                    step={ctrl.step}
                    value={Number(val)}
                    disabled={running}
                    onChange={(e) => onChangeParam(ctrl.key, Number(e.target.value))}
                  />
                ) : (
                  <select
                    value={String(val)}
                    disabled={running}
                    onChange={(e) => onChangeParam(ctrl.key, e.target.value)}
                  >
                    {ctrl.options?.map((opt) => (
                      <option key={opt.value} value={opt.value}>
                        {opt.label}
                      </option>
                    ))}
                  </select>
                )}
              </div>
            );
          })}
        </div>
      )}

      {metricsEntries.length > 0 && (
        <div className="metrics-grid">
          {metricsEntries.map(([k, v]) => (
            <div key={k} className="metric-card">
              <div className="metric-k">{k}</div>
              <div className="metric-v">{String(v)}</div>
            </div>
          ))}
        </div>
      )}

      {!trace ? (
        <div className="viz-empty">
          <div className="viz-empty-kicker">Computation Trace · Standby</div>
          <div style={{ fontSize: 13, color: 'var(--ink-secondary)', marginBottom: 16 }}>
            运行代码后在此渲染实验指标与计算图谱
          </div>
          <div style={{ display: 'inline-flex', gap: 8 }}>
            <button type="button" className="btn" onClick={onOpenCode}>
              编写代码
            </button>
            <button type="button" className="btn btn-primary" disabled={running} onClick={onPreviewReference}>
              {running ? '计算中...' : '运行参考实现'}
            </button>
          </div>
        </div>
      ) : (
        renderChart()
      )}
    </div>
  );
};
