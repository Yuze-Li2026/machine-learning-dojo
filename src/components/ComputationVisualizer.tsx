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

export type TraceVisualizerComponent = React.FC<{ trace: Record<string, any> }>;

/**
 * Declarative registry mapping evaluator `trace.kind` strings to React visualizers.
 * To add a new curriculum unit (Unit 16+), register its visualizer component here.
 */
export const VISUALIZER_REGISTRY: Record<string, TraceVisualizerComponent> = {
  linear_regression_contour: Unit01LinearViz,
  regularization_path: Unit02RegularizationViz,
  logistic_boundary_roc: Unit03LogisticViz,
  generative_bayes_viz: Unit04GenerativeViz,
  decision_tree_structure: Unit05TreeViz,
  ensemble_boosting_trace: Unit06EnsembleViz,
  svm_margin_kernel: Unit07SvmViz,
  pca_kmeans_digits: Unit08PcaKmeansViz,
  neural_backprop_dag: Unit09NeuralViz,
  modern_optimizers_viz: Unit10OptimizersViz,
  cnn_feature_maps: Unit11CnnViz,
  self_attention_matrix: Unit12AttentionViz,
  gmm_em_viz: Unit13GmmViz,
  calibration_shap_viz: Unit14CalibrationShapViz,
  micro_gpt_lm_viz: Unit15MicroGptViz,
};

interface ComputationVisualizerProps {
  unit: DojoUnit;
  result: EvaluationResult | null;
  params: Record<string, number | string>;
  running: boolean;
  lang: 'zh' | 'en';
  onChangeParam: (key: string, value: number | string) => void;
  onOpenCode: () => void;
  onPreviewReference: () => void;
}

export const ComputationVisualizer: React.FC<ComputationVisualizerProps> = ({
  unit,
  result,
  params,
  running,
  lang,
  onChangeParam,
  onOpenCode,
  onPreviewReference,
}) => {
  const trace = result?.trace ?? null;
  const metricsEntries = Object.entries(result?.metrics ?? {});

  const renderChart = () => {
    if (!trace) return null;
    const Visualizer = VISUALIZER_REGISTRY[String(trace.kind)];
    if (!Visualizer) {
      return (
        <div className="viz-empty">
          <div className="viz-empty-kicker">Unregistered Visualizer</div>
          <div style={{ fontSize: 12.5, fontFamily: 'var(--font-mono)' }}>
            No component registered for trace.kind = &quot;{String(trace.kind)}&quot;
          </div>
        </div>
      );
    }
    return <Visualizer trace={trace} />;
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
            {lang === 'en'
              ? 'Run your NumPy code or preview the reference solution to render real computation traces.'
              : '运行代码后在此渲染实验指标与计算图谱'}
          </div>
          <div style={{ display: 'inline-flex', gap: 8 }}>
            <button type="button" className="btn" onClick={onOpenCode}>
              {lang === 'en' ? 'Open Code Lab' : '编写代码'}
            </button>
            <button type="button" className="btn btn-primary" disabled={running} onClick={onPreviewReference}>
              {running ? (lang === 'en' ? 'Running...' : '计算中...') : (lang === 'en' ? 'Run Reference' : '运行参考实现')}
            </button>
          </div>
        </div>
      ) : (
        renderChart()
      )}
    </div>
  );
};
