import React from 'react';
import { Download, Trash2 } from 'lucide-react';
import type { DojoUnit, ExperimentRun } from '../types/dojo';
import { buildMarkdownLabReport } from '../services/storage';

interface ExperimentTrackerProps {
  unit: DojoUnit;
  runs: ExperimentRun[];
  lang: 'zh' | 'en';
  onClearRuns: () => void;
}

export const ExperimentTracker: React.FC<ExperimentTrackerProps> = ({ unit, runs, lang, onClearRuns }) => {
  const metricKeys = Array.from(new Set(runs.flatMap((r) => Object.keys(r.metrics))));
  const paramKeys = Array.from(new Set(runs.flatMap((r) => Object.keys(r.params))));

  const handleExport = () => {
    const md = buildMarkdownLabReport(unit, runs);
    const blob = new Blob([md], { type: 'text/markdown;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `ml-dojo-unit${String(unit.order).padStart(2, '0')}-${unit.id}-report.md`;
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <div className="pane-scroll">
      <div className="viz-header" style={{ marginBottom: 14 }}>
        <div className="viz-title">{lang === 'en' ? `Experiment Log (${runs.length})` : `实验记录 (${runs.length})`}</div>
        <div style={{ display: 'flex', gap: 6 }}>
          <button type="button" className="btn" disabled={runs.length === 0} onClick={handleExport}>
            <Download size={12} /> {lang === 'en' ? 'Export Markdown' : '导出 Markdown'}
          </button>
          <button type="button" className="btn" disabled={runs.length === 0} onClick={onClearRuns}>
            <Trash2 size={12} /> {lang === 'en' ? 'Clear' : '清空'}
          </button>
        </div>
      </div>

      {runs.length === 0 ? (
        <div className="viz-empty">
          <div className="viz-empty-kicker">Experiment Log · Empty</div>
          <div style={{ fontSize: 13 }}>
            {lang === 'en'
              ? 'Run code or tune hyperparameters to automatically log ablation metrics.'
              : '运行代码或调整超参数后自动记录实验指标'}
          </div>
        </div>
      ) : (
        <div className="data-table-wrap">
          <table className="data-table">
            <thead>
              <tr>
                <th>#</th>
                <th>Time</th>
                <th>Status</th>
                {paramKeys.map((k) => (
                  <th key={k}>{k}</th>
                ))}
                {metricKeys.map((k) => (
                  <th key={k} style={{ color: 'var(--navy)' }}>
                    {k}
                  </th>
                ))}
                <th>Duration</th>
              </tr>
            </thead>
            <tbody>
              {runs.map((r) => (
                <tr key={r.id}>
                  <td style={{ fontWeight: 700 }}>{r.id}</td>
                  <td>{r.timestamp}</td>
                  <td style={{ fontWeight: 700, color: r.passed ? 'var(--emerald)' : 'var(--vermilion)' }}>
                    {r.passed ? 'PASS' : 'FAIL'}
                  </td>
                  {paramKeys.map((k) => (
                    <td key={k}>{String(r.params[k] ?? '-')}</td>
                  ))}
                  {metricKeys.map((k) => (
                    <td key={k} style={{ fontWeight: 600 }}>
                      {String(r.metrics[k] ?? '-')}
                    </td>
                  ))}
                  <td>{r.durationMs.toFixed(1)} ms</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
};
