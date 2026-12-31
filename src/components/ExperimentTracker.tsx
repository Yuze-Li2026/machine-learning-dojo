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
          <div className="viz-empty-kicker">{lang === 'en' ? 'No Runs Recorded' : '暂无记录'}</div>
        </div>
      ) : (
        <div className="data-table-wrap">
          <table className="data-table">
            <thead>
              <tr>
                <th>#</th>
                <th>{lang === 'en' ? 'Time' : '时间'}</th>
                <th>{lang === 'en' ? 'Status' : '状态'}</th>
                {paramKeys.map((k) => (
                  <th key={k}>{k}</th>
                ))}
                {metricKeys.map((k) => (
                  <th key={k} style={{ color: 'var(--navy)' }}>
                    {k}
                  </th>
                ))}
                <th>{lang === 'en' ? 'Duration' : '耗时'}</th>
              </tr>
            </thead>
            <tbody>
              {runs.map((r) => {
                const isRef = r.source === 'reference';
                const statusColor = isRef ? 'var(--navy)' : r.passed ? 'var(--emerald)' : 'var(--vermilion)';
                const statusText = isRef
                  ? (lang === 'en' ? 'REF DEMO' : '参考演示')
                  : r.passed
                    ? (lang === 'en' ? 'PASS' : '自主通过')
                    : (lang === 'en' ? 'FAIL' : '未通过');
                return (
                <tr key={r.id}>
                  <td style={{ fontWeight: 700 }}>{r.id}</td>
                  <td>{r.timestamp}</td>
                  <td style={{ fontWeight: 700, color: statusColor }}>
                    {statusText}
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
                );
              })}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
};
