import React, { useMemo, useState } from 'react';
import type * as echarts from 'echarts';
import type { DatasetEntry } from '../types/dojo';
import { EChartBox } from './EChartBox';

interface DatasetEdaPanelProps {
  dataset: DatasetEntry;
  lang: 'zh' | 'en';
}

export const DatasetEdaPanel: React.FC<DatasetEdaPanelProps> = ({ dataset, lang }) => {
  const [view, setView] = useState<'preview' | 'stats' | 'corr'>('preview');
  const eda = dataset.eda;

  const corrOption = useMemo<echarts.EChartsCoreOption | null>(() => {
    if (!eda) return null;
    return {
      tooltip: {
        formatter: (p: any) =>
          `${eda.corr_features[p.value[1]]} / ${eda.corr_features[p.value[0]]}: r = ${p.value[2]}`,
      },
      grid: { top: 12, right: 16, bottom: 56, left: 78 },
      xAxis: {
        type: 'category',
        data: eda.corr_features,
        axisLabel: { rotate: 38, fontSize: 9.5 },
      },
      yAxis: {
        type: 'category',
        data: eda.corr_features,
        axisLabel: { fontSize: 9.5 },
      },
      visualMap: {
        min: -1,
        max: 1,
        show: true,
        orient: 'horizontal',
        left: 'center',
        bottom: 0,
        itemWidth: 8,
        itemHeight: 90,
        text: ['+1', '-1'],
        textStyle: { fontSize: 9.5 },
        inRange: { color: ['#1b3b6f', '#93c5fd', '#fcfbf9', '#fdba74', '#9a3412'] },
      },
      series: [
        {
          type: 'heatmap',
          data: eda.corr_cells,
          label: {
            show: eda.corr_features.length <= 11,
            fontSize: 8.5,
            formatter: (p: any) => (Math.abs(p.value[2]) >= 0.4 ? p.value[2].toFixed(2) : ''),
          },
        },
      ],
    };
  }, [eda]);

  return (
    <div style={{ marginTop: 12 }}>
      <div style={{ display: 'flex', gap: 8, marginBottom: 8, flexWrap: 'wrap', alignItems: 'center', justifyContent: 'space-between' }}>
        <div className="seg-group">
          <button
            type="button"
            className={`seg-btn ${view === 'preview' ? 'active' : ''}`}
            onClick={() => setView('preview')}
          >
            {lang === 'en' ? 'Sample Preview' : '样本预览'}
          </button>
          {eda && (
            <>
              <button
                type="button"
                className={`seg-btn ${view === 'stats' ? 'active' : ''}`}
                onClick={() => setView('stats')}
              >
                {lang === 'en' ? 'Feature Stats' : '特征统计'}
              </button>
              <button
                type="button"
                className={`seg-btn ${view === 'corr' ? 'active' : ''}`}
                onClick={() => setView('corr')}
              >
                {lang === 'en' ? 'Correlation' : '相关性矩阵'}
              </button>
            </>
          )}
        </div>
        {eda && eda.raw_condition_number !== null && (
          <span className="tag">κ(X) = {eda.raw_condition_number}</span>
        )}
      </div>

      {view === 'preview' && (
        <div className="data-table-wrap">
          <table className="data-table">
            <thead>
              <tr>
                <th>#</th>
                {dataset.preview.shown_features.map((f) => (
                  <th key={f}>{f}</th>
                ))}
                {dataset.preview.truncated_columns && <th>…</th>}
                <th style={{ color: 'var(--navy)' }}>y</th>
              </tr>
            </thead>
            <tbody>
              {dataset.preview.rows.map((r, i) => (
                <tr key={i}>
                  <td>{i}</td>
                  {r.features.map((v, j) => (
                    <td key={j}>{v}</td>
                  ))}
                  {dataset.preview.truncated_columns && <td>…</td>}
                  <td style={{ fontWeight: 700, color: 'var(--navy)' }}>{r.target}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}

      {view === 'stats' && eda && (
        <>
          <div style={{ fontSize: 11.5, color: 'var(--ink-secondary)', marginBottom: 6, fontFamily: 'var(--font-mono)' }}>
            {eda.target_summary.kind === 'classification' ? (
              <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6 }}>
                {eda.target_summary.classes.map((c) => (
                  <span key={c.label} className="tag">
                    {c.label}: {c.count} ({c.ratio}%)
                  </span>
                ))}
              </div>
            ) : (
              <div>
                y: mean={eda.target_summary.mean}, std={eda.target_summary.std}, min={eda.target_summary.min}, median=
                {eda.target_summary.median}, max={eda.target_summary.max}
              </div>
            )}
          </div>
          <div className="data-table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th style={{ textAlign: 'left' }}>Feature</th>
                  <th>Mean</th>
                  <th>Std</th>
                  <th>Min</th>
                  <th>Median</th>
                  <th>Max</th>
                  <th>Skew</th>
                  <th style={{ color: 'var(--navy)' }}>r(x, y)</th>
                </tr>
              </thead>
              <tbody>
                {eda.feature_stats.map((s) => (
                  <tr key={s.name}>
                    <td style={{ textAlign: 'left', fontWeight: 600 }}>{s.name}</td>
                    <td>{s.mean}</td>
                    <td>{s.std}</td>
                    <td>{s.min}</td>
                    <td>{s.median}</td>
                    <td>{s.max}</td>
                    <td>{s.skew}</td>
                    <td
                      style={{
                        fontWeight: Math.abs(s.corr_y) >= 0.4 ? 700 : 400,
                        color: Math.abs(s.corr_y) >= 0.4 ? 'var(--terracotta)' : 'inherit',
                      }}
                    >
                      {s.corr_y}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </>
      )}

      {view === 'corr' && corrOption && (
        <div style={{ border: '1px solid var(--border)', borderRadius: 'var(--radius-sm)', padding: 4, background: 'var(--bg-canvas)' }}>
          <EChartBox option={corrOption} height={270} />
        </div>
      )}
    </div>
  );
};
