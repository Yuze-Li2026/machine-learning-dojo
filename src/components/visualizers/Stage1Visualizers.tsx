import React, { useMemo, useState } from 'react';
import type * as echarts from 'echarts';
import { EChartBox } from '../EChartBox';

const PALETTE = [
  '#1d4ed8',
  '#c2410c',
  '#0f766e',
  '#7c3aed',
  '#d97706',
  '#be123c',
  '#0284c7',
  '#4d7c0f',
  '#9333ea',
  '#475569',
];

export const Unit01LinearViz: React.FC<{ trace: Record<string, any>; lang: 'zh' | 'en' }> = ({ trace, lang }) => {
  const contourOption = useMemo<echarts.EChartsCoreOption>(() => {
    const gx: number[] = trace.grid_x;
    const gy: number[] = trace.grid_y;
    const loX = gx[0], hiX = gx[gx.length - 1];
    const loY = gy[0], hiY = gy[gy.length - 1];
    const toIdx = (v: number, lo: number, hi: number, n: number) =>
      Math.max(0, Math.min(n - 1, ((v - lo) / (hi - lo)) * (n - 1)));

    const trajPts = (trace.trajectory as number[][]).map(([w0, w1]) => [
      Number(toIdx(w0, loX, hiX, gx.length).toFixed(2)),
      Number(toIdx(w1, loY, hiY, gy.length).toFixed(2)),
    ]);
    const opt = trace.optimum_2d as number[];
    const optPt = [
      Number(toIdx(opt[0], loX, hiX, gx.length).toFixed(2)),
      Number(toIdx(opt[1], loY, hiY, gy.length).toFixed(2)),
    ];

    const vals = (trace.contour_cells as number[][]).map((c) => c[2]);
    const minV = Math.min(...vals);
    const maxV = Math.min(Math.max(...vals), minV + 5000);

    return {
      tooltip: { trigger: 'item' },
      grid: { top: 28, right: 20, bottom: 44, left: 52 },
      xAxis: {
        type: 'category',
        data: gx.map((v) => v.toFixed(0)),
        name: `w(${trace.feature_pair[0]})`,
        nameLocation: 'middle',
        nameGap: 26,
        axisLabel: { interval: 4, fontSize: 10 },
      },
      yAxis: {
        type: 'category',
        data: gy.map((v) => v.toFixed(0)),
        name: `w(${trace.feature_pair[1]})`,
        axisLabel: { interval: 4, fontSize: 10 },
      },
      visualMap: {
        min: minV,
        max: maxV,
        show: false,
        inRange: { color: ['#eff6ff', '#bfdbfe', '#60a5fa', '#2563eb', '#1e3a8a'] },
      },
      series: [
        {
          name: 'MSE Loss Surface',
          type: 'heatmap',
          data: trace.contour_cells,
          silent: true,
        },
        {
          name: 'GD Trajectory',
          type: 'line',
          xAxisIndex: 0,
          yAxisIndex: 0,
          coordinateSystem: 'cartesian2d',
          data: trajPts,
          symbol: 'circle',
          symbolSize: 4,
          lineStyle: { color: '#f97316', width: 2.5 },
          itemStyle: { color: '#ea580c' },
          z: 5,
        },
        {
          name: 'OLS Optimum (w*)',
          type: 'scatter',
          data: [optPt],
          symbol: 'diamond',
          symbolSize: 13,
          itemStyle: { color: '#10b981', borderColor: '#fff', borderWidth: 2 },
          z: 8,
        },
      ],
    };
  }, [trace]);

  const lossOption = useMemo<echarts.EChartsCoreOption>(
    () => ({
      tooltip: { trigger: 'axis' },
      grid: { top: 24, right: 18, bottom: 38, left: 54 },
      xAxis: {
        type: 'category',
        data: (trace.loss_history as number[]).map((_, i) => i),
        name: 'Iteration',
        nameLocation: 'middle',
        nameGap: 24,
      },
      yAxis: { type: 'value', name: 'MSE / 2', scale: true },
      series: [
        {
          name: 'Training Objective J(w, b)',
          type: 'line',
          data: trace.loss_history,
          smooth: true,
          showSymbol: false,
          lineStyle: { width: 2.5, color: '#1d4ed8' },
          areaStyle: { color: 'rgba(29, 78, 216, 0.10)' },
        },
      ],
    }),
    [trace]
  );

  const weightsOption = useMemo<echarts.EChartsCoreOption>(() => {
    const rows = trace.weights_comparison as Array<{ feature: string; ols: number; gd: number }>;
    return {
      tooltip: { trigger: 'axis', axisPointer: { type: 'shadow' } },
      legend: { top: 0, textStyle: { fontSize: 11 } },
      grid: { top: 28, right: 16, bottom: 44, left: 48 },
      xAxis: { type: 'category', data: rows.map((r) => r.feature), axisLabel: { rotate: 28, fontSize: 10 } },
      yAxis: { type: 'value', name: 'Weight' },
      series: [
        { name: 'Normal Eq (OLS)', type: 'bar', data: rows.map((r) => r.ols), itemStyle: { color: '#0f766e' } },
        { name: `GD (lr=${trace.params.lr}, ${trace.params.epochs}${lang === 'en' ? ' steps' : '步'})`, type: 'bar', data: rows.map((r) => r.gd), itemStyle: { color: '#1d4ed8' } },
      ],
    };
  }, [trace, lang]);

  return (
    <>
      <div className="card">
        <div className="card-header">
          <div className="card-title">{lang === 'en' ? 'Loss Contours & Gradient Descent Trajectory' : '损失等高面与梯度下降轨迹'}</div>
          <span className="tag">
            κ: {trace.conditioning.raw_cond} → {trace.conditioning.scaled_cond}
          </span>
        </div>
        <EChartBox option={contourOption} height={290} />
      </div>

      <div className="card">
        <div className="card-header">
          <div className="card-title">{lang === 'en' ? 'Training Loss Curve J(w, b)' : '训练损失曲线 J(w, b)'}</div>
        </div>
        <EChartBox option={lossOption} height={220} />
      </div>

      <div className="card">
        <div className="card-header">
          <div className="card-title">{lang === 'en' ? 'Parameter Comparison: OLS vs. Gradient Descent' : '参数对比：OLS vs. 梯度下降'}</div>
        </div>
        <EChartBox option={weightsOption} height={235} />
      </div>
    </>
  );
};

export const Unit02RegularizationViz: React.FC<{ trace: Record<string, any>; lang: 'zh' | 'en' }> = ({ trace, lang }) => {
  const [mode, setMode] = useState<'lasso' | 'ridge'>('lasso');

  const pathOption = useMemo<echarts.EChartsCoreOption>(() => {
    const lambdas: number[] = trace.lambdas;
    const features: string[] = trace.features;
    const sourcePaths: Record<string, number[]> = mode === 'lasso' ? trace.lasso_paths : trace.ridge_paths;

    return {
      tooltip: { trigger: 'axis' },
      legend: { type: 'scroll', top: 0, textStyle: { fontSize: 10.5 } },
      grid: { top: 34, right: 16, bottom: 42, left: 48 },
      xAxis: {
        type: 'category',
        data: lambdas.map((l) => l.toFixed(2)),
        name: mode === 'lasso' ? 'λ (L1 Penalty)' : 'λ (L2 Scale)',
        nameLocation: 'middle',
        nameGap: 26,
        axisLabel: { interval: 3, fontSize: 10 },
      },
      yAxis: { type: 'value', name: 'Coefficient w_j' },
      series: features.map((f, idx) => ({
        name: f,
        type: 'line',
        data: sourcePaths[f],
        showSymbol: false,
        lineStyle: { width: 2, color: PALETTE[idx % PALETTE.length] },
      })),
    };
  }, [trace, mode]);

  const cvOption = useMemo<echarts.EChartsCoreOption>(
    () => ({
      tooltip: { trigger: 'axis' },
      legend: { top: 0, textStyle: { fontSize: 11 } },
      grid: { top: 30, right: 48, bottom: 42, left: 54 },
      xAxis: {
        type: 'category',
        data: (trace.lambdas as number[]).map((l) => l.toFixed(2)),
        name: 'Lasso λ',
        nameLocation: 'middle',
        nameGap: 26,
        axisLabel: { interval: 3, fontSize: 10 },
      },
      yAxis: [
        { type: 'value', name: 'MSE', scale: true },
        { type: 'value', name: lang === 'en' ? 'Non-Zero Features' : '非零特征数', min: 0, max: 10 },
      ],
      series: [
        { name: 'Train MSE', type: 'line', data: trace.train_mse, showSymbol: false, lineStyle: { color: '#64748b', type: 'dashed' } },
        { name: '5-Fold CV MSE', type: 'line', data: trace.cv_mse, showSymbol: false, lineStyle: { color: '#c2410c', width: 2.5 } },
        { name: lang === 'en' ? 'Non-Zero Features' : '非零特征数', type: 'bar', yAxisIndex: 1, data: trace.nnz_curve, itemStyle: { color: 'rgba(15, 118, 110, 0.22)' } },
      ],
    }),
    [trace, lang]
  );

  const snapOption = useMemo<echarts.EChartsCoreOption>(() => {
    const rows = trace.snapshot_weights as Array<{ feature: string; lasso: number; ridge: number }>;
    return {
      tooltip: { trigger: 'axis', axisPointer: { type: 'shadow' } },
      legend: { top: 0, textStyle: { fontSize: 11 } },
      grid: { top: 28, right: 16, bottom: 44, left: 48 },
      xAxis: { type: 'category', data: rows.map((r) => r.feature), axisLabel: { rotate: 28, fontSize: 10 } },
      yAxis: { type: 'value', name: 'Weight' },
      series: [
        { name: `Lasso (λ=${trace.selected_lam})`, type: 'bar', data: rows.map((r) => r.lasso), itemStyle: { color: '#c2410c' } },
        { name: 'Ridge (L2)', type: 'bar', data: rows.map((r) => r.ridge), itemStyle: { color: '#1d4ed8' } },
      ],
    };
  }, [trace]);

  return (
    <>
      <div className="card">
        <div className="card-header">
          <div className="card-title">{lang === 'en' ? 'Regularization Coefficient Paths (Efron et al., 2004)' : '正则化系数路径 (Efron et al., 2004)'}</div>
          <div className="seg-group">
            <button type="button" className={`seg-btn ${mode === 'lasso' ? 'active' : ''}`} onClick={() => setMode('lasso')}>
              Lasso (L1)
            </button>
            <button type="button" className={`seg-btn ${mode === 'ridge' ? 'active' : ''}`} onClick={() => setMode('ridge')}>
              Ridge (L2)
            </button>
          </div>
        </div>
        <EChartBox option={pathOption} height={280} />
      </div>

      <div className="card">
        <div className="card-header">
          <div className="card-title">{lang === 'en' ? '5-Fold CV MSE & Non-Zero Features' : '5 折交叉验证 MSE 与非零特征数'}</div>
          <span className="tag">λ* = {trace.best_lam}</span>
        </div>
        <EChartBox option={cvOption} height={235} />
      </div>

      <div className="card">
        <div className="card-header">
          <div className="card-title">{lang === 'en' ? `Coefficient Comparison (λ = ${trace.selected_lam})` : `系数对比 (λ = ${trace.selected_lam})`}</div>
        </div>
        <EChartBox option={snapOption} height={225} />
      </div>
    </>
  );
};

export const Unit03LogisticViz: React.FC<{ trace: Record<string, any>; lang: 'zh' | 'en' }> = ({ trace, lang }) => {
  const rocOption = useMemo<echarts.EChartsCoreOption>(
    () => ({
      tooltip: { trigger: 'item' },
      legend: { top: 0, textStyle: { fontSize: 11 } },
      grid: { top: 30, right: 20, bottom: 40, left: 48 },
      xAxis: { type: 'value', name: lang === 'en' ? 'FPR (False Positive Rate)' : 'FPR (误报率)', min: 0, max: 1, nameLocation: 'middle', nameGap: 24 },
      yAxis: { type: 'value', name: lang === 'en' ? 'TPR (Malignant Recall)' : 'TPR (恶性召回率)', min: 0, max: 1 },
      series: [
        {
          name: `ROC Curve (AUC=${trace.auc})`,
          type: 'line',
          data: trace.roc_points,
          showSymbol: false,
          lineStyle: { width: 2.5, color: '#1d4ed8' },
          areaStyle: { color: 'rgba(29, 78, 216, 0.12)' },
        },
        {
          name: 'Random Baseline',
          type: 'line',
          data: [[0, 0], [1, 1]],
          showSymbol: false,
          lineStyle: { color: '#94a3b8', type: 'dashed', width: 1.5 },
        },
        {
          name: lang === 'en' ? `Threshold τ=${trace.threshold}` : `当前阈值 τ=${trace.threshold}`,
          type: 'scatter',
          data: [trace.operating_point],
          symbolSize: 13,
          itemStyle: { color: '#c2410c', borderColor: '#fff', borderWidth: 2 },
          z: 8,
        },
      ],
    }),
    [trace, lang]
  );

  const surfaceOption = useMemo<echarts.EChartsCoreOption>(
    () => ({
      tooltip: { trigger: 'item' },
      legend: { top: 0, textStyle: { fontSize: 11 } },
      grid: { top: 30, right: 20, bottom: 42, left: 50 },
      xAxis: {
        type: 'category',
        data: (trace.grid_x as number[]).map((v) => v.toFixed(1)),
        name: trace.feature_pair[0],
        nameLocation: 'middle',
        nameGap: 25,
        axisLabel: { interval: 4, fontSize: 10 },
      },
      yAxis: {
        type: 'category',
        data: (trace.grid_y as number[]).map((v) => v.toFixed(1)),
        name: trace.feature_pair[1],
        axisLabel: { interval: 4, fontSize: 10 },
      },
      visualMap: {
        min: 0,
        max: 1,
        show: false,
        inRange: { color: ['#0f766e', '#99f6e4', '#f8fafc', '#fed7aa', '#c2410c'] },
      },
      series: [
        { name: 'P(Malignant)', type: 'heatmap', data: trace.surface, silent: true },
        {
          name: lang === 'en' ? 'Benign Cases' : '良性真实病例',
          type: 'scatter',
          data: trace.benign_pts,
          symbolSize: 6,
          itemStyle: { color: '#0f766e', borderColor: '#fff', borderWidth: 1 },
          z: 5,
        },
        {
          name: lang === 'en' ? 'Malignant Cases' : '恶性真实病例',
          type: 'scatter',
          data: trace.malignant_pts,
          symbolSize: 6,
          itemStyle: { color: '#991b1b', borderColor: '#fff', borderWidth: 1 },
          z: 6,
        },
      ],
    }),
    [trace, lang]
  );

  const histOption = useMemo<echarts.EChartsCoreOption>(
    () => ({
      tooltip: { trigger: 'axis', axisPointer: { type: 'shadow' } },
      legend: { top: 0, textStyle: { fontSize: 11 } },
      grid: { top: 28, right: 16, bottom: 38, left: 44 },
      xAxis: { type: 'category', data: trace.prob_bins, axisLabel: { fontSize: 10 } },
      yAxis: { type: 'value', name: lang === 'en' ? 'Cases' : '病例数' },
      series: [
        { name: lang === 'en' ? 'Actual Benign' : '实际良性', type: 'bar', data: trace.hist_benign, itemStyle: { color: '#0f766e' } },
        { name: lang === 'en' ? 'Actual Malignant' : '实际恶性', type: 'bar', data: trace.hist_malignant, itemStyle: { color: '#c2410c' } },
      ],
    }),
    [trace, lang]
  );

  const cm = trace.confusion as { tp: number; fp: number; fn: number; tn: number };

  return (
    <>
      <div className="card">
        <div className="card-header">
          <div className="card-title">{lang === 'en' ? `Confusion Matrix (τ = ${trace.threshold})` : `混淆矩阵 (τ = ${trace.threshold})`}</div>
          <span className="tag" style={{ background: cm.fn > 0 ? 'var(--vermilion-soft)' : 'var(--emerald-soft)', color: cm.fn > 0 ? 'var(--vermilion)' : 'var(--emerald)' }}>
            FN = {cm.fn}
          </span>
        </div>
        <div className="cm-grid">
          <div />
          <div style={{ fontWeight: 600, color: 'var(--ink-secondary)' }}>{lang === 'en' ? 'Pred 0 (Benign)' : '预测 0 (良性)'}</div>
          <div style={{ fontWeight: 600, color: 'var(--ink-secondary)' }}>{lang === 'en' ? 'Pred 1 (Malignant)' : '预测 1 (恶性)'}</div>
          <div style={{ fontWeight: 600, color: 'var(--ink-secondary)' }}>{lang === 'en' ? 'Actual 0' : '实际 0'}</div>
          <div className="cm-cell" style={{ background: 'var(--emerald-soft)', color: 'var(--emerald)' }}>
            TN = {cm.tn}
          </div>
          <div className="cm-cell" style={{ background: 'var(--bg-subtle)', color: 'var(--ink-primary)' }}>
            FP = {cm.fp}
          </div>
          <div style={{ fontWeight: 600, color: 'var(--ink-secondary)' }}>{lang === 'en' ? 'Actual 1' : '实际 1'}</div>
          <div className="cm-cell" style={{ background: 'var(--vermilion-soft)', color: 'var(--vermilion)' }}>
            FN = {cm.fn}
          </div>
          <div className="cm-cell" style={{ background: 'var(--emerald-soft)', color: 'var(--emerald)' }}>
            TP = {cm.tp}
          </div>
        </div>
      </div>

      <div className="card">
        <div className="card-header">
          <div className="card-title">{lang === 'en' ? 'ROC Curve' : 'ROC 曲线'}</div>
          <span className="tag">AUC = {trace.auc}</span>
        </div>
        <EChartBox option={rocOption} height={240} />
      </div>

      <div className="card">
        <div className="card-header">
          <div className="card-title">{lang === 'en' ? '2D Probability Boundary' : '二维概率边界'}</div>
        </div>
        <EChartBox option={surfaceOption} height={265} />
      </div>

      <div className="card">
        <div className="card-header">
          <div className="card-title">{lang === 'en' ? 'Predicted Probability Distribution' : '预测概率分布'}</div>
        </div>
        <EChartBox option={histOption} height={200} />
      </div>
    </>
  );
};
