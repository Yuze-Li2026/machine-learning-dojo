import React, { useMemo, useState } from 'react';
import type * as echarts from 'echarts';
import { EChartBox } from '../EChartBox';

const MatrixGrid: React.FC<{
  grid: number[][];
  mode: 'grayscale' | 'diverging' | 'heat';
  cellPx?: number;
}> = ({ grid, mode, cellPx = 12 }) => {
  const cols = grid[0]?.length ?? 1;
  const flat = grid.flat();
  const maxAbs = Math.max(1e-6, ...flat.map((v) => Math.abs(v)));
  const maxPos = Math.max(1e-6, ...flat);

  return (
    <div
      style={{
        display: 'grid',
        gridTemplateColumns: `repeat(${cols}, ${cellPx}px)`,
        gap: 1,
        width: cols * cellPx + (cols - 1),
        margin: '0 auto 5px',
        background: '#cbd5e1',
        border: '1px solid var(--border-strong)',
      }}
    >
      {flat.map((v, idx) => {
        let bg = '#ffffff';
        if (mode === 'grayscale') {
          const t = Math.max(0, Math.min(1, v / maxPos));
          const shade = Math.round(255 * (1 - t));
          bg = `rgb(${shade}, ${shade}, ${shade})`;
        } else if (mode === 'heat') {
          const t = Math.max(0, Math.min(1, v / maxPos));
          bg = `rgb(${Math.round(255 - t * 225)}, ${Math.round(250 - t * 145)}, ${Math.round(245 - t * 35)})`;
        } else {
          const t = Math.max(-1, Math.min(1, v / maxAbs));
          if (t >= 0) {
            bg = `rgb(${Math.round(255 - t * 225)}, ${Math.round(255 - t * 175)}, ${Math.round(255 - t * 40)})`;
          } else {
            const a = -t;
            bg = `rgb(${Math.round(255 - a * 55)}, ${Math.round(255 - a * 185)}, ${Math.round(255 - a * 215)})`;
          }
        }
        return <div key={idx} style={{ width: cellPx, height: cellPx, background: bg }} />;
      })}
    </div>
  );
};

export const Unit04GenerativeViz: React.FC<{ trace: Record<string, any>; lang: 'zh' | 'en' }> = ({ trace, lang }) => {
  const boundaryOption = useMemo<echarts.EChartsCoreOption>(
    () => ({
      tooltip: { trigger: 'item' },
      legend: { top: 0, textStyle: { fontSize: 11 } },
      grid: { top: 30, right: 20, bottom: 42, left: 48 },
      xAxis: {
        type: 'category',
        data: (trace.grid_x as number[]).map((v) => v.toFixed(1)),
        name: trace.feature_pair[0],
        nameLocation: 'middle',
        nameGap: 25,
        axisLabel: { interval: 5, fontSize: 10 },
      },
      yAxis: {
        type: 'category',
        data: (trace.grid_y as number[]).map((v) => v.toFixed(1)),
        name: trace.feature_pair[1],
        axisLabel: { interval: 5, fontSize: 10 },
      },
      visualMap: {
        type: 'piecewise',
        show: false,
        pieces: [
          { value: 0, color: '#dbeafe' },
          { value: 1, color: '#ccfbf1' },
          { value: 2, color: '#ffedd5' },
        ],
      },
      series: [
        { name: 'Bayes Region', type: 'heatmap', data: trace.partition_cells, silent: true },
        { name: 'Cultivar 0', type: 'scatter', data: trace.scatter_by_class['0'], symbolSize: 7, itemStyle: { color: '#1d4ed8', borderColor: '#fff', borderWidth: 1 }, z: 5 },
        { name: 'Cultivar 1', type: 'scatter', data: trace.scatter_by_class['1'], symbolSize: 7, itemStyle: { color: '#0f766e', borderColor: '#fff', borderWidth: 1 }, z: 5 },
        { name: 'Cultivar 2', type: 'scatter', data: trace.scatter_by_class['2'], symbolSize: 7, itemStyle: { color: '#c2410c', borderColor: '#fff', borderWidth: 1 }, z: 5 },
      ],
    }),
    [trace]
  );

  const regOption = useMemo<echarts.EChartsCoreOption>(
    () => ({
      tooltip: { trigger: 'axis' },
      legend: { top: 0, textStyle: { fontSize: 11 } },
      grid: { top: 30, right: 48, bottom: 40, left: 50 },
      xAxis: {
        type: 'category',
        data: (trace.reg_grid as number[]).map((r) => String(r)),
        name: 'LDA Covariance Shrinkage (reg)',
        nameLocation: 'middle',
        nameGap: 25,
      },
      yAxis: [
        { type: 'value', name: lang === 'en' ? 'Test NLL (lower is better)' : 'Test NLL (越低越校准)' },
        { type: 'value', name: 'Accuracy (%)', min: 80, max: 102 },
      ],
      series: [
        { name: 'LDA Test NLL', type: 'line', data: trace.reg_nll, lineStyle: { color: '#1d4ed8', width: 2.5 } },
        {
          name: `Gaussian NB NLL (${trace.gnb_nll})`,
          type: 'line',
          data: (trace.reg_grid as number[]).map(() => trace.gnb_nll),
          showSymbol: false,
          lineStyle: { color: '#c2410c', type: 'dashed', width: 2 },
        },
        { name: 'LDA Test Acc (%)', type: 'line', yAxisIndex: 1, data: trace.reg_acc, lineStyle: { color: '#0f766e', width: 2 } },
      ],
    }),
    [trace, lang]
  );

  const covOption = useMemo<echarts.EChartsCoreOption>(
    () => ({
      tooltip: {
        formatter: (p: any) =>
          `${trace.feature_names[p.value[1]]} ↔ ${trace.feature_names[p.value[0]]} : ρ = ${p.value[2]}`,
      },
      grid: { top: 14, right: 16, bottom: 54, left: 82 },
      xAxis: { type: 'category', data: trace.feature_names, axisLabel: { rotate: 38, fontSize: 9.5 } },
      yAxis: { type: 'category', data: trace.feature_names, axisLabel: { fontSize: 9.5 } },
      visualMap: {
        min: -1,
        max: 1,
        show: false,
        inRange: { color: ['#1d4ed8', '#93c5fd', '#f8fafc', '#fdba74', '#c2410c'] },
      },
      series: [{ type: 'heatmap', data: trace.pooled_corr_cells }],
    }),
    [trace]
  );

  return (
    <>
      <div className="card">
        <div className="card-header">
          <div className="card-title">
            {trace.model_view === 'lda'
              ? (lang === 'en' ? 'Decision Boundary (LDA)' : '决策边界 (LDA)')
              : (lang === 'en' ? 'Decision Boundary (Gaussian NB)' : '决策边界 (Gaussian NB)')}
          </div>
          <span className="tag">reg = {trace.lda_reg}</span>
        </div>
        <EChartBox option={boundaryOption} height={265} />
      </div>

      <div className="card">
        <div className="card-header">
          <div className="card-title">{lang === 'en' ? 'Covariance Shrinkage vs. Test NLL' : '协方差收缩与测试集 NLL'}</div>
        </div>
        <EChartBox option={regOption} height={225} />
      </div>

      <div className="card">
        <div className="card-header">
          <div className="card-title">{lang === 'en' ? 'Pooled Correlation Matrix Σ (13×13)' : '类内合并相关矩阵 Σ (13×13)'}</div>
        </div>
        <EChartBox option={covOption} height={270} />
      </div>
    </>
  );
};

export const Unit10OptimizersViz: React.FC<{ trace: Record<string, any>; lang: 'zh' | 'en' }> = ({ trace, lang }) => {
  const [raceMetric, setRaceMetric] = useState<'loss' | 'acc'>('loss');

  const ravineOption = useMemo<echarts.EChartsCoreOption>(() => {
    const gx: number[] = trace.ravine_grid_x;
    const gy: number[] = trace.ravine_grid_y;
    const loX = gx[0], hiX = gx[gx.length - 1];
    const loY = gy[0], hiY = gy[gy.length - 1];
    const mapPts = (pts: number[][]) =>
      pts.map(([x, y]) => [
        Number(Math.max(0, Math.min(gx.length - 1, ((x - loX) / (hiX - loX)) * (gx.length - 1))).toFixed(2)),
        Number(Math.max(0, Math.min(gy.length - 1, ((y - loY) / (hiY - loY)) * (gy.length - 1))).toFixed(2)),
      ]);
    const opt = mapPts([trace.ravine_opt])[0];
    const vals = (trace.ravine_cells as number[][]).map((c) => c[2]);
    const minV = Math.min(...vals);

    return {
      tooltip: { trigger: 'item' },
      legend: { top: 0, textStyle: { fontSize: 10.5 } },
      grid: { top: 32, right: 16, bottom: 40, left: 48 },
      xAxis: { type: 'category', data: gx.map((v) => v.toFixed(0)), name: lang === 'en' ? 'w(s1_tc High Curvature)' : 'w(s1_tc 高曲率)', nameLocation: 'middle', nameGap: 24, axisLabel: { interval: 4, fontSize: 10 } },
      yAxis: { type: 'category', data: gy.map((v) => v.toFixed(0)), name: lang === 'en' ? 'w(s5_ltg Low Curvature)' : 'w(s5_ltg 低曲率)', axisLabel: { interval: 4, fontSize: 10 } },
      visualMap: {
        min: minV,
        max: minV + 4500,
        show: false,
        inRange: { color: ['#f8fafc', '#dbeafe', '#93c5fd', '#3b82f6', '#1e3a8a'] },
      },
      series: [
        { type: 'heatmap', data: trace.ravine_cells, silent: true },
        { name: 'SGD', type: 'line', data: mapPts(trace.traj_sgd), showSymbol: false, lineStyle: { color: '#64748b', width: 2 }, z: 5 },
        { name: 'Momentum', type: 'line', data: mapPts(trace.traj_mom), showSymbol: false, lineStyle: { color: '#d97706', width: 2.2 }, z: 6 },
        { name: 'RMSProp', type: 'line', data: mapPts(trace.traj_rms), showSymbol: false, lineStyle: { color: '#0f766e', width: 2.2 }, z: 7 },
        { name: 'Adam', type: 'line', data: mapPts(trace.traj_adam), showSymbol: false, lineStyle: { color: '#dc2626', width: 2.6 }, z: 8 },
        { name: 'Optimum', type: 'scatter', data: [opt], symbol: 'diamond', symbolSize: 12, itemStyle: { color: '#10b981', borderColor: '#fff', borderWidth: 2 }, z: 10 },
      ],
    };
  }, [trace, lang]);

  const raceOption = useMemo<echarts.EChartsCoreOption>(
    () => ({
      tooltip: { trigger: 'axis' },
      legend: { top: 0, textStyle: { fontSize: 11 } },
      grid: { top: 32, right: 18, bottom: 38, left: 50 },
      xAxis: { type: 'category', data: trace.epochs, name: 'Epoch', nameLocation: 'middle', nameGap: 24 },
      yAxis: { type: 'value', name: raceMetric === 'loss' ? 'Train Cross-Entropy' : 'Test Accuracy (%)', scale: raceMetric === 'acc' },
      series:
        raceMetric === 'loss'
          ? [
              { name: 'SGD', type: 'line', data: trace.sgd_loss, showSymbol: false, lineStyle: { color: '#64748b', width: 2 } },
              { name: 'Momentum', type: 'line', data: trace.mom_loss, showSymbol: false, lineStyle: { color: '#d97706', width: 2.2 } },
              { name: 'RMSProp', type: 'line', data: trace.rms_loss, showSymbol: false, lineStyle: { color: '#0f766e', width: 2.2 } },
              { name: 'Adam + Cosine', type: 'line', data: trace.adam_loss, showSymbol: false, lineStyle: { color: '#c2410c', width: 2.8 } },
            ]
          : [
              { name: 'SGD', type: 'line', data: trace.sgd_acc, showSymbol: false, lineStyle: { color: '#64748b', width: 2 } },
              { name: 'Momentum', type: 'line', data: trace.mom_acc, showSymbol: false, lineStyle: { color: '#d97706', width: 2.2 } },
              { name: 'RMSProp', type: 'line', data: trace.rms_acc, showSymbol: false, lineStyle: { color: '#0f766e', width: 2.2 } },
              { name: 'Adam + Cosine', type: 'line', data: trace.adam_acc, showSymbol: false, lineStyle: { color: '#c2410c', width: 2.8 } },
            ],
    }),
    [trace, raceMetric]
  );

  const cosOption = useMemo<echarts.EChartsCoreOption>(
    () => ({
      tooltip: { trigger: 'axis' },
      grid: { top: 20, right: 18, bottom: 36, left: 56 },
      xAxis: { type: 'category', data: (trace.cosine_lrs as number[]).map((_, i) => i), name: 'Epoch', nameLocation: 'middle', nameGap: 22 },
      yAxis: { type: 'value', name: 'LR (η_t)' },
      series: [
        {
          name: 'Cosine Annealing LR',
          type: 'line',
          data: trace.cosine_lrs,
          smooth: true,
          showSymbol: false,
          lineStyle: { color: '#1d4ed8', width: 2.5 },
          areaStyle: { color: 'rgba(29, 78, 216, 0.12)' },
        },
      ],
    }),
    [trace]
  );

  return (
    <>
      <div className="card">
        <div className="card-header">
          <div className="card-title">{lang === 'en' ? 'Ill-Conditioned Quadratic Trajectories (κ ≈ 31)' : '病态二次曲面优化轨迹 (κ ≈ 31)'}</div>
        </div>
        <EChartBox option={ravineOption} height={280} />
      </div>

      <div className="card">
        <div className="card-header">
          <div className="card-title">{lang === 'en' ? 'MLP Optimizer Convergence Comparison' : 'MLP 优化器收敛对比'}</div>
          <div className="seg-group">
            <button type="button" className={`seg-btn ${raceMetric === 'loss' ? 'active' : ''}`} onClick={() => setRaceMetric('loss')}>
              {lang === 'en' ? 'Train Loss' : '训练损失'}
            </button>
            <button type="button" className={`seg-btn ${raceMetric === 'acc' ? 'active' : ''}`} onClick={() => setRaceMetric('acc')}>
              {lang === 'en' ? 'Test Acc' : '测试准确率'}
            </button>
          </div>
        </div>
        <EChartBox option={raceOption} height={240} />
      </div>

      <div className="card">
        <div className="card-header">
          <div className="card-title">{lang === 'en' ? 'Cosine Annealing Learning Rate' : '余弦退火学习率'}</div>
        </div>
        <EChartBox option={cosOption} height={185} />
      </div>
    </>
  );
};

export const Unit11CnnViz: React.FC<{ trace: Record<string, any>; lang: 'zh' | 'en' }> = ({ trace, lang }) => {
  const probOption = useMemo<echarts.EChartsCoreOption>(
    () => ({
      tooltip: { trigger: 'axis', axisPointer: { type: 'shadow' } },
      grid: { top: 20, right: 16, bottom: 32, left: 46 },
      xAxis: { type: 'category', data: ['0', '1', '2', '3', '4', '5', '6', '7', '8', '9'] },
      yAxis: { type: 'value', name: 'Prob (%)', max: 100 },
      series: [
        {
          type: 'bar',
          data: (trace.class_probs as number[]).map((v, i) => ({
            value: v,
            itemStyle: { color: i === trace.inspect_digit ? '#0f766e' : i === trace.pred_digit ? '#c2410c' : '#94a3b8' },
          })),
        },
      ],
    }),
    [trace]
  );

  const lossOption = useMemo<echarts.EChartsCoreOption>(
    () => ({
      tooltip: { trigger: 'axis' },
      grid: { top: 20, right: 16, bottom: 36, left: 48 },
      xAxis: { type: 'category', data: trace.epochs, name: 'Epoch', nameLocation: 'middle', nameGap: 22 },
      yAxis: { type: 'value', name: 'CE Loss' },
      series: [
        {
          name: 'MiniLeNet Training Loss',
          type: 'line',
          data: trace.loss_history,
          smooth: true,
          showSymbol: false,
          lineStyle: { color: '#1d4ed8', width: 2.5 },
          areaStyle: { color: 'rgba(29, 78, 216, 0.10)' },
        },
      ],
    }),
    [trace]
  );

  return (
    <>
      <div className="card">
        <div className="card-header">
          <div className="card-title">{lang === 'en' ? `Layer Feature Maps (Digit ${trace.inspect_digit})` : `逐层特征图 (Digit ${trace.inspect_digit})`}</div>
          <span className="tag" style={{ background: trace.pred_digit === trace.inspect_digit ? 'var(--emerald-soft)' : 'var(--vermilion-soft)', color: trace.pred_digit === trace.inspect_digit ? 'var(--emerald)' : 'var(--vermilion)' }}>
            Pred: {trace.pred_digit}
          </span>
        </div>

        <div style={{ display: 'flex', alignItems: 'center', gap: 12, marginBottom: 12 }}>
          <div style={{ textAlign: 'center' }}>
            <MatrixGrid grid={trace.input_8x8} mode="grayscale" cellPx={8} />
            <div className="pixel-caption">Input 8×8</div>
          </div>
          <div style={{ fontSize: 12, fontFamily: 'var(--font-mono)', color: 'var(--ink-secondary)' }}>
            {trace.n_filters} × Conv2d(3×3) → ReLU(6×6) → MaxPool2d(3×3)
          </div>
        </div>

        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fill, minmax(185px, 1fr))', gap: 10 }}>
          {(trace.kernels as any[]).map((k, idx) => {
            const fm = trace.feature_maps[idx];
            return (
              <div key={k.channel} className="pixel-card" style={{ padding: 9 }}>
                <div style={{ fontSize: 11.5, fontWeight: 600, marginBottom: 6 }}>Filter #{k.channel}</div>
                <div style={{ display: 'flex', justifyContent: 'space-around', alignItems: 'flex-end', gap: 6 }}>
                  <div>
                    <MatrixGrid grid={k.grid} mode="diverging" cellPx={12} />
                    <div className="pixel-caption">3×3</div>
                  </div>
                  <div>
                    <MatrixGrid grid={fm.relu_6x6} mode="heat" cellPx={8} />
                    <div className="pixel-caption">ReLU 6×6</div>
                  </div>
                  <div>
                    <MatrixGrid grid={fm.pool_3x3} mode="heat" cellPx={12} />
                    <div className="pixel-caption">Pool 3×3</div>
                  </div>
                </div>
              </div>
            );
          })}
        </div>
      </div>

      <div className="card">
        <div className="card-header">
          <div className="card-title">{lang === 'en' ? 'Softmax Class Probabilities' : 'Softmax 类别概率'}</div>
        </div>
        <EChartBox option={probOption} height={195} />
      </div>

      <div className="card">
        <div className="card-header">
          <div className="card-title">{lang === 'en' ? 'MiniLeNet Training Loss' : 'MiniLeNet 训练损失'}</div>
        </div>
        <EChartBox option={lossOption} height={195} />
      </div>
    </>
  );
};
