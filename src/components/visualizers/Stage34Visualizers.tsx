import React, { useMemo, useState } from 'react';
import type * as echarts from 'echarts';
import { EChartBox } from '../EChartBox';

const CLUSTER_COLORS = [
  '#1d4ed8',
  '#c2410c',
  '#0f766e',
  '#7c3aed',
  '#d97706',
  '#be123c',
  '#0284c7',
  '#4d7c0f',
  '#9333ea',
  '#334155',
];

const PixelGrid8x8: React.FC<{ grid: number[][]; mode: 'grayscale' | 'diverging'; size?: number }> = ({
  grid,
  mode,
  size = 72,
}) => {
  const flat = grid.flat();
  const maxAbs = Math.max(1e-6, ...flat.map((v) => Math.abs(v)));
  const maxPos = Math.max(1e-6, ...flat);

  return (
    <div
      className="pixel-canvas"
      style={{ width: size, height: size }}
    >
      {flat.map((v, idx) => {
        let bg = '#fff';
        if (mode === 'grayscale') {
          const t = Math.max(0, Math.min(1, v / maxPos));
          const shade = Math.round(255 * (1 - t));
          bg = `rgb(${shade}, ${shade}, ${shade})`;
        } else {
          const t = Math.max(-1, Math.min(1, v / maxAbs));
          if (t >= 0) {
            const g = Math.round(255 - t * 175);
            const b = Math.round(255 - t * 40);
            bg = `rgb(${Math.round(255 - t * 225)}, ${g}, ${b})`;
          } else {
            const a = -t;
            bg = `rgb(${Math.round(255 - a * 55)}, ${Math.round(255 - a * 185)}, ${Math.round(255 - a * 215)})`;
          }
        }
        return <div key={idx} style={{ background: bg }} />;
      })}
    </div>
  );
};

export const Unit08PcaKmeansViz: React.FC<{ trace: Record<string, any>; lang: 'zh' | 'en' }> = ({ trace, lang }) => {
  const screeOption = useMemo<echarts.EChartsCoreOption>(
    () => ({
      tooltip: { trigger: 'axis' },
      legend: { top: 0, textStyle: { fontSize: 11 } },
      grid: { top: 30, right: 48, bottom: 38, left: 46 },
      xAxis: { type: 'category', data: trace.scree_dims, name: lang === 'en' ? 'Component' : '主成分序号', nameLocation: 'middle', nameGap: 24 },
      yAxis: [
        { type: 'value', name: lang === 'en' ? 'Var %' : '单维方差 %' },
        { type: 'value', name: lang === 'en' ? 'Cum %' : '累计方差 %', min: 0, max: 100 },
      ],
      series: [
        { name: lang === 'en' ? 'Explained Variance (%)' : '单维解释方差 (%)', type: 'bar', data: trace.scree_var, itemStyle: { color: '#60a5fa' } },
        { name: lang === 'en' ? 'Cumulative Variance (%)' : '累计解释方差 (%)', type: 'line', yAxisIndex: 1, data: trace.scree_cum, showSymbol: false, lineStyle: { color: '#c2410c', width: 2.5 } },
      ],
    }),
    [trace, lang]
  );

  const clusterOption = useMemo<echarts.EChartsCoreOption>(() => {
    const byCluster: Record<number, number[][]> = {};
    for (const pt of trace.scatter as Array<{ x: number; y: number; cluster: number }>) {
      (byCluster[pt.cluster] ??= []).push([pt.x, pt.y]);
    }

    const scatterSeries = Object.entries(byCluster).map(([c, pts]) => ({
      name: `Cluster ${c}`,
      type: 'scatter',
      data: pts,
      symbolSize: 5,
      itemStyle: { color: CLUSTER_COLORS[Number(c) % CLUSTER_COLORS.length], opacity: 0.55 },
    }));

    const pathSeries = (trace.centroid_paths as number[][][]).map((path, idx) => ({
      name: `Centroid ${idx} Path`,
      type: 'line',
      data: path,
      symbol: 'circle',
      symbolSize: 6,
      lineStyle: { color: '#d97706', width: 2.2 },
      itemStyle: { color: CLUSTER_COLORS[idx % CLUSTER_COLORS.length], borderColor: '#ffffff', borderWidth: 1.5 },
      z: 8,
    }));

    return {
      tooltip: { trigger: 'item' },
      grid: { top: 20, right: 18, bottom: 38, left: 46 },
      xAxis: { type: 'value', name: 'PC1', nameLocation: 'middle', nameGap: 24 },
      yAxis: { type: 'value', name: 'PC2' },
      series: [...scatterSeries, ...pathSeries],
    };
  }, [trace]);

  return (
    <>
      <div className="card">
        <div className="card-header">
          <div className="card-title">{lang === 'en' ? 'Top 8 Principal Components (Eigen-Digits)' : '前 8 主成分 (Eigen-Digits)'}</div>
        </div>
        <div className="pixel-gallery">
          {(trace.eigen_digits as any[]).map((ed) => (
            <div key={ed.index} className="pixel-card">
              <PixelGrid8x8 grid={ed.grid} mode="diverging" size={68} />
              <div className="pixel-caption">
                PC{ed.index} ({ed.var_ratio}%)
              </div>
            </div>
          ))}
        </div>
      </div>

      <div className="card">
        <div className="card-header">
          <div className="card-title">{lang === 'en' ? `PCA Low-Rank Reconstruction (k = ${trace.n_components})` : `PCA 低秩重构 (k = ${trace.n_components})`}</div>
        </div>
        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(175px, 1fr))', gap: 10 }}>
          {(trace.reconstructions as any[]).map((rec) => (
            <div key={rec.digit} className="pixel-card" style={{ padding: 10 }}>
              <div style={{ fontSize: 11.5, fontWeight: 600, marginBottom: 6 }}>
                Digit {rec.digit} · MSE={rec.mse}
              </div>
              <div style={{ display: 'flex', justifyContent: 'center', gap: 10 }}>
                <div>
                  <PixelGrid8x8 grid={rec.original} mode="grayscale" size={60} />
                  <div className="pixel-caption">64D</div>
                </div>
                <div>
                  <PixelGrid8x8 grid={rec.reconstructed} mode="grayscale" size={60} />
                  <div className="pixel-caption">{trace.n_components}D</div>
                </div>
              </div>
            </div>
          ))}
        </div>
      </div>

      <div className="card">
        <div className="card-header">
          <div className="card-title">{lang === 'en' ? 'Explained Variance (Scree Plot)' : '方差解释率 (Scree Plot)'}</div>
        </div>
        <EChartBox option={screeOption} height={220} />
      </div>

      <div className="card">
        <div className="card-header">
          <div className="card-title">{lang === 'en' ? 'PCA Projection & K-Means++ Centroid Drift' : 'PCA 投影与 K-Means++ 质心轨迹'}</div>
        </div>
        <EChartBox option={clusterOption} height={270} />
      </div>
    </>
  );
};

export const Unit09NeuralViz: React.FC<{ trace: Record<string, any>; lang: 'zh' | 'en' }> = ({ trace, lang }) => {
  // Deterministic layered DAG layout for the real Value.backward() computation graph
  const dagLayout = useMemo(() => {
    const dag = trace.dag as { nodes: Array<{ id: string; label: string; op: string; data: number; grad: number }>; edges: Array<{ source: string; target: string }> } | null;
    if (!dag) return null;

    const parentsMap = new Map<string, string[]>();
    for (const n of dag.nodes) parentsMap.set(n.id, []);
    for (const e of dag.edges) parentsMap.get(e.target)?.push(e.source);

    const depth = new Map<string, number>();
    const getDepth = (id: string): number => {
      if (depth.has(id)) return depth.get(id)!;
      const ps = parentsMap.get(id) ?? [];
      const d = ps.length === 0 ? 0 : 1 + Math.max(...ps.map(getDepth));
      depth.set(id, d);
      return d;
    };
    for (const n of dag.nodes) getDepth(n.id);

    const layers = new Map<number, typeof dag.nodes>();
    for (const n of dag.nodes) {
      const d = depth.get(n.id) ?? 0;
      const arr = layers.get(d) ?? [];
      arr.push(n);
      layers.set(d, arr);
    }

    const maxDepth = Math.max(...layers.keys());
    const colGap = 152;
    const rowGap = 76;
    const pos = new Map<string, { x: number; y: number }>();
    let maxRows = 1;

    for (const [d, list] of layers.entries()) {
      maxRows = Math.max(maxRows, list.length);
      list.forEach((n, idx) => {
        pos.set(n.id, { x: 24 + d * colGap, y: 24 + idx * rowGap });
      });
    }

    return {
      nodes: dag.nodes,
      edges: dag.edges,
      pos,
      width: (maxDepth + 1) * colGap + 30,
      height: maxRows * rowGap + 36,
    };
  }, [trace.dag]);

  const trainingOption = useMemo<echarts.EChartsCoreOption>(
    () => ({
      tooltip: { trigger: 'axis' },
      legend: { top: 0, textStyle: { fontSize: 11 } },
      grid: { top: 30, right: 48, bottom: 38, left: 48 },
      xAxis: { type: 'category', data: trace.epochs, name: 'Epoch', nameLocation: 'middle', nameGap: 24 },
      yAxis: [
        { type: 'value', name: 'CE Loss' },
        { type: 'value', name: '||∇W||₂' },
      ],
      series: [
        { name: 'Training Loss', type: 'line', data: trace.loss_history, showSymbol: false, lineStyle: { color: '#1d4ed8', width: 2.5 } },
        { name: '||∇W₁||₂ (Hidden)', type: 'line', yAxisIndex: 1, data: trace.grad_norm_w1, showSymbol: false, lineStyle: { color: '#0f766e', width: 2 } },
        { name: '||∇W₂||₂ (Output)', type: 'line', yAxisIndex: 1, data: trace.grad_norm_w2, showSymbol: false, lineStyle: { color: '#c2410c', width: 2 } },
      ],
    }),
    [trace]
  );

  return (
    <>
      {dagLayout && (
        <div className="card">
          <div className="card-header">
            <div className="card-title">{lang === 'en' ? 'Autograd Computation Graph (val / grad)' : 'Autograd 计算图 (val / grad)'}</div>
          </div>
          <div style={{ overflowX: 'auto' }}>
            <svg width={dagLayout.width} height={dagLayout.height} style={{ display: 'block' }}>
              <defs>
                <marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
                  <path d="M 0 1 L 10 5 L 0 9 z" fill="var(--ink-muted)" />
                </marker>
              </defs>
              {dagLayout.edges.map((e, i) => {
                const p1 = dagLayout.pos.get(e.source)!;
                const p2 = dagLayout.pos.get(e.target)!;
                return (
                  <line
                    key={i}
                    x1={p1.x + 116}
                    y1={p1.y + 27}
                    x2={p2.x - 2}
                    y2={p2.y + 27}
                    stroke="var(--border-strong)"
                    strokeWidth="1.5"
                    markerEnd="url(#arrow)"
                  />
                );
              })}
              {dagLayout.nodes.map((n) => {
                const p = dagLayout.pos.get(n.id)!;
                const isRoot = n.op === '';
                return (
                  <g key={n.id} transform={`translate(${p.x}, ${p.y})`}>
                    <rect
                      width="116"
                      height="54"
                      rx="5"
                      fill={isRoot ? 'var(--bg-subtle)' : 'var(--bg-surface)'}
                      stroke="var(--border-strong)"
                      strokeWidth="1.2"
                    />
                    <text x="8" y="16" fontSize="11" fontWeight="600" fill="var(--ink-primary)">
                      {n.label} {n.op ? `[${n.op}]` : ''}
                    </text>
                    <text x="8" y="32" fontSize="10.5" fontFamily="monospace" fill="var(--accent-blue)">
                      val: {n.data.toFixed(2)}
                    </text>
                    <text x="8" y="46" fontSize="10.5" fontFamily="monospace" fill="var(--vermilion)" fontWeight="600">
                      grad: {n.grad.toFixed(2)}
                    </text>
                  </g>
                );
              })}
            </svg>
          </div>
        </div>
      )}

      {trace.loss_history?.length > 0 && (
        <>
          <div className="card">
            <div className="card-header">
              <div className="card-title">{lang === 'en' ? 'MLP Loss & Gradient Norms' : 'MLP 损失与梯度范数'}</div>
              <span className="tag">H={trace.hidden_dim}, lr={trace.lr}</span>
            </div>
            <EChartBox option={trainingOption} height={225} />
          </div>

          <div className="card">
            <div className="card-header">
              <div className="card-title">{lang === 'en' ? 'Hidden Layer Weights W₁ (8×8)' : '隐藏层权重矩阵 W₁ (8×8)'}</div>
            </div>
            <div className="pixel-gallery">
              {(trace.filters as any[]).map((f) => (
                <div key={f.unit} className="pixel-card">
                  <PixelGrid8x8 grid={f.grid} mode="diverging" size={66} />
                  <div className="pixel-caption">
                    H#{f.unit} (‖w‖={f.norm})
                  </div>
                </div>
              ))}
            </div>
          </div>

          <div className="card">
            <div className="card-header">
              <div className="card-title">{lang === 'en' ? 'Test Set Sample Predictions' : '测试集预测抽检'}</div>
            </div>
            <div className="pixel-gallery">
              {(trace.sample_predictions as any[]).map((s) => (
                <div
                  key={s.true_label}
                  className="pixel-card"
                  style={{
                    borderColor: s.correct ? 'var(--emerald-border)' : 'var(--vermilion-border)',
                    background: s.correct ? 'var(--emerald-soft)' : 'var(--vermilion-soft)',
                  }}
                >
                  <PixelGrid8x8 grid={s.grid} mode="grayscale" size={58} />
                  <div className="pixel-caption" style={{ fontWeight: 700, color: s.correct ? 'var(--emerald)' : 'var(--vermilion)' }}>
                    {s.true_label} → {s.pred_label}
                  </div>
                  <div className="pixel-caption">{s.confidence}%</div>
                </div>
              ))}
            </div>
          </div>
        </>
      )}
    </>
  );
};

export const Unit12AttentionViz: React.FC<{ trace: Record<string, any>; lang: 'zh' | 'en' }> = ({ trace, lang }) => {
  const [selectedHead, setSelectedHead] = useState(0);
  const head = (trace.heads as any[])[selectedHead] ?? trace.heads[0];

  const attnOption = useMemo<echarts.EChartsCoreOption>(
    () => ({
      tooltip: {
        formatter: (p: any) =>
          `Query ${trace.row_labels[p.value[1]]} → Key ${trace.row_labels[p.value[0]]} : α = ${p.value[2]}`,
      },
      grid: { top: 20, right: 20, bottom: 44, left: 54 },
      xAxis: { type: 'category', data: trace.row_labels, name: 'Key Position', nameLocation: 'middle', nameGap: 26, axisLabel: { fontSize: 10.5 } },
      yAxis: { type: 'category', data: trace.row_labels, inverse: true, name: 'Query', axisLabel: { fontSize: 10.5 } },
      visualMap: {
        min: 0,
        max: 1,
        show: false,
        inRange: { color: ['#f8fafc', '#bfdbfe', '#3b82f6', '#1e3a8a'] },
      },
      series: [
        {
          type: 'heatmap',
          data: head.cells,
          label: { show: true, fontSize: 9.5, formatter: (p: any) => (p.value[2] >= 0.01 ? p.value[2].toFixed(2) : '') },
        },
      ],
    }),
    [trace, head]
  );

  const entropyOption = useMemo<echarts.EChartsCoreOption>(
    () => ({
      tooltip: { trigger: 'axis' },
      legend: { top: 0, textStyle: { fontSize: 11 } },
      grid: { top: 30, right: 18, bottom: 40, left: 52 },
      xAxis: { type: 'category', data: (trace.dims as number[]).map((d) => `d_k=${d}`), name: 'Head Dimension d_k', nameLocation: 'middle', nameGap: 25 },
      yAxis: { type: 'value', name: 'Attention Entropy (bits)', min: 0 },
      series: [
        { name: lang === 'en' ? '1/√d_k Scaled (Stable)' : '开启 1/√d_k 缩放 (稳定)', type: 'line', data: trace.ent_scaled, lineStyle: { color: '#0f766e', width: 2.5 }, itemStyle: { color: '#0f766e' } },
        { name: lang === 'en' ? 'Unscaled (Entropy Collapse)' : '关闭缩放 (Softmax 熵坍缩)', type: 'line', data: trace.ent_unscaled, lineStyle: { color: '#c2410c', width: 2.5 }, itemStyle: { color: '#c2410c' } },
      ],
    }),
    [trace, lang]
  );

  const depthOption = useMemo<echarts.EChartsCoreOption | null>(() => {
    if (!trace.depth_layers) return null;
    return {
      tooltip: { trigger: 'axis' },
      legend: { top: 0, textStyle: { fontSize: 11 } },
      grid: { top: 30, right: 18, bottom: 38, left: 52 },
      xAxis: { type: 'category', data: trace.depth_layers, name: 'Transformer Depth (L0 → L8)', nameLocation: 'middle', nameGap: 24 },
      yAxis: { type: 'value', name: 'Token RMS Norm', scale: true },
      series: [
        { name: lang === 'en' ? 'Pre-LN (Modern LLM · Clean Residual)' : 'Pre-LN (现代 LLM · 残差主干通畅)', type: 'line', data: trace.pre_ln_rms, lineStyle: { color: '#0f766e', width: 2.5 } },
        { name: lang === 'en' ? 'Post-LN (2017 · Per-Layer Reset)' : 'Post-LN (原始 2017 · 每层强制重置)', type: 'line', data: trace.post_ln_rms, lineStyle: { color: '#1d4ed8', width: 2.2, type: 'dashed' } },
      ],
    };
  }, [trace, lang]);

  const peOption = useMemo<echarts.EChartsCoreOption>(
    () => ({
      tooltip: { trigger: 'item' },
      grid: { top: 16, right: 16, bottom: 32, left: 42 },
      xAxis: { type: 'category', data: Array.from({ length: trace.pe_cols }, (_, i) => i), name: 'Dim i', nameLocation: 'middle', nameGap: 20, axisLabel: { interval: 3, fontSize: 10 } },
      yAxis: { type: 'category', data: Array.from({ length: trace.pe_rows }, (_, i) => `P${i}`), axisLabel: { interval: 2, fontSize: 10 } },
      visualMap: {
        min: -1,
        max: 1,
        show: false,
        inRange: { color: ['#c2410c', '#fed7aa', '#ffffff', '#bfdbfe', '#1d4ed8'] },
      },
      series: [{ type: 'heatmap', data: trace.pe_cells }],
    }),
    [trace]
  );

  return (
    <>
      <div className="card">
        <div className="card-header">
          <div className="card-title">{lang === 'en' ? `Multi-Head Attention Weights (Digit ${trace.sample_digit})` : `多头注意力权重 (Digit ${trace.sample_digit})`}</div>
          <div className="seg-group">
            {(trace.heads as any[]).map((h, i) => (
              <button
                key={h.head}
                type="button"
                className={`seg-btn ${selectedHead === i ? 'active' : ''}`}
                style={{ padding: '2px 7px' }}
                onClick={() => setSelectedHead(i)}
              >
                H{h.head}
              </button>
            ))}
          </div>
        </div>
        <div style={{ display: 'flex', alignItems: 'center', gap: 12, marginBottom: 8 }}>
          <PixelGrid8x8 grid={trace.digit_grid} mode="grayscale" size={56} />
          <div style={{ fontSize: 12, fontFamily: 'var(--font-mono)', color: 'var(--ink-secondary)', lineHeight: 1.6 }}>
            <div>Row 0..7 (8×8 scan) · {trace.causal ? 'Causal mask' : 'Bidirectional'}</div>
            <div>Head {head.head} entropy = {head.entropy} bits</div>
          </div>
        </div>
        <EChartBox option={attnOption} height={280} />
      </div>

      <div className="card">
        <div className="card-header">
          <div className="card-title">{lang === 'en' ? '1/√d_k Scaling & Attention Entropy (Vaswani et al., 2017)' : '1/√d_k 缩放与注意力熵 (Vaswani et al., 2017)'}</div>
        </div>
        <EChartBox option={entropyOption} height={225} />
      </div>

      {depthOption && (
        <div className="card">
          <div className="card-header">
            <div className="card-title">{lang === 'en' ? '8-Layer Residual Norm: Pre-LN vs. Post-LN' : '8 层残差流范数：Pre-LN vs. Post-LN'}</div>
          </div>
          <EChartBox option={depthOption} height={215} />
        </div>
      )}

      <div className="card">
        <div className="card-header">
          <div className="card-title">{lang === 'en' ? 'Sinusoidal Positional Encoding PE(pos, i)' : '正弦位置编码 PE(pos, i)'}</div>
        </div>
        <EChartBox option={peOption} height={215} />
      </div>
    </>
  );
};
