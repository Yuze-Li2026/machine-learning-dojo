import React, { useMemo } from 'react';
import type * as echarts from 'echarts';
import { EChartBox } from '../EChartBox';

const COLORS = ['#1d4ed8', '#0f766e', '#c2410c', '#7c3aed', '#d97706', '#be123c'];

export const Unit13GmmViz: React.FC<{ trace: Record<string, any>; lang: 'zh' | 'en' }> = ({ trace, lang }) => {
  const llOption = useMemo<echarts.EChartsCoreOption>(
    () => ({
      tooltip: { trigger: 'axis' },
      grid: { top: 24, right: 18, bottom: 38, left: 60 },
      xAxis: { type: 'category', data: trace.iterations, name: 'EM Iteration', nameLocation: 'middle', nameGap: 24 },
      yAxis: { type: 'value', name: 'Log-Likelihood ℓ(θ)', scale: true },
      series: [
        {
          name: 'Observed Data Log-Likelihood',
          type: 'line',
          data: trace.ll_history,
          smooth: false,
          lineStyle: { color: '#0f766e', width: 2.5 },
          itemStyle: { color: '#0f766e' },
          areaStyle: { color: 'rgba(15, 118, 110, 0.12)' },
        },
      ],
    }),
    [trace]
  );

  const bicOption = useMemo<echarts.EChartsCoreOption>(
    () => ({
      tooltip: { trigger: 'axis' },
      legend: { top: 0, textStyle: { fontSize: 11 } },
      grid: { top: 30, right: 56, bottom: 38, left: 58 },
      xAxis: { type: 'category', data: (trace.k_grid as number[]).map((k) => `K=${k}`), name: 'Components K', nameLocation: 'middle', nameGap: 24 },
      yAxis: [
        { type: 'value', name: lang === 'en' ? 'BIC (lower is better)' : 'BIC (越低越优)', scale: true },
        { type: 'value', name: 'Log-Likelihood', scale: true },
      ],
      series: [
        { name: 'BIC Score', type: 'line', data: trace.bic_scores, lineStyle: { color: '#c2410c', width: 2.6 }, itemStyle: { color: '#c2410c' } },
        { name: 'Final ℓ(θ)', type: 'bar', yAxisIndex: 1, data: trace.ll_by_k, itemStyle: { color: 'rgba(29, 78, 216, 0.25)' } },
      ],
    }),
    [trace, lang]
  );

  const softScatterOption = useMemo<echarts.EChartsCoreOption>(() => {
    const pts = trace.scatter as Array<{ x: number; y: number; cluster: number; confidence: number }>;
    const byCluster: Record<number, number[][]> = {};
    const uncertain: number[][] = [];
    for (const p of pts) {
      (byCluster[p.cluster] ??= []).push([p.x, p.y, p.confidence]);
      if (p.confidence < 85) uncertain.push([p.x, p.y, p.confidence]);
    }
    const series: any[] = Object.entries(byCluster).map(([c, arr]) => ({
      name: `Cluster ${c}`,
      type: 'scatter',
      data: arr,
      symbolSize: 7,
      itemStyle: { color: COLORS[Number(c) % COLORS.length], opacity: 0.8 },
    }));
    series.push({
      name: lang === 'en' ? 'Uncertain Boundary (max γ < 85%)' : '高不确定性边界样本 (max γ < 85%)',
      type: 'scatter',
      data: uncertain,
      symbolSize: 13,
      itemStyle: { color: 'transparent', borderColor: '#dc2626', borderWidth: 2 },
      z: 9,
    });
    return {
      tooltip: {
        formatter: (p: any) =>
          `${p.seriesName}<br/>PC1=${p.value[0]}, PC2=${p.value[1]}<br/>${lang === 'en' ? 'Posterior Confidence' : '后验置信度'}: ${p.value[2]}%`,
      },
      legend: { top: 0, textStyle: { fontSize: 10.5 } },
      grid: { top: 34, right: 18, bottom: 38, left: 48 },
      xAxis: { type: 'value', name: 'PC1', nameLocation: 'middle', nameGap: 24 },
      yAxis: { type: 'value', name: 'PC2' },
      series,
    };
  }, [trace, lang]);

  return (
    <>
      <div className="card">
        <div className="card-header">
          <div className="card-title">{lang === 'en' ? 'EM Log-Likelihood Curve ℓ(θ)' : 'EM 对数似然曲线 ℓ(θ)'}</div>
          <span className="tag">
            π = [{(trace.mixing_weights as number[]).map((w) => `${w}%`).join(', ')}]
          </span>
        </div>
        <EChartBox option={llOption} height={220} />
      </div>

      <div className="card">
        <div className="card-header">
          <div className="card-title">{lang === 'en' ? 'GMM Soft Clustering (2D PCA)' : 'GMM 软聚类分配 (2D PCA)'}</div>
        </div>
        <EChartBox option={softScatterOption} height={265} />
      </div>

      <div className="card">
        <div className="card-header">
          <div className="card-title">{lang === 'en' ? 'BIC Model Selection' : 'BIC 模型选择'}</div>
          <span className="tag">K* = {trace.best_k}</span>
        </div>
        <EChartBox option={bicOption} height={225} />
      </div>
    </>
  );
};

export const Unit14CalibrationShapViz: React.FC<{ trace: Record<string, any>; lang: 'zh' | 'en' }> = ({ trace, lang }) => {
  const relOption = useMemo<echarts.EChartsCoreOption>(() => {
    const beforePts = (trace.bins_before as any[]).map((b) => [b.mean_conf, b.mean_acc]);
    const afterPts = (trace.bins_after as any[]).map((b) => [b.mean_conf, b.mean_acc]);
    return {
      tooltip: { trigger: 'item' },
      legend: { top: 0, textStyle: { fontSize: 11 } },
      grid: { top: 32, right: 18, bottom: 40, left: 50 },
      xAxis: { type: 'value', name: lang === 'en' ? 'Mean Confidence' : '平均预测概率 (Confidence)', min: 0, max: 1, nameLocation: 'middle', nameGap: 24 },
      yAxis: { type: 'value', name: lang === 'en' ? 'Empirical Accuracy' : '实际恶性占比 (Empirical Acc)', min: 0, max: 1 },
      series: [
        { name: lang === 'en' ? 'Perfect Calibration' : '完美校准对角线', type: 'line', data: [[0, 0], [1, 1]], showSymbol: false, lineStyle: { color: '#94a3b8', type: 'dashed', width: 1.8 } },
        { name: lang === 'en' ? `Uncalibrated (ECE=${trace.ece_before})` : `校准前 (ECE=${trace.ece_before})`, type: 'line', data: beforePts, symbolSize: 8, lineStyle: { color: '#c2410c', width: 2.2 }, itemStyle: { color: '#c2410c' } },
        { name: lang === 'en' ? `Temp-Scaled T*=${trace.optimal_T} (ECE=${trace.ece_after})` : `温度校准后 T*=${trace.optimal_T} (ECE=${trace.ece_after})`, type: 'line', data: afterPts, symbolSize: 8, lineStyle: { color: '#0f766e', width: 2.6 }, itemStyle: { color: '#0f766e' } },
      ],
    };
  }, [trace, lang]);

  const tempOption = useMemo<echarts.EChartsCoreOption>(
    () => ({
      tooltip: { trigger: 'axis' },
      grid: { top: 22, right: 18, bottom: 38, left: 52 },
      xAxis: { type: 'category', data: trace.t_grid, name: 'Temperature T', nameLocation: 'middle', nameGap: 24, axisLabel: { interval: 3, fontSize: 10 } },
      yAxis: { type: 'value', name: 'Val NLL', scale: true },
      series: [
        {
          name: 'Validation Cross-Entropy NLL(T)',
          type: 'line',
          data: trace.t_nll,
          smooth: true,
          showSymbol: false,
          lineStyle: { color: '#1d4ed8', width: 2.5 },
          areaStyle: { color: 'rgba(29, 78, 216, 0.10)' },
        },
      ],
    }),
    [trace]
  );

  const shapOption = useMemo<echarts.EChartsCoreOption>(() => {
    const rows = [...(trace.shap_rows as Array<{ feature: string; phi: number; raw_value: number }>)].reverse();
    return {
      tooltip: {
        formatter: (p: any) => {
          const r = rows[p.dataIndex];
          return `${r.feature} (${lang === 'en' ? 'value' : '实测'}=${r.raw_value})<br/>Shapley φ = ${r.phi >= 0 ? '+' : ''}${r.phi}`;
        },
      },
      grid: { top: 18, right: 20, bottom: 30, left: 132 },
      xAxis: { type: 'value', name: 'ΔP(Malignant)' },
      yAxis: { type: 'category', data: rows.map((r) => r.feature), axisLabel: { fontSize: 10.5 } },
      series: [
        {
          type: 'bar',
          data: rows.map((r) => ({
            value: r.phi,
            itemStyle: { color: r.phi >= 0 ? '#c2410c' : '#0f766e' },
          })),
        },
      ],
    };
  }, [trace, lang]);

  const permOption = useMemo<echarts.EChartsCoreOption>(() => {
    const rows = [...(trace.perm_rows as Array<{ feature: string; mean: number; std: number }>)].reverse();
    return {
      tooltip: {
        formatter: (p: any) => {
          const r = rows[p.dataIndex];
          return `${r.feature}: ${lang === 'en' ? 'Acc drop' : '置换跌幅'} ${r.mean}% ± ${r.std}%`;
        },
      },
      grid: { top: 18, right: 20, bottom: 30, left: 132 },
      xAxis: { type: 'value', name: 'Accuracy Drop (%)' },
      yAxis: { type: 'category', data: rows.map((r) => r.feature), axisLabel: { fontSize: 10.5 } },
      series: [{ type: 'bar', data: rows.map((r) => r.mean), itemStyle: { color: '#1d4ed8' } }],
    };
  }, [trace, lang]);

  return (
    <>
      <div className="card">
        <div className="card-header">
          <div className="card-title">{lang === 'en' ? `Reliability Calibration Diagram (T* = ${trace.optimal_T})` : `可靠性校准图 (T* = ${trace.optimal_T})`}</div>
        </div>
        <EChartBox option={relOption} height={245} />
      </div>

      <div className="card">
        <div className="card-header">
          <div className="card-title">
            {lang === 'en'
              ? `Local Shapley Attribution (Case #${trace.patient_idx} · E[f]=${trace.shap_base} → ${trace.patient_prob})`
              : `局部 Shapley 归因 (样本 #${trace.patient_idx} · E[f]=${trace.shap_base} → ${trace.patient_prob})`}
          </div>
          <span className="tag" style={{ background: trace.patient_true === 1 ? 'var(--vermilion-soft)' : 'var(--emerald-soft)', color: trace.patient_true === 1 ? 'var(--vermilion)' : 'var(--emerald)' }}>
            y = {trace.patient_true === 1 ? (lang === 'en' ? '1 (Malignant)' : '1 (恶性)') : (lang === 'en' ? '0 (Benign)' : '0 (良性)')}
          </span>
        </div>
        <EChartBox option={shapOption} height={255} />
      </div>

      <div className="card">
        <div className="card-header">
          <div className="card-title">{lang === 'en' ? 'Permutation Feature Importance' : '置换特征重要性'}</div>
        </div>
        <EChartBox option={permOption} height={240} />
      </div>

      <div className="card">
        <div className="card-header">
          <div className="card-title">{lang === 'en' ? 'Validation NLL(T)' : '验证集 NLL(T)'}</div>
        </div>
        <EChartBox option={tempOption} height={190} />
      </div>
    </>
  );
};

export const Unit15MicroGptViz: React.FC<{ trace: Record<string, any>; lang: 'zh' | 'en' }> = ({ trace, lang }) => {
  const pplOption = useMemo<echarts.EChartsCoreOption>(
    () => ({
      tooltip: { trigger: 'axis' },
      legend: { top: 0, textStyle: { fontSize: 11 } },
      grid: { top: 30, right: 50, bottom: 38, left: 50 },
      xAxis: { type: 'category', data: trace.steps, name: 'Adam Step', nameLocation: 'middle', nameGap: 24 },
      yAxis: [
        { type: 'value', name: 'Perplexity (PPL)' },
        { type: 'value', name: 'CE Loss' },
      ],
      series: [
        { name: 'Perplexity = exp(Loss)', type: 'line', data: trace.ppl_history, showSymbol: false, lineStyle: { color: '#c2410c', width: 2.6 }, areaStyle: { color: 'rgba(194, 65, 12, 0.10)' } },
        { name: 'Next-Token Loss', type: 'line', yAxisIndex: 1, data: trace.loss_history, showSymbol: false, lineStyle: { color: '#1d4ed8', width: 2, type: 'dashed' } },
      ],
    }),
    [trace]
  );

  const attnOption = useMemo<echarts.EChartsCoreOption>(
    () => ({
      tooltip: {
        formatter: (p: any) =>
          `Query '${trace.prompt_tokens[p.value[1]]}' (pos ${p.value[1]}) → Key '${trace.prompt_tokens[p.value[0]]}' (pos ${p.value[0]}) : α = ${p.value[2]}`,
      },
      grid: { top: 18, right: 16, bottom: 36, left: 42 },
      xAxis: { type: 'category', data: trace.prompt_tokens, axisLabel: { fontSize: 10, fontFamily: 'monospace' } },
      yAxis: { type: 'category', data: trace.prompt_tokens, inverse: true, axisLabel: { fontSize: 10, fontFamily: 'monospace' } },
      visualMap: {
        min: 0,
        max: 0.7,
        show: false,
        inRange: { color: ['#f8fafc', '#bfdbfe', '#3b82f6', '#1e3a8a'] },
      },
      series: [{ type: 'heatmap', data: trace.attn_cells }],
    }),
    [trace]
  );

  const top8Option = useMemo<echarts.EChartsCoreOption>(() => {
    const rows = trace.next_top8 as Array<{ token: string; prob: number }>;
    return {
      tooltip: { trigger: 'axis', axisPointer: { type: 'shadow' } },
      grid: { top: 18, right: 16, bottom: 34, left: 48 },
      xAxis: { type: 'category', data: rows.map((r) => `'${r.token}'`), axisLabel: { fontFamily: 'monospace', fontSize: 11 } },
      yAxis: { type: 'value', name: 'Prob (%)' },
      series: [{ type: 'bar', data: rows.map((r) => r.prob), itemStyle: { color: '#0f766e' } }],
    };
  }, [trace]);

  return (
    <>
      <div className="card">
        <div className="card-header">
          <div className="card-title">{lang === 'en' ? 'Autoregressive Decoding Output' : '自回归解码输出'}</div>
          <span className="tag">
            T={trace.temperature}, top_k={trace.top_k}
          </span>
        </div>
        <div
          style={{
            background: 'var(--bg-code)',
            color: '#e6edf3',
            fontFamily: 'var(--font-mono)',
            fontSize: 12.5,
            lineHeight: 1.6,
            padding: '12px 14px',
            borderRadius: 'var(--radius-sm)',
            whiteSpace: 'pre-wrap',
            wordBreak: 'break-word',
          }}
        >
          <span style={{ color: '#58a6ff', fontWeight: 600 }}>{trace.prompt_text}</span>
          <span>{(trace.generated_text as string).slice((trace.prompt_text as string).length)}</span>
        </div>
      </div>

      <div className="card">
        <div className="card-header">
          <div className="card-title">{lang === 'en' ? 'Training Perplexity & Cross-Entropy' : '训练困惑度与交叉熵'}</div>
        </div>
        <EChartBox option={pplOption} height={225} />
      </div>

      <div className="card">
        <div className="card-header">
          <div className="card-title">{lang === 'en' ? 'Causal Self-Attention Matrix' : '因果自注意力矩阵'}</div>
        </div>
        <EChartBox option={attnOption} height={280} />
      </div>

      <div className="card">
        <div className="card-header">
          <div className="card-title">{lang === 'en' ? `Next-Token Top-8 Probabilities (T=${trace.temperature})` : `下一字符 Top-8 概率 (T=${trace.temperature})`}</div>
        </div>
        <EChartBox option={top8Option} height={190} />
      </div>
    </>
  );
};
