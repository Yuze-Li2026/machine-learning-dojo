import React, { useMemo } from 'react';
import type * as echarts from 'echarts';
import { EChartBox } from '../EChartBox';

function formatTreeForECharts(node: any): any {
  const countsStr = Object.entries(node.class_counts || {})
    .map(([k, v]) => `C${k}:${v}`)
    .join(' ');
  const labelText = node.is_leaf
    ? `Leaf: Cultivar ${node.prediction}\nn=${node.n_samples} | I=${node.impurity}\n[${countsStr}]`
    : `${node.name}\nn=${node.n_samples} | ΔI=${node.gain}\n[${countsStr}]`;

  return {
    name: labelText,
    itemStyle: {
      color: node.is_leaf ? '#0f766e' : '#1d4ed8',
      borderColor: '#fff',
      borderWidth: 1.5,
    },
    children: (node.children || []).map((c: any) => formatTreeForECharts(c)),
  };
}

export const Unit05TreeViz: React.FC<{ trace: Record<string, any> }> = ({ trace }) => {
  const treeOption = useMemo<echarts.EChartsCoreOption>(
    () => ({
      tooltip: { trigger: 'item', triggerOn: 'mousemove' },
      series: [
        {
          type: 'tree',
          data: [formatTreeForECharts(trace.tree)],
          top: '8%',
          left: '6%',
          bottom: '10%',
          right: '6%',
          orient: 'TB',
          symbolSize: 10,
          expandAndCollapse: false,
          initialTreeDepth: 8,
          label: {
            position: 'top',
            verticalAlign: 'middle',
            align: 'center',
            fontSize: 10,
            lineHeight: 13,
            backgroundColor: '#f8fafc',
            borderColor: '#cbd5e1',
            borderWidth: 1,
            borderRadius: 4,
            padding: [3, 5],
            color: '#0f172a',
          },
          leaves: {
            label: {
              position: 'bottom',
              verticalAlign: 'middle',
              align: 'center',
              backgroundColor: '#f0fdfa',
              borderColor: '#99f6e4',
              color: '#115e59',
            },
          },
          lineStyle: { color: '#94a3b8', width: 1.5, curveness: 0.25 },
        },
      ],
    }),
    [trace]
  );

  const partitionOption = useMemo<echarts.EChartsCoreOption>(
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
        { name: 'Decision Partition', type: 'heatmap', data: trace.partition_cells, silent: true },
        { name: 'Cultivar 0', type: 'scatter', data: trace.scatter_by_class['0'], symbolSize: 7, itemStyle: { color: '#1d4ed8', borderColor: '#fff', borderWidth: 1 }, z: 5 },
        { name: 'Cultivar 1', type: 'scatter', data: trace.scatter_by_class['1'], symbolSize: 7, itemStyle: { color: '#0f766e', borderColor: '#fff', borderWidth: 1 }, z: 5 },
        { name: 'Cultivar 2', type: 'scatter', data: trace.scatter_by_class['2'], symbolSize: 7, itemStyle: { color: '#c2410c', borderColor: '#fff', borderWidth: 1 }, z: 5 },
      ],
    }),
    [trace]
  );

  const depthOption = useMemo<echarts.EChartsCoreOption>(
    () => ({
      tooltip: { trigger: 'axis' },
      legend: { top: 0, textStyle: { fontSize: 11 } },
      grid: { top: 28, right: 16, bottom: 38, left: 48 },
      xAxis: { type: 'category', data: trace.depths, name: 'max_depth', nameLocation: 'middle', nameGap: 24 },
      yAxis: { type: 'value', name: 'Accuracy (%)', min: 50, max: 102 },
      series: [
        { name: 'Train Acc', type: 'line', data: trace.depth_train_acc, lineStyle: { color: '#1d4ed8', width: 2 } },
        { name: 'Test Acc', type: 'line', data: trace.depth_test_acc, lineStyle: { color: '#c2410c', width: 2.5 } },
      ],
    }),
    [trace]
  );

  return (
    <>
      <div className="card">
        <div className="card-header">
          <div className="card-title">CART 决策树结构</div>
          <span className="tag">
            depth={trace.max_depth} · {trace.criterion}
          </span>
        </div>
        <EChartBox option={treeOption} height={320} />
      </div>

      <div className="card">
        <div className="card-header">
          <div className="card-title">特征空间划分 (flavanoids vs. color_intensity)</div>
        </div>
        <EChartBox option={partitionOption} height={260} />
      </div>

      <div className="card">
        <div className="card-header">
          <div className="card-title">树深与泛化准确率</div>
        </div>
        <EChartBox option={depthOption} height={210} />
      </div>
    </>
  );
};

export const Unit06EnsembleViz: React.FC<{ trace: Record<string, any> }> = ({ trace }) => {
  const stageOption = useMemo<echarts.EChartsCoreOption>(
    () => ({
      tooltip: { trigger: 'axis' },
      legend: { top: 0, textStyle: { fontSize: 10.5 } },
      grid: { top: 34, right: 18, bottom: 40, left: 50 },
      xAxis: { type: 'category', data: trace.stages, name: '树数量 M', nameLocation: 'middle', nameGap: 24 },
      yAxis: { type: 'value', name: 'RMSE', scale: true },
      series: [
        { name: 'RF Test RMSE', type: 'line', data: trace.rf_test_rmse, showSymbol: false, lineStyle: { color: '#0f766e', width: 2.5 } },
        { name: 'RF Train RMSE', type: 'line', data: trace.rf_train_rmse, showSymbol: false, lineStyle: { color: '#0f766e', width: 1.5, type: 'dashed' } },
        { name: 'GBDT Test RMSE', type: 'line', data: trace.gbdt_test_rmse, showSymbol: false, lineStyle: { color: '#c2410c', width: 2.5 } },
        { name: 'GBDT Train RMSE', type: 'line', data: trace.gbdt_train_rmse, showSymbol: false, lineStyle: { color: '#c2410c', width: 1.5, type: 'dashed' } },
      ],
    }),
    [trace]
  );

  const residOption = useMemo<echarts.EChartsCoreOption>(
    () => ({
      tooltip: { trigger: 'axis' },
      grid: { top: 24, right: 18, bottom: 38, left: 52 },
      xAxis: {
        type: 'category',
        data: (trace.residual_stds as number[]).map((_, i) => `Stage ${i}`),
        axisLabel: { interval: 3, fontSize: 10 },
      },
      yAxis: { type: 'value', name: 'Std(y - F_m)', scale: true },
      series: [
        {
          name: '伪残差标准差',
          type: 'line',
          data: trace.residual_stds,
          smooth: true,
          lineStyle: { color: '#1d4ed8', width: 2.5 },
          areaStyle: { color: 'rgba(29, 78, 216, 0.12)' },
        },
      ],
    }),
    [trace]
  );

  const impOption = useMemo<echarts.EChartsCoreOption>(() => {
    const rows = [...(trace.feature_importances as Array<{ feature: string; gbdt: number; rf: number }>)].reverse();
    return {
      tooltip: { trigger: 'axis', axisPointer: { type: 'shadow' } },
      legend: { top: 0, textStyle: { fontSize: 11 } },
      grid: { top: 28, right: 18, bottom: 26, left: 118 },
      xAxis: { type: 'value', name: 'Gain Share' },
      yAxis: { type: 'category', data: rows.map((r) => r.feature), axisLabel: { fontSize: 10.5 } },
      series: [
        { name: 'GBDT', type: 'bar', data: rows.map((r) => r.gbdt), itemStyle: { color: '#c2410c' } },
        { name: 'Random Forest', type: 'bar', data: rows.map((r) => r.rf), itemStyle: { color: '#0f766e' } },
      ],
    };
  }, [trace]);

  return (
    <>
      <div className="card">
        <div className="card-header">
          <div className="card-title">Random Forest vs. GBDT 误差曲线</div>
          <span className="tag">Single Tree RMSE={trace.single_tree_rmse}</span>
        </div>
        <EChartBox option={stageOption} height={265} />
      </div>

      <div className="card">
        <div className="card-header">
          <div className="card-title">GBDT 伪残差标准差</div>
          <span className="tag">η = {trace.learning_rate}</span>
        </div>
        <EChartBox option={residOption} height={205} />
      </div>

      <div className="card">
        <div className="card-header">
          <div className="card-title">特征分裂增益重要性</div>
        </div>
        <EChartBox option={impOption} height={275} />
      </div>
    </>
  );
};

export const Unit07SvmViz: React.FC<{ trace: Record<string, any> }> = ({ trace }) => {
  const marginOption = useMemo<echarts.EChartsCoreOption>(
    () => ({
      tooltip: { trigger: 'item' },
      legend: { top: 0, textStyle: { fontSize: 10.5 } },
      grid: { top: 32, right: 20, bottom: 42, left: 48 },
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
        min: -2.2,
        max: 2.2,
        show: false,
        inRange: { color: ['#0f766e', '#99f6e4', '#ffffff', '#fed7aa', '#c2410c'] },
      },
      series: [
        { name: 'Decision f(x)', type: 'heatmap', data: trace.surface, silent: true },
        { name: '良性', type: 'scatter', data: trace.benign_pts, symbolSize: 5, itemStyle: { color: '#0f766e' }, z: 4 },
        { name: '恶性', type: 'scatter', data: trace.malignant_pts, symbolSize: 5, itemStyle: { color: '#991b1b' }, z: 4 },
        {
          name: '支持向量 (y·f(x)≤1)',
          type: 'scatter',
          data: trace.support_vectors,
          symbolSize: 11,
          itemStyle: { color: 'transparent', borderColor: '#1e3a8a', borderWidth: 2 },
          z: 8,
        },
      ],
    }),
    [trace]
  );

  const gramOption = useMemo<echarts.EChartsCoreOption>(() => {
    const labels = Array.from({ length: trace.gram_size }, (_, i) =>
      i < trace.gram_split_at ? `B${i}` : `M${i - trace.gram_split_at}`
    );
    return {
      tooltip: {
        formatter: (p: any) => `${labels[p.value[1]]} ↔ ${labels[p.value[0]]} : K = ${p.value[2]}`,
      },
      grid: { top: 20, right: 20, bottom: 32, left: 36 },
      xAxis: { type: 'category', data: labels, axisLabel: { interval: 5, fontSize: 9.5 } },
      yAxis: { type: 'category', data: labels, axisLabel: { interval: 5, fontSize: 9.5 } },
      visualMap: {
        min: 0,
        max: 1,
        orient: 'horizontal',
        left: 'center',
        bottom: 0,
        itemWidth: 10,
        itemHeight: 80,
        textStyle: { fontSize: 10 },
        inRange: { color: ['#f8fafc', '#bfdbfe', '#3b82f6', '#1e3a8a'] },
      },
      series: [{ type: 'heatmap', data: trace.gram_cells }],
    };
  }, [trace]);

  return (
    <>
      <div className="card">
        <div className="card-header">
          <div className="card-title">RBF 核决策边界与支持向量</div>
          <span className="tag">
            C={trace.C}, γ={trace.gamma}
          </span>
        </div>
        <EChartBox option={marginOption} height={290} />
      </div>

      <div className="card">
        <div className="card-header">
          <div className="card-title">RBF 核 Gram 矩阵 (36×36)</div>
        </div>
        <EChartBox option={gramOption} height={295} />
      </div>
    </>
  );
};
