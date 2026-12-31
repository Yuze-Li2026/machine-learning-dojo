import React, { useEffect, useRef, useState } from 'react';
import * as echarts from 'echarts';
import { withCanvasTooltips } from '../services/safeRendering';

interface EChartBoxProps {
  option: echarts.EChartsCoreOption;
  height?: number;
}

function readIsDark(): boolean {
  return document.documentElement.getAttribute('data-theme') === 'dark';
}

export const EChartBox: React.FC<EChartBoxProps> = ({ option, height = 300 }) => {
  const hostRef = useRef<HTMLDivElement | null>(null);
  const chartRef = useRef<echarts.ECharts | null>(null);
  const [isDark, setIsDark] = useState<boolean>(() => readIsDark());

  useEffect(() => {
    const mo = new MutationObserver(() => {
      setIsDark(readIsDark());
    });
    mo.observe(document.documentElement, { attributes: true, attributeFilter: ['data-theme'] });
    return () => mo.disconnect();
  }, []);

  useEffect(() => {
    const el = hostRef.current;
    if (!el) return;
    const instance = echarts.init(el, isDark ? 'dark' : undefined, { renderer: 'canvas' });
    chartRef.current = instance;

    const ro = new ResizeObserver(() => {
      instance.resize();
    });
    ro.observe(el);

    return () => {
      ro.disconnect();
      instance.dispose();
      chartRef.current = null;
    };
  }, [isDark]);

  useEffect(() => {
    if (chartRef.current) {
      chartRef.current.setOption(
        {
          backgroundColor: 'transparent',
          ...withCanvasTooltips(option),
        },
        { notMerge: true }
      );
    }
  }, [option, isDark]);

  return <div ref={hostRef} style={{ width: '100%', height: `${height}px` }} />;
};
