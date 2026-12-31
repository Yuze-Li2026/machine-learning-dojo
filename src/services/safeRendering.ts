/** ECharts tooltips are canvas/richText only; do not allow HTML from evaluator traces. */
export function literalTooltipText(value: unknown): string {
  if (typeof value !== 'string' && typeof value !== 'number' && typeof value !== 'boolean') return '—';
  return String(value)
    .slice(0, 4096)
    .replace(/<br\s*\/?>/gi, '\n')
    .replace(/[\u0000-\u0008\u000b\u000c\u000e-\u001f\u007f]/g, '')
    .replace(/[{}]/g, (char) => char === '{' ? '｛' : '｝');
}

function forceTooltip(value: unknown): Record<string, unknown> {
  const cfg = value && typeof value === 'object' ? value as Record<string, unknown> : {};
  const original = cfg.formatter;
  const out: Record<string, unknown> = { ...cfg, renderMode: 'richText', confine: true };
  // RichText draws on the chart canvas. Remove HTML-only configuration and
  // ensure custom callbacks can return only a bounded, literal scalar string.
  delete out.appendTo;
  delete out.appendToBody;
  delete out.extraCssText;
  if (typeof original === 'function') {
    out.formatter = (...args: unknown[]) => literalTooltipText(original(...args));
  }
  return out;
}

export function withCanvasTooltips<T extends Record<string, any>>(option: T): T {
  const tooltip = option.tooltip;
  return {
    ...option,
    tooltip: Array.isArray(tooltip) ? tooltip.map(forceTooltip)
      : tooltip == null || tooltip === false ? { show: false, renderMode: 'richText' }
      : forceTooltip(tooltip)
  };
}
