import type { DojoUnit, ExperimentRun } from '../types/dojo';

const CODE_PREFIX = 'ml_dojo_code_v2:';
const PASSED_KEY = 'ml_dojo_passed_v2';
const CHECKPOINT_KEY = 'ml_dojo_checkpoints_v2';
const RUNS_PREFIX = 'ml_dojo_runs_v2:';
const THEME_KEY = 'ml_dojo_theme_v3';
const LANG_KEY = 'ml_dojo_lang_v3';

export function loadSavedCode(unitId: string, fallback: string): string {
  try {
    const val = localStorage.getItem(CODE_PREFIX + unitId);
    return val !== null ? val : fallback;
  } catch {
    return fallback;
  }
}

export function saveCode(unitId: string, code: string): void {
  try {
    localStorage.setItem(CODE_PREFIX + unitId, code);
  } catch {
    // Ignore storage quota issues
  }
}

export function clearSavedCode(unitId: string): void {
  try {
    localStorage.removeItem(CODE_PREFIX + unitId);
  } catch {
    // Ignore
  }
}

export function loadPassedUnits(): Set<string> {
  try {
    const raw = localStorage.getItem(PASSED_KEY);
    if (!raw) return new Set();
    return new Set(JSON.parse(raw) as string[]);
  } catch {
    return new Set();
  }
}

export function markUnitPassed(unitId: string): Set<string> {
  const s = loadPassedUnits();
  s.add(unitId);
  try {
    localStorage.setItem(PASSED_KEY, JSON.stringify([...s]));
  } catch {
    // Ignore
  }
  return s;
}

export function loadCheckedCheckpoints(): Record<string, boolean> {
  try {
    const raw = localStorage.getItem(CHECKPOINT_KEY);
    return raw ? (JSON.parse(raw) as Record<string, boolean>) : {};
  } catch {
    return {};
  }
}

export function toggleCheckpoint(key: string): Record<string, boolean> {
  const map = loadCheckedCheckpoints();
  map[key] = !map[key];
  try {
    localStorage.setItem(CHECKPOINT_KEY, JSON.stringify(map));
  } catch {
    // Ignore
  }
  return map;
}

export function loadExperimentRuns(unitId: string): ExperimentRun[] {
  try {
    const raw = localStorage.getItem(RUNS_PREFIX + unitId);
    return raw ? (JSON.parse(raw) as ExperimentRun[]) : [];
  } catch {
    return [];
  }
}

export function appendExperimentRun(unitId: string, run: Omit<ExperimentRun, 'id'>): ExperimentRun[] {
  const existing = loadExperimentRuns(unitId);
  const nextId = existing.length > 0 ? existing[0].id + 1 : 1;
  const updated: ExperimentRun[] = [{ ...run, id: nextId }, ...existing].slice(0, 25);
  try {
    localStorage.setItem(RUNS_PREFIX + unitId, JSON.stringify(updated));
  } catch {
    // Ignore
  }
  return updated;
}

export function clearExperimentRuns(unitId: string): ExperimentRun[] {
  try {
    localStorage.removeItem(RUNS_PREFIX + unitId);
  } catch {
    // Ignore
  }
  return [];
}

export function loadTheme(): 'light' | 'dark' {
  try {
    return localStorage.getItem(THEME_KEY) === 'light' ? 'light' : 'dark';
  } catch {
    return 'dark';
  }
}

export function saveTheme(theme: 'light' | 'dark'): void {
  try {
    localStorage.setItem(THEME_KEY, theme);
  } catch {
    // Ignore
  }
}

export function loadLang(): 'zh' | 'en' {
  try {
    return localStorage.getItem(LANG_KEY) === 'zh' ? 'zh' : 'en';
  } catch {
    return 'en';
  }
}

export function saveLang(lang: 'zh' | 'en'): void {
  try {
    localStorage.setItem(LANG_KEY, lang);
  } catch {
    // Ignore
  }
}

export function buildMarkdownLabReport(unit: DojoUnit, runs: ExperimentRun[]): string {
  const lines: string[] = [
    `# Machine Learning Dojo — Lab Report`,
    ``,
    `- **Unit ${String(unit.order).padStart(2, '0')}**: ${unit.title} (${unit.title_en})`,
    `- **Stage**: ${unit.stage}`,
    `- **Dataset**: \`${unit.dataset_id ?? 'N/A'}\``,
    `- **Exported**: ${new Date().toISOString()}`,
    ``,
    `## Business Scenario`,
    `${unit.business_scenario.problem}`,
    ``,
    `## Recorded Ablation Runs (${runs.length})`,
    ``,
  ];

  if (runs.length === 0) {
    lines.push('_No recorded runs yet._');
  } else {
    const metricKeys = Array.from(new Set(runs.flatMap((r) => Object.keys(r.metrics))));
    const paramKeys = Array.from(new Set(runs.flatMap((r) => Object.keys(r.params))));
    const header = ['Run', 'Time', 'Status', ...paramKeys, ...metricKeys, 'Duration (ms)'];
    lines.push(`| ${header.join(' | ')} |`);
    lines.push(`| ${header.map(() => '---').join(' | ')} |`);
    for (const r of runs) {
      const row = [
        `#${r.id}`,
        r.timestamp,
        r.source === 'reference' ? 'REF DEMO' : r.passed ? 'PASS' : 'FAIL',
        ...paramKeys.map((k) => String(r.params[k] ?? '-')),
        ...metricKeys.map((k) => String(r.metrics[k] ?? '-')),
        r.durationMs.toFixed(1),
      ];
      lines.push(`| ${row.join(' | ')} |`);
    }
  }

  lines.push('', '## Research Reflection Questions', '');
  unit.research_questions.forEach((q, idx) => {
    lines.push(`${idx + 1}. ${q}`);
  });
  return lines.join('\n') + '\n';
}
