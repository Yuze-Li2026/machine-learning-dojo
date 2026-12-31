import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { Moon, PanelLeftClose, PanelLeftOpen, Sun } from 'lucide-react';
import type {
  CurriculumBundle,
  DatasetEntry,
  DojoUnit,
  EngineStatus,
  EvaluationResult,
  ExperimentRun,
  PrimarySource,
} from './types/dojo';
import { dojoEngine } from './services/engine';
import {
  appendExperimentRun,
  clearExperimentRuns,
  clearSavedCode,
  loadCheckedCheckpoints,
  loadExperimentRuns,
  loadLang,
  loadPassedUnits,
  loadSavedCode,
  loadTheme,
  markUnitPassed,
  saveCode,
  saveLang,
  saveTheme,
  toggleCheckpoint,
} from './services/storage';
import { Sidebar } from './components/Sidebar';
import { TheoryPanel } from './components/TheoryPanel';
import { CodeWorkspace } from './components/CodeWorkspace';
import { ComputationVisualizer } from './components/ComputationVisualizer';
import { ExperimentTracker } from './components/ExperimentTracker';
import { ProvenanceModal } from './components/ProvenanceModal';
import { CodeDiffModal } from './components/CodeDiffModal';

function defaultParamsFor(unit: DojoUnit): Record<string, number | string> {
  const out: Record<string, number | string> = {};
  for (const c of unit.visualizer.controls) {
    out[c.key] = c.default;
  }
  return out;
}

export default function App() {
  const [bundle, setBundle] = useState<CurriculumBundle | null>(null);
  const [bootError, setBootError] = useState<string | null>(null);
  const [engineStatus, setEngineStatus] = useState<EngineStatus>({
    mode: 'local',
    ready: false,
    label: 'Python',
    detail: '',
  });
  const [theme, setTheme] = useState<'light' | 'dark'>(() => loadTheme());
  const [lang, setLang] = useState<'zh' | 'en'>(() => loadLang());
  const [sidebarOpen, setSidebarOpen] = useState(true);
  const [selectedUnitId, setSelectedUnitId] = useState<string>('linear-regression');
  const [centerTab, setCenterTab] = useState<'theory' | 'code'>('theory');
  const [rightTab, setRightTab] = useState<'viz' | 'experiments'>('viz');
  const [showProvenance, setShowProvenance] = useState(false);
  const [showDiff, setShowDiff] = useState(false);

  const [codeByUnit, setCodeByUnit] = useState<Record<string, string>>({});
  const [paramsByUnit, setParamsByUnit] = useState<Record<string, Record<string, number | string>>>({});
  const [resultsByUnit, setResultsByUnit] = useState<Record<string, EvaluationResult | null>>({});
  const [runsByUnit, setRunsByUnit] = useState<Record<string, ExperimentRun[]>>({});
  const [passedUnits, setPassedUnits] = useState<Set<string>>(() => loadPassedUnits());
  const [checkedMap, setCheckedMap] = useState<Record<string, boolean>>(() => loadCheckedCheckpoints());
  const [running, setRunning] = useState(false);

  const debounceRef = useRef<number | null>(null);
  const runInFlightRef = useRef(false);

  useEffect(() => {
    document.documentElement.setAttribute('data-theme', theme);
    saveTheme(theme);
  }, [theme]);

  useEffect(() => {
    document.documentElement.lang = lang === 'zh' ? 'zh-CN' : 'en';
    saveLang(lang);
  }, [lang]);

  useEffect(() => {
    return () => {
      if (debounceRef.current) {
        window.clearTimeout(debounceRef.current);
      }
    };
  }, []);

  useEffect(() => {
    const unsub = dojoEngine.subscribe((s) => setEngineStatus(s));
    dojoEngine
      .bootstrap()
      .then(({ bundle: loaded, status }) => {
        setBundle(loaded);
        setEngineStatus(status);
        const initCode: Record<string, string> = {};
        const initParams: Record<string, Record<string, number | string>> = {};
        const initRuns: Record<string, ExperimentRun[]> = {};
        for (const u of loaded.units) {
          initCode[u.id] = loadSavedCode(u.id, u.starter_code);
          initParams[u.id] = defaultParamsFor(u);
          initRuns[u.id] = loadExperimentRuns(u.id);
        }
        setCodeByUnit(initCode);
        setParamsByUnit(initParams);
        setRunsByUnit(initRuns);
        if (loaded.units.length > 0) {
          setSelectedUnitId(loaded.units[0].id);
        }
      })
      .catch((err) => {
        setBootError(err?.message ?? String(err));
      });
    return unsub;
  }, []);

  const sourceMap = useMemo<Record<string, PrimarySource>>(() => {
    const map: Record<string, PrimarySource> = {};
    for (const s of bundle?.provenance.sources ?? []) map[s.id] = s;
    return map;
  }, [bundle]);

  const datasetMap = useMemo<Record<string, DatasetEntry>>(() => {
    const map: Record<string, DatasetEntry> = {};
    for (const d of bundle?.datasets ?? []) map[d.id] = d;
    return map;
  }, [bundle]);

  const unitIndex = useMemo(() => {
    if (!bundle) return -1;
    const idx = bundle.units.findIndex((u) => u.id === selectedUnitId);
    return idx >= 0 ? idx : bundle.units.length > 0 ? 0 : -1;
  }, [bundle, selectedUnitId]);

  const unit = unitIndex >= 0 && bundle ? bundle.units[unitIndex] : null;
  const prevUnit = unitIndex > 0 && bundle ? bundle.units[unitIndex - 1] : null;
  const nextUnit = bundle && unitIndex >= 0 && unitIndex < bundle.units.length - 1 ? bundle.units[unitIndex + 1] : null;

  const handleSelectUnit = useCallback((id: string) => {
    if (debounceRef.current) {
      window.clearTimeout(debounceRef.current);
      debounceRef.current = null;
    }
    setSelectedUnitId(id);
    setRightTab('viz');
  }, []);

  const executeUnit = useCallback(
    async (
      targetUnit: DojoUnit,
      codeToRun: string,
      paramsToUse: Record<string, number | string>,
      source: 'user' | 'reference' = 'user'
    ) => {
      // Preserve the current security review's synchronous run lock.
      if (runInFlightRef.current) return;
      runInFlightRef.current = true;
      if (debounceRef.current !== null) {
        window.clearTimeout(debounceRef.current);
        debounceRef.current = null;
      }
      setRunning(true);
      try {
        const rawRes = await dojoEngine.evaluate(targetUnit.id, codeToRun, paramsToUse);
        const res: EvaluationResult = { ...rawRes, source };
        setResultsByUnit((prev) => ({ ...prev, [targetUnit.id]: res }));
        const now = new Date();
        const ts = `${String(now.getHours()).padStart(2, '0')}:${String(now.getMinutes()).padStart(2, '0')}:${String(now.getSeconds()).padStart(2, '0')}`;
        const updatedRuns = appendExperimentRun(targetUnit.id, {
          unitId: targetUnit.id,
          timestamp: ts,
          passed: res.passed,
          source,
          durationMs: res.duration_ms,
          params: { ...paramsToUse },
          metrics: { ...(res.metrics ?? {}) },
        });
        setRunsByUnit((prev) => ({ ...prev, [targetUnit.id]: updatedRuns }));

        // Only editor-draft test runs count toward draft-pass history;
        // reference demos never mark a unit as completed.
        if (res.passed && source === 'user') {
          setPassedUnits(markUnitPassed(targetUnit.id));
        }
      } catch (err: any) {
        setResultsByUnit((prev) => ({
          ...prev,
          [targetUnit.id]: {
            unit_id: targetUnit.id,
            passed: false,
            source,
            duration_ms: 0,
            stdout: '',
            error: err?.message ?? String(err),
            tests: [{ id: 'engine_error', name: 'Runtime Error', passed: false, message: String(err) }],
            metrics: {},
            trace: null,
          },
        }));
      } finally {
        runInFlightRef.current = false;
        setRunning(false);
      }
    },
    []
  );

  const handleCodeChange = useCallback(
    (next: string) => {
      if (!unit) return;
      setCodeByUnit((prev) => ({ ...prev, [unit.id]: next }));
      saveCode(unit.id, next);
    },
    [unit]
  );

  const handleRunCurrent = useCallback(() => {
    if (!unit) return;
    const code = codeByUnit[unit.id] ?? unit.starter_code;
    const params = paramsByUnit[unit.id] ?? defaultParamsFor(unit);
    void executeUnit(unit, code, params, 'user');
  }, [unit, codeByUnit, paramsByUnit, executeUnit]);

  const handleResetStarter = useCallback(() => {
    if (!unit) return;
    clearSavedCode(unit.id);
    setCodeByUnit((prev) => ({ ...prev, [unit.id]: unit.starter_code }));
  }, [unit]);

  // Execute reference solution independently without overwriting the user's saved draft
  // and without adding a draft-pass result.
  const handleRunReference = useCallback(() => {
    if (!unit) return;
    const params = paramsByUnit[unit.id] ?? defaultParamsFor(unit);
    void executeUnit(unit, unit.reference_code, params, 'reference');
  }, [unit, paramsByUnit, executeUnit]);

  const handleParamChange = useCallback(
    (key: string, value: number | string) => {
      if (!unit) return;
      const nextParams = { ...(paramsByUnit[unit.id] ?? defaultParamsFor(unit)), [key]: value };
      setParamsByUnit((prev) => ({ ...prev, [unit.id]: nextParams }));

      const prevRes = resultsByUnit[unit.id];
      if (prevRes?.trace) {
        const source = prevRes.source === 'reference' ? 'reference' : 'user';
        if (debounceRef.current) window.clearTimeout(debounceRef.current);
        debounceRef.current = window.setTimeout(() => {
          debounceRef.current = null;
          const code = source === 'reference' ? unit.reference_code : (codeByUnit[unit.id] ?? unit.starter_code);
          void executeUnit(unit, code, nextParams, source);
        }, 180);
      }
    },
    [unit, paramsByUnit, resultsByUnit, codeByUnit, executeUnit]
  );

  const handleToggleEngine = useCallback(async () => {
    if (runInFlightRef.current) return;
    const target = engineStatus.mode === 'local' ? 'pyodide' : 'local';
    try {
      await dojoEngine.switchMode(target);
    } catch (err: any) {
      alert(err?.message ?? String(err));
    }
  }, [engineStatus.mode]);

  if (bootError) {
    return (
      <div style={{ padding: 40, maxWidth: 640, margin: '40px auto' }}>
        <h2 style={{ marginTop: 0, color: 'var(--vermilion)' }}>{lang === 'en' ? 'Initialization Failed' : '初始化失败'}</h2>
        <p style={{ fontSize: 13.5, lineHeight: 1.6 }}>{bootError}</p>
      </div>
    );
  }

  if (!bundle || !unit) {
    return (
      <div style={{ display: 'grid', placeItems: 'center', height: '100vh', color: 'var(--ink-muted)', fontSize: 13 }}>
        {lang === 'en' ? 'Loading workbench…' : '加载中...'}
      </div>
    );
  }

  const currentCode = codeByUnit[unit.id] ?? unit.starter_code;
  const currentParams = paramsByUnit[unit.id] ?? defaultParamsFor(unit);
  const currentResult = resultsByUnit[unit.id] ?? null;
  const currentRuns = runsByUnit[unit.id] ?? [];
  const currentDataset = unit.dataset_id ? datasetMap[unit.dataset_id] : undefined;
  const engineShort = engineStatus.mode === 'local' ? (engineStatus.detail || 'Local Python') : 'Pyodide WASM';

  return (
    <div className="dojo-shell">
      <header className="dojo-topbar">
        <div className="brand-group">
          <button
            type="button"
            className="top-icon-btn"
            onClick={() => setSidebarOpen((v) => !v)}
            title={lang === 'en' ? 'Toggle sidebar' : '折叠目录'}
            aria-label={lang === 'en' ? 'Toggle sidebar' : '展开或收起目录'}
            aria-expanded={sidebarOpen}
          >
            {sidebarOpen ? <PanelLeftClose size={15} /> : <PanelLeftOpen size={15} />}
          </button>
          <span className="brand-monogram" aria-hidden="true">∂</span>
          <span className="brand-title">Machine Learning Dojo</span>
          <span className="brand-sep">/</span>
          <span className="brand-crumb">
            <span className="brand-crumb-num">{String(unit.order).padStart(2, '0')}</span>
            {lang === 'en' ? unit.title_en : unit.title}
          </span>
        </div>

        <div className="topbar-actions">
          <button type="button" className="top-link-btn" onClick={() => setShowProvenance(true)}>
            {lang === 'en' ? `Sources · ${bundle.provenance.sources.length}` : `文献与数据 · ${bundle.provenance.sources.length}`}
          </button>

          <button
            type="button"
            className="top-link-btn engine-button"
            disabled={running}
            onClick={handleToggleEngine}
            title={engineStatus.detail}
            aria-label={lang === 'en' ? 'Switch runtime: ' + engineShort : '切换执行引擎：' + engineShort}
            style={{ fontFamily: 'var(--font-mono)', fontSize: 11.5 }}
          >
            <span className={`dot-live ${engineStatus.ready ? '' : 'idle'}`} />
            {engineShort}{dojoEngine.isLocalAvailable() && engineStatus.mode === 'pyodide' ? (lang === 'en' ? ' · trusted code only' : ' · 仅可信代码') : ''}
          </button>

          <button
            type="button"
            className="top-link-btn"
            onClick={() => setLang((l) => (l === 'zh' ? 'en' : 'zh'))}
            title={lang === 'zh' ? 'Switch UI to English' : '切换界面为中文'}
            aria-label={lang === 'zh' ? 'Switch UI to English' : '切换界面为中文'}
            style={{ fontFamily: 'var(--font-mono)', fontSize: 11.5 }}
          >
            {lang === 'zh' ? 'EN' : '中文'}
          </button>

          <button
            type="button"
            className="top-icon-btn"
            onClick={() => setTheme((t) => (t === 'light' ? 'dark' : 'light'))}
            title={lang === 'en' ? 'Toggle light/dark theme' : '切换深/浅主题'}
            aria-label={lang === 'en' ? 'Toggle light/dark theme' : '切换深/浅主题'}
          >
            {theme === 'light' ? <Moon size={14} /> : <Sun size={14} />}
          </button>
        </div>
      </header>

      <main className={`dojo-main ${sidebarOpen ? '' : 'sidebar-collapsed'}`}>
        <Sidebar
          units={bundle.units}
          selectedUnitId={unit.id}
          passedUnits={passedUnits}
          lang={lang}
          onSelectUnit={handleSelectUnit}
        />

        {/* Center Pane */}
        <section className="pane pane-center">
          <div className="pane-tabs">
            <div className="tab-strip">
              <button
                type="button"
                className={`tab-btn ${centerTab === 'theory' ? 'active' : ''}`}
                onClick={() => setCenterTab('theory')}
              >
                {lang === 'en' ? 'Theory & EDA' : '原理与数据'}
              </button>
              <button
                type="button"
                className={`tab-btn ${centerTab === 'code' ? 'active' : ''}`}
                onClick={() => setCenterTab('code')}
              >
                {lang === 'en' ? 'Code Lab' : '代码实现'}
              </button>
            </div>
            <span style={{ fontFamily: 'var(--font-mono)', fontSize: 11, color: 'var(--ink-muted)' }}>
              UNIT {String(unit.order).padStart(2, '0')} / {bundle.units.length}
            </span>
          </div>

          {centerTab === 'theory' ? (
            <TheoryPanel
              unit={unit}
              prevUnit={prevUnit}
              nextUnit={nextUnit}
              sourceMap={sourceMap}
              dataset={currentDataset}
              checkedMap={checkedMap}
              lang={lang}
              onToggleCheckpoint={(k) => setCheckedMap(toggleCheckpoint(k))}
              onStartCoding={() => setCenterTab('code')}
              onSelectUnit={handleSelectUnit}
            />
          ) : (
            <CodeWorkspace
              unit={unit}
              code={currentCode}
              running={running}
              result={currentResult}
              lang={lang}
              onChangeCode={handleCodeChange}
              onRun={handleRunCurrent}
              onResetStarter={handleResetStarter}
              onRunReference={handleRunReference}
              onOpenDiff={() => setShowDiff(true)}
            />
          )}
        </section>

        {/* Right Pane */}
        <section className="pane">
          <div className="pane-tabs">
            <div className="tab-strip">
              <button
                type="button"
                className={`tab-btn ${rightTab === 'viz' ? 'active' : ''}`}
                onClick={() => setRightTab('viz')}
              >
                {lang === 'en' ? 'Computation Trace' : '计算可视化'}
              </button>
              <button
                type="button"
                className={`tab-btn ${rightTab === 'experiments' ? 'active' : ''}`}
                onClick={() => setRightTab('experiments')}
              >
                {lang === 'en' ? 'Experiments' : '实验记录'}
                {currentRuns.length > 0 ? ` (${currentRuns.length})` : ''}
              </button>
            </div>
          </div>

          {rightTab === 'viz' ? (
            <ComputationVisualizer
              unit={unit}
              result={currentResult}
              params={currentParams}
              running={running}
              lang={lang}
              onChangeParam={handleParamChange}
              onOpenCode={() => setCenterTab('code')}
              onPreviewReference={handleRunReference}
            />
          ) : (
            <ExperimentTracker
              unit={unit}
              runs={currentRuns}
              lang={lang}
              onClearRuns={() => setRunsByUnit((prev) => ({ ...prev, [unit.id]: clearExperimentRuns(unit.id) }))}
            />
          )}
        </section>
      </main>

      {showProvenance && <ProvenanceModal bundle={bundle} lang={lang} onClose={() => setShowProvenance(false)} />}
      {showDiff && (
        <CodeDiffModal
          unitTitle={lang === 'en' ? unit.title_en : unit.title}
          userCode={currentCode}
          referenceCode={unit.reference_code}
          onClose={() => setShowDiff(false)}
        />
      )}
    </div>
  );
}
