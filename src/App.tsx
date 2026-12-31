import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { ArrowLeft, ArrowRight, BookOpen, Code2, FlaskConical, LineChart, Moon, PanelLeftClose, PanelLeftOpen, Sun, LibraryBig } from 'lucide-react';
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
  const [sidebarOpen, setSidebarOpen] = useState(() => window.innerWidth > 1040);
  const [mobilePane, setMobilePane] = useState<'theory' | 'code' | 'viz' | 'experiments'>('theory');
  const [selectedUnitId, setSelectedUnitId] = useState<string>('linear-regression');
  const [centerTab, setCenterTab] = useState<'theory' | 'code'>('theory');
  const [rightTab, setRightTab] = useState<'viz' | 'experiments'>('viz');
  const selectPane = useCallback((target: 'theory' | 'code' | 'viz' | 'experiments') => {
    setMobilePane(target);
    if (target === 'theory' || target === 'code') setCenterTab(target);
    else setRightTab(target);
  }, []);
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
    const query = window.matchMedia('(max-width: 1040px)');
    const handleBreak = (event: MediaQueryListEvent) => setSidebarOpen(!event.matches);
    query.addEventListener('change', handleBreak);
    return () => query.removeEventListener('change', handleBreak);
  }, []);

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
    setCenterTab('theory');
    setMobilePane('theory');
    if (window.innerWidth <= 1040) setSidebarOpen(false);
  }, []);

  const executeUnit = useCallback(
    async (
      targetUnit: DojoUnit,
      codeToRun: string,
      paramsToUse: Record<string, number | string>,
      source: 'user' | 'reference' = 'user'
    ) => {
      // Acquire synchronously: keyboard shortcuts and queued parameter updates
      // can arrive before React has committed disabled controls.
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
  const engineShort = engineStatus.mode === 'local' ? 'Local Python' : 'Pyodide WASM';
  const stageNumber = unit.stage_en.split('·')[0]?.trim() || unit.stage_en;
  const stageName = (lang === 'en' ? unit.stage_en : unit.stage).split('·').slice(1).join('·').trim();
  const difficulty = lang === 'en' ? unit.difficulty : ({ Foundation: '基础', Intermediate: '进阶', Advanced: '高阶' })[unit.difficulty];
  const paneItems = [
    { id: 'theory' as const, icon: BookOpen, label: lang === 'en' ? 'Study' : '学习' },
    { id: 'code' as const, icon: Code2, label: lang === 'en' ? 'Code' : '代码' },
    { id: 'viz' as const, icon: LineChart, label: lang === 'en' ? 'Results' : '结果' },
    { id: 'experiments' as const, icon: FlaskConical, label: lang === 'en' ? 'Runs' : '实验' },
  ];

  return (
    <div className="dojo-shell">
      <header className="dojo-topbar">
        <div className="brand-group">
          <button
            type="button"
            className="top-icon-btn"
            onClick={() => setSidebarOpen((v) => !v)}
            title={lang === 'en' ? 'Toggle curriculum' : '展开或收起课程目录'}
            aria-label={lang === 'en' ? 'Toggle curriculum' : '展开或收起课程目录'}
            aria-expanded={sidebarOpen}
          >
            {sidebarOpen ? <PanelLeftClose size={15} /> : <PanelLeftOpen size={15} />}
          </button>
          <span className="brand-monogram" aria-hidden="true">∂</span>
          <div className="brand-wordmark">
            <span className="brand-title">Machine Learning Dojo</span>
            <span className="brand-caption">{lang === 'en' ? 'FROM FIRST PRINCIPLES' : '机器学习 · 第一性原理'}</span>
          </div>
          <span className="brand-sep" aria-hidden="true">/</span>
          <span className="brand-crumb">{lang === 'en' ? 'Learning workbench' : '实验工作台'}</span>
        </div>

        <div className="topbar-actions">
          <button type="button" className="top-link-btn source-button" onClick={() => setShowProvenance(true)} title={lang === 'en' ? 'Sources and datasets' : '文献与数据'} aria-label={lang === 'en' ? 'Sources and datasets' : '文献与数据'}>
            <LibraryBig size={17} strokeWidth={1.7} />
            <span>{lang === 'en' ? 'Sources' : '文献与数据'}</span>
          </button>

          <button
            type="button"
            className="top-link-btn engine-button"
            disabled={running}
            onClick={handleToggleEngine}
            title={engineStatus.detail}
            aria-label={lang === 'en' ? `Engine: ${engineShort}. Switch runtime` : `执行引擎：${engineShort}。切换引擎`}
            style={{ fontFamily: 'var(--font-mono)', fontSize: 11.5 }}
          >
            <span className={`dot-live ${engineStatus.ready ? '' : 'idle'}`} />
            <span>{engineShort}</span>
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
        {sidebarOpen && <button type="button" className="sidebar-scrim" onClick={() => setSidebarOpen(false)} aria-label={lang === 'en' ? 'Close curriculum' : '关闭课程目录'} />}
        <Sidebar
          units={bundle.units}
          selectedUnitId={unit.id}
          passedUnits={passedUnits}
          lang={lang}
          onSelectUnit={handleSelectUnit}
        />

        <div className="workbench">
          <header className="unit-overview">
            <div className="unit-overview-main">
              <div className="unit-eyebrow">
                <span className="unit-index">UNIT {String(unit.order).padStart(2, '0')}</span>
                <span>{stageNumber}{stageName ? ` · ${stageName}` : ''}</span>
              </div>
              <h1>{lang === 'en' ? unit.title_en : unit.title}</h1>
              <div className="unit-meta">
                <span className="difficulty-badge">{difficulty}</span>
                <span>{unit.estimated_minutes} {lang === 'en' ? 'min · estimated' : '分钟 · 预计'}</span>
                <span>{unit.implementation_tasks.length} {lang === 'en' ? 'implementation tasks' : '项实现任务'}</span>
                {currentDataset && <span>{currentDataset.instances.toLocaleString()} {lang === 'en' ? 'data rows' : '数据行'}</span>}
                {dojoEngine.isLocalAvailable() && <span className="runtime-warning" title={lang === 'en' ? 'Local dev runs with your OS user privileges, including access to the native API. It is not a security sandbox.' : '本地开发以当前用户权限运行，并可访问原生 API，不是安全沙箱。'}>{lang === 'en' ? 'Local dev · trusted code only' : '本地开发 · 仅可信代码'}</span>}
              </div>
            </div>
            <div className="unit-overview-actions">
              <div className="unit-navigation" aria-label={lang === 'en' ? 'Unit navigation' : '单元切换'}>
                <button type="button" className="btn nav-arrow" disabled={!prevUnit} onClick={() => prevUnit && handleSelectUnit(prevUnit.id)} aria-label={lang === 'en' ? 'Previous unit' : '上一单元'}><ArrowLeft size={17} /></button>
                <span>{String(unit.order).padStart(2,'0')} / {String(bundle.units.length).padStart(2,'0')}</span>
                <button type="button" className="btn nav-arrow" disabled={!nextUnit} onClick={() => nextUnit && handleSelectUnit(nextUnit.id)} aria-label={lang === 'en' ? 'Next unit' : '下一单元'}><ArrowRight size={17} /></button>
              </div>
              <button className="btn btn-primary unit-start" type="button" onClick={() => selectPane('code')}><Code2 size={17} />{lang === 'en' ? 'Open code lab' : '进入代码实验'}</button>
            </div>
          </header>
          <nav className="mobile-workflow" aria-label={lang === 'en' ? 'Learning views' : '学习视图'}>
            {paneItems.map(({id, icon: Icon, label}) => <button key={id} type="button" className={mobilePane === id ? 'active' : ''} aria-current={mobilePane === id ? 'page' : undefined} onClick={() => selectPane(id)}><Icon size={18} strokeWidth={1.8}/><span>{label}</span></button>)}
          </nav>
          <div className={`workbench-grid view-${mobilePane}`}>
        {/* Center Pane */}
        <section className="pane pane-center">
          <div className="pane-tabs">
            <div className="tab-strip">
              <button
                type="button"
                className={`tab-btn ${centerTab === 'theory' ? 'active' : ''}`}
                onClick={() => selectPane('theory')}
                aria-pressed={centerTab === 'theory'}
              >
                <BookOpen size={16} strokeWidth={1.8}/> {lang === 'en' ? 'Study & data' : '原理与数据'}
              </button>
              <button
                type="button"
                className={`tab-btn ${centerTab === 'code' ? 'active' : ''}`}
                onClick={() => selectPane('code')}
                aria-pressed={centerTab === 'code'}
              >
                <Code2 size={16} strokeWidth={1.8}/> {lang === 'en' ? 'Code Lab' : '代码实现'}
              </button>
            </div>
            <span className="pane-label">{lang === 'en' ? 'LEARN & IMPLEMENT' : '学习与实现'}</span>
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
              onStartCoding={() => selectPane('code')}
              onSelectUnit={handleSelectUnit}
            />
          ) : (
            <CodeWorkspace
              unit={unit}
              code={currentCode}
              running={running}
              result={currentResult}
              theme={theme}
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
        <section className="pane pane-results">
          <div className="pane-tabs">
            <div className="tab-strip">
              <button
                type="button"
                className={`tab-btn ${rightTab === 'viz' ? 'active' : ''}`}
                onClick={() => selectPane('viz')}
                aria-pressed={rightTab === 'viz'}
              >
                <LineChart size={16} strokeWidth={1.8}/> {lang === 'en' ? 'Computation' : '计算可视化'}
              </button>
              <button
                type="button"
                className={`tab-btn ${rightTab === 'experiments' ? 'active' : ''}`}
                onClick={() => selectPane('experiments')}
                aria-pressed={rightTab === 'experiments'}
              >
                <FlaskConical size={16} strokeWidth={1.8}/> {lang === 'en' ? 'Experiments' : '实验记录'}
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
              onOpenCode={() => selectPane('code')}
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
          </div>
        </div>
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
