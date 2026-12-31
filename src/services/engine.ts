import type { CurriculumBundle, EngineMode, EngineStatus, EvaluationResult } from '../types/dojo';

const LOCAL_HEALTH_URL = '/api/health';
const LOCAL_CURRICULUM_URL = '/api/curriculum';
const LOCAL_EVAL_URL = '/api/evaluate';
const STATIC_CURRICULUM_URL = './dojo-bundle/curriculum.json';
const STATIC_RUNTIME_URL = new URL('./dojo-bundle/py_runtime.json', window.location.href).href;

export class DojoEngineClient {
  private mode: EngineMode = 'local';
  private localAvailable = false;
  private localInfo = '';
  private worker: Worker | null = null;
  private workerReady = false;
  private workerBootPromise: Promise<void> | null = null;
  private bootReject: ((err: Error) => void) | null = null;
  private bootTimer: ReturnType<typeof setTimeout> | null = null;
  private nextReqId = 1;
  private pending = new Map<number, { resolve: (r: EvaluationResult) => void; reject: (e: Error) => void; timer: ReturnType<typeof setTimeout> }>();
  private statusListeners = new Set<(s: EngineStatus) => void>();

  constructor(private readonly bootTimeoutMs = 90_000, private readonly evaluationTimeoutMs = 25_000) {}

  private stopWorker(error: Error): void {
    if (this.bootTimer !== null) clearTimeout(this.bootTimer);
    this.bootTimer = null;
    const rejectBoot = this.bootReject;
    this.bootReject = null;
    this.workerBootPromise = null;
    this.workerReady = false;
    this.worker?.terminate();
    this.worker = null;
    rejectBoot?.(error);
    for (const entry of this.pending.values()) {
      clearTimeout(entry.timer);
      entry.reject(error);
    }
    this.pending.clear();
    if (this.mode === 'pyodide') {
      this.emitStatus({mode: 'pyodide', ready: false, label: 'Pyodide WASM', detail: error.message + ' Retry to restart the browser runtime.'});
    }
  }

  public subscribe(fn: (s: EngineStatus) => void): () => void {
    this.statusListeners.add(fn);
    return () => this.statusListeners.delete(fn);
  }

  private emitStatus(status: EngineStatus): void {
    for (const fn of this.statusListeners) fn(status);
  }

  public getMode(): EngineMode {
    return this.mode;
  }

  public isLocalAvailable(): boolean {
    return this.localAvailable;
  }

  public async bootstrap(): Promise<{ bundle: CurriculumBundle; status: EngineStatus }> {
    // 1. Probe local native Python engine only when served on localhost / 127.0.0.1
    //    (prevents wasted latency and 404 console errors on static GitHub Pages)
    const isLocalHost =
      typeof window !== 'undefined' &&
      (window.location.hostname === 'localhost' || window.location.hostname === '127.0.0.1');
    if (isLocalHost) {
      try {
        const ctrl = new AbortController();
        const timer = window.setTimeout(() => ctrl.abort(), 1400);
        const res = await fetch(LOCAL_HEALTH_URL, { signal: ctrl.signal });
        window.clearTimeout(timer);
        if (res.ok) {
          const info = await res.json();
          if (info?.status === 'ok') {
            this.localAvailable = true;
            this.mode = 'local';
            this.localInfo = `Python ${info.python} · NumPy ${info.numpy} · trusted code only`;
            const curRes = await fetch(LOCAL_CURRICULUM_URL);
            const bundle: CurriculumBundle = await curRes.json();
            const status: EngineStatus = {
              mode: 'local',
              ready: true,
              label: 'Local Python',
              detail: this.localInfo,
            };
            this.emitStatus(status);
            return { bundle, status };
          }
        }
      } catch {
        // Local runner not running -> seamlessly use static bundle + Pyodide WASM
      }
    }

    // 2. Static GitHub-Pages-compatible bundle + Pyodide WebAssembly Worker
    this.localAvailable = false;
    this.mode = 'pyodide';
    const curRes = await fetch(STATIC_CURRICULUM_URL);
    if (!curRes.ok) {
      throw new Error(`Failed to load curriculum bundle (${curRes.status}). Run npm run sync-bundle first.`);
    }
    const bundle: CurriculumBundle = await curRes.json();
    const status: EngineStatus = {
      mode: 'pyodide',
      ready: false,
      label: 'Pyodide WASM',
      detail: 'WebAssembly NumPy runtime loads automatically on first run',
    };
    this.emitStatus(status);
    return { bundle, status };
  }

  public async switchMode(target: EngineMode): Promise<EngineStatus> {
    if (target === 'local' && !this.localAvailable) {
      throw new Error('Local Python runner (127.0.0.1:8765) is not running. Start it with `npm run dev`.');
    }
    this.mode = target;
    if (target === 'local') {
      if (this.worker) this.stopWorker(new Error('Browser runtime stopped when switching engines.'));
      const s: EngineStatus = {
        mode: 'local',
        ready: true,
        label: 'Local Python',
        detail: this.localInfo,
      };
      this.emitStatus(s);
      return s;
    }

    if (this.workerReady) {
      const s: EngineStatus = {
        mode: 'pyodide',
        ready: true,
        label: 'Pyodide WASM',
        detail: 'CPython + NumPy (WebAssembly ready)',
      };
      this.emitStatus(s);
      return s;
    }

    const s: EngineStatus = {
      mode: 'pyodide',
      ready: false,
      label: 'Pyodide WASM',
      detail: 'WebAssembly NumPy runtime loads automatically on first run',
    };
    this.emitStatus(s);
    return s;
  }

  private async ensurePyodideReady(): Promise<void> {
    if (this.workerReady) return;
    if (this.workerBootPromise) return this.workerBootPromise;

    const worker = new Worker(new URL('./pyodideWorker.ts', import.meta.url), { type: 'module' });
    this.worker = worker;
    const boot = new Promise<void>((resolve, reject) => {
      this.bootReject = reject;
      this.bootTimer = setTimeout(() => {
        if (this.worker === worker) {
          this.stopWorker(new Error('Browser runtime initialization timed out.'));
        }
      }, this.bootTimeoutMs);

      worker.onmessage = (ev: MessageEvent) => {
        if (this.worker !== worker) return;
        const msg = ev.data;
        if (msg.type === 'status') {
          if (!this.workerReady) this.emitStatus({
            mode: 'pyodide', ready: false, label: 'Pyodide Initializing', detail: msg.message,
          });
        } else if (msg.type === 'ready') {
          if (this.bootTimer !== null) clearTimeout(this.bootTimer);
          this.bootTimer = null;
          this.bootReject = null;
          this.workerBootPromise = null;
          this.workerReady = true;
          this.emitStatus({mode: 'pyodide', ready: true, label: 'Pyodide WASM', detail: 'CPython + NumPy (WASM)'});
          resolve();
        } else if (msg.type === 'result' || msg.type === 'error') {
          const entry = this.pending.get(msg.requestId);
          if (entry) {
            clearTimeout(entry.timer);
            this.pending.delete(msg.requestId);
            if (msg.type === 'result') entry.resolve(msg.payload);
            else entry.reject(new Error(msg.message));
          } else if (msg.type === 'error' && msg.requestId === undefined) {
            this.stopWorker(new Error(msg.message));
          }
        }
      };
      worker.onerror = (err) => {
        if (this.worker === worker) this.stopWorker(new Error(err.message || 'Pyodide Worker crashed'));
      };
      worker.onmessageerror = () => {
        if (this.worker === worker) this.stopWorker(new Error('Browser runtime returned an invalid message.'));
      };
    });
    this.workerBootPromise = boot;
    try {
      worker.postMessage({ type: 'init', runtimeBundleUrl: STATIC_RUNTIME_URL });
    } catch (err) {
      this.stopWorker(err instanceof Error ? err : new Error(String(err)));
    }
    return boot;
  }

  public async evaluate(
    unitId: string,
    code: string,
    params: Record<string, unknown> = {}
  ): Promise<EvaluationResult> {
    if (this.mode === 'local') {
      const res = await fetch(LOCAL_EVAL_URL, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ unit_id: unitId, code, params }),
        signal: AbortSignal.timeout(40_000),
      });
      if (!res.ok) {
        const text = await res.text();
        throw new Error(`Local engine error (${res.status}): ${text}`);
      }
      return (await res.json()) as EvaluationResult;
    }

    await this.ensurePyodideReady();
    if (!this.worker) {
      throw new Error('Pyodide Worker not initialized');
    }
    if (this.pending.size) throw new Error('Browser runtime is busy; wait for the current run.');
    const worker = this.worker;
    const requestId = this.nextReqId++;
    return new Promise<EvaluationResult>((resolve, reject) => {
      const timer = setTimeout(() => {
        if (this.worker === worker && this.pending.has(requestId)) {
          this.stopWorker(new Error(`Browser evaluation exceeded ${this.evaluationTimeoutMs / 1000}s; worker terminated.`));
        }
      }, this.evaluationTimeoutMs);
      this.pending.set(requestId, { resolve, reject, timer });
      try {
        worker.postMessage({
          type: 'evaluate',
          requestId,
          unitId,
          code,
          params,
        });
      } catch (err) {
        this.stopWorker(err instanceof Error ? err : new Error(String(err)));
      }
    });
  }
}

export const dojoEngine = new DojoEngineClient();
