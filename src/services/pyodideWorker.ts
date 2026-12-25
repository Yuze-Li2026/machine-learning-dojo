/// <reference lib="webworker" />
/**
 * Dedicated Pyodide WebAssembly Worker for zero-install browser execution
 * (GitHub Pages / static deployment mode).
 *
 * Mounts the exact same Python harness, evaluators, and unmodified verified
 * raw datasets from `public/dojo-bundle/py_runtime.json` into Emscripten VFS.
 */

const PYODIDE_INDEX_URL = 'https://cdn.jsdelivr.net/pyodide/v0.27.5/full/';

interface InitMessage {
  type: 'init';
  runtimeBundleUrl: string;
}

interface EvalMessage {
  type: 'evaluate';
  requestId: number;
  unitId: string;
  code: string;
  params: Record<string, unknown>;
}

type WorkerRequest = InitMessage | EvalMessage;

let pyodide: any = null;
let initPromise: Promise<void> | null = null;

function base64ToUint8Array(b64: string): Uint8Array {
  const binary = atob(b64);
  const bytes = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i++) {
    bytes[i] = binary.charCodeAt(i);
  }
  return bytes;
}

function ensureDir(fs: any, dirPath: string): void {
  const parts = dirPath.split('/').filter(Boolean);
  let cur = '';
  for (const p of parts) {
    cur += '/' + p;
    try {
      fs.mkdir(cur);
    } catch {
      // Directory exists
    }
  }
}

async function bootPyodide(runtimeBundleUrl: string): Promise<void> {
  self.postMessage({ type: 'status', message: 'Loading Pyodide WebAssembly Python runtime...' });
  const pyodideMod = await import(/* @vite-ignore */ `${PYODIDE_INDEX_URL}pyodide.mjs`);
  pyodide = await pyodideMod.loadPyodide({ indexURL: PYODIDE_INDEX_URL });

  self.postMessage({ type: 'status', message: 'Loading NumPy scientific kernel...' });
  await pyodide.loadPackage(['numpy']);

  self.postMessage({ type: 'status', message: 'Mounting verified datasets & test harness...' });
  const resp = await fetch(runtimeBundleUrl);
  if (!resp.ok) {
    throw new Error(`Failed to fetch py_runtime.json (${resp.status})`);
  }
  const bundle = await resp.json();

  const fs = pyodide.FS;
  ensureDir(fs, '/dojo_root/datasets/raw');

  for (const [relPath, content] of Object.entries<string>(bundle.py_files)) {
    const full = `/dojo_root/${relPath}`;
    const dir = full.slice(0, full.lastIndexOf('/'));
    ensureDir(fs, dir);
    fs.writeFile(full, content, { encoding: 'utf8' });
  }

  for (const [fname, b64] of Object.entries<string>(bundle.raw_files_b64)) {
    const bytes = base64ToUint8Array(b64);
    fs.writeFile(`/dojo_root/datasets/raw/${fname}`, bytes);
  }

  for (const [fname, b64] of Object.entries<string>(bundle.raw_files_gz_b64 ?? {})) {
    const gzBytes = base64ToUint8Array(b64);
    fs.writeFile(`/dojo_root/datasets/raw/${fname}._gz`, gzBytes);
  }

  await pyodide.runPythonAsync(`
import gzip, sys
from pathlib import Path
_raw_p = Path("/dojo_root/datasets/raw")
for _gz in list(_raw_p.glob("*._gz")):
    _target = _raw_p / _gz.name[:-4]
    _target.write_bytes(gzip.decompress(_gz.read_bytes()))
    _gz.unlink()
if "/dojo_root" not in sys.path:
    sys.path.insert(0, "/dojo_root")
from dojo import harness as _dojo_harness
_UNITS_DIR = Path("/dojo_root/dojo/units")
_RAW_DIR = _raw_p
`);

  self.postMessage({ type: 'ready' });
}

self.onmessage = async (event: MessageEvent<WorkerRequest>) => {
  const msg = event.data;
  try {
    if (msg.type === 'init') {
      if (!initPromise) {
        initPromise = bootPyodide(msg.runtimeBundleUrl).catch((err) => {
          initPromise = null;
          pyodide = null;
          throw err;
        });
      }
      await initPromise;
      return;
    }

    if (msg.type === 'evaluate') {
      if (!pyodide) {
        throw new Error('Pyodide runtime is not initialized yet.');
      }
      pyodide.globals.set('_req_unit_id', msg.unitId);
      pyodide.globals.set('_req_code', msg.code);
      pyodide.globals.set('_req_params_json', JSON.stringify(msg.params ?? {}));

      const jsonStr: string = await pyodide.runPythonAsync(`
import json
_res = _dojo_harness.evaluate_code(
    _req_unit_id,
    _req_code,
    units_dir=_UNITS_DIR,
    raw_dir=_RAW_DIR,
    params=json.loads(_req_params_json),
)
json.dumps(_res, ensure_ascii=False)
`);
      self.postMessage({
        type: 'result',
        requestId: msg.requestId,
        payload: JSON.parse(jsonStr),
      });
    }
  } catch (err: any) {
    self.postMessage({
      type: 'error',
      requestId: msg.type === 'evaluate' ? msg.requestId : undefined,
      message: err?.message ?? String(err),
    });
  }
};
