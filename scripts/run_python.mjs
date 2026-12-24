#!/usr/bin/env node
import { spawnSync, spawn } from 'node:child_process';
import { pathToFileURL } from 'node:url';

/**
 * Resolve a Python >= 3.9 interpreter with NumPy available across Windows, macOS, and Linux.
 */
export function resolvePython() {
  const candidates = [];
  if (process.env.DOJO_PYTHON) {
    candidates.push({ cmd: process.env.DOJO_PYTHON, prefix: [] });
  }
  if (process.platform === 'win32') {
    for (const ver of ['-3.12', '-3.11', '-3.10', '-3.9', '-3.13', '-3']) {
      candidates.push({ cmd: 'py', prefix: [ver] });
    }
    candidates.push({ cmd: 'python3', prefix: [] });
    candidates.push({ cmd: 'python', prefix: [] });
  } else {
    candidates.push({ cmd: 'python3', prefix: [] });
    candidates.push({ cmd: 'python', prefix: [] });
  }

  let fallback = null;
  for (const c of candidates) {
    const probe = spawnSync(
      c.cmd,
      [...c.prefix, '-c', 'import sys; assert sys.version_info >= (3, 9); import numpy; print(sys.executable)'],
      { encoding: 'utf8', stdio: 'pipe' }
    );
    if (probe.status === 0) {
      return c;
    }
    const probeNoNumpy = spawnSync(
      c.cmd,
      [...c.prefix, '-c', 'import sys; assert sys.version_info >= (3, 9); print(sys.executable)'],
      { encoding: 'utf8', stdio: 'pipe' }
    );
    if (!fallback && probeNoNumpy.status === 0) {
      fallback = c;
    }
  }
  if (fallback) {
    console.warn(
      '[dojo] Warning: located Python >= 3.9 without NumPy. Run `pip install -r requirements.txt` if evaluation fails.'
    );
    return fallback;
  }
  throw new Error(
    'Could not locate Python >= 3.9 (with NumPy recommended). Set DOJO_PYTHON=/path/to/python3.'
  );
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  const args = process.argv.slice(2);
  if (args.length === 0) {
    console.error('Usage: node scripts/run_python.mjs <script.py> [args...]');
    process.exit(1);
  }
  const py = resolvePython();
  const child = spawn(py.cmd, [...py.prefix, ...args], { stdio: 'inherit' });
  child.on('exit', (code) => process.exit(code ?? 1));
}
