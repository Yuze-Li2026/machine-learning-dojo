#!/usr/bin/env node
import { spawn } from 'node:child_process';
import path from 'node:path';
import { randomBytes } from 'node:crypto';
import { resolvePython } from './run_python.mjs';

const py = resolvePython();
const env = { ...process.env, DOJO_SESSION_TOKEN: randomBytes(32).toString('hex') };
const viteBin = path.resolve(process.cwd(), 'node_modules', 'vite', 'bin', 'vite.js');

console.log('[dojo] Syncing curriculum & dataset web bundle...');
const sync = spawn(py.cmd, [...py.prefix, 'scripts/sync_web_bundle.py'], { stdio: 'inherit' });

sync.on('exit', (code) => {
  if (code !== 0) {
    console.error('[dojo] Web bundle sync failed.');
    process.exit(code ?? 1);
  }

  console.log('[dojo] Starting local Python execution engine on http://127.0.0.1:8765 ...');
  const runner = spawn(py.cmd, [...py.prefix, 'server/runner_server.py'], { stdio: 'inherit', env });

  console.log('[dojo] Starting Vite Web Studio on http://localhost:5173 ...');
  const web = spawn(process.execPath, [viteBin], { stdio: 'inherit', env });

  let shuttingDown = false;
  const shutdown = (exitCode = 0) => {
    if (shuttingDown) return;
    shuttingDown = true;
    runner.kill();
    web.kill();
    process.exit(exitCode);
  };

  runner.on('exit', (c) => {
    if (!shuttingDown) {
      console.error(`[dojo] Python runner exited unexpectedly (code ${c ?? 'null'}).`);
      shutdown(c ?? 1);
    }
  });
  web.on('exit', (c) => {
    if (!shuttingDown) {
      console.error(`[dojo] Vite server exited (code ${c ?? 'null'}).`);
      shutdown(c ?? 0);
    }
  });

  process.on('SIGINT', () => shutdown(0));
  process.on('SIGTERM', () => shutdown(0));
});
