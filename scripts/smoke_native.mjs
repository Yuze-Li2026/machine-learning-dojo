// Smoke-test the public local-development entry point including the Vite proxy.
import { spawn } from 'node:child_process';
import assert from 'node:assert/strict';
import { setTimeout as sleep } from 'node:timers/promises';

const child = spawn(process.execPath, ['scripts/dev.mjs'], { stdio: 'inherit' });
let exited = false;
child.on('exit', () => { exited = true; });
const base = 'http://localhost:5173';
try {
  let ready = false;
  for (let i = 0; i < 90; i++) {
    if (exited) throw new Error('Local dev process stopped before startup');
    try {
      const probe = await fetch(base + '/api/health', { signal: AbortSignal.timeout(1000) });
      if (probe.ok && (await probe.json()).status === 'ok') {
        ready = true;
        break;
      }
    } catch { /* wait for both processes */ }
    await sleep(500);
  }
  assert(ready, 'Native dev server did not become ready');
  const curriculum = await fetch(base + '/api/curriculum');
  assert(curriculum.ok);
  const bundle = await curriculum.json();
  const unit = bundle.units.find(u => u.id === 'linear-regression');
  assert(unit?.reference_code);
  const payload = JSON.stringify({unit_id: unit.id, code: unit.reference_code, params: {}});
  const bad = await fetch(base + '/api/evaluate', {
    method: 'POST', headers: {'Content-Type': 'application/json', Origin: 'https://example.invalid'}, body: payload
  });
  assert.equal(bad.status, 403);
  const response = await fetch(base + '/api/evaluate', {
    method: 'POST', headers: {'Content-Type': 'application/json', Origin: base}, body: payload, signal: AbortSignal.timeout(35000)
  });
  assert(response.ok, 'Native evaluation failed: ' + response.status);
  const result = await response.json();
  assert(result.passed, JSON.stringify(result.tests));
  assert(result.trace !== null);
  console.log('Native dev proxy rejected foreign origin and evaluated a reference exercise with a real trace.');
} finally {
  child.kill('SIGTERM');
  // Wait for process exit so subsequent CI jobs do not retain listening sockets.
  for (let i=0; i<40 && !exited; i++) await sleep(100);
}
