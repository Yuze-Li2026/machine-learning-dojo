// Browser boundary unit tests without launching a real browser or evaluating supplied code.
import assert from 'node:assert/strict';
import { mkdtemp, readFile, writeFile, rm } from 'node:fs/promises';
import path from 'node:path';
import { pathToFileURL } from 'node:url';
import ts from 'typescript';
import React from 'react';
import { renderToStaticMarkup } from 'react-dom/server';

const tmp = await mkdtemp(path.join(process.cwd(), 'node_modules', '.dojo-browser-test-'));
async function importTS(source, filename) {
  const contents = await readFile(source, 'utf8');
  const js = ts.transpileModule(contents, { fileName: source, compilerOptions: {
    target: ts.ScriptTarget.ES2022, module: ts.ModuleKind.ESNext, jsx: ts.JsxEmit.ReactJSX,
  }}).outputText;
  const file = path.join(tmp, filename);
  await writeFile(file, js);
  return import(pathToFileURL(file).href);
}

try {
  const { withCanvasTooltips, literalTooltipText } = await importTS('src/services/safeRendering.ts', 'safeRendering.mjs');
  const original = { tooltip: { renderMode: 'html', appendToBody: true, formatter: () => '<b>literal café</b><br/>second line' } };
  const enforced = withCanvasTooltips(original);
  assert.equal(original.tooltip.renderMode, 'html');
  assert.equal(enforced.tooltip.renderMode, 'richText');
  assert.equal(enforced.tooltip.appendToBody, undefined);
  assert.equal(enforced.tooltip.formatter(), '<b>literal café</b>\nsecond line');
  assert.equal(literalTooltipText({}), '—');
  assert.equal(literalTooltipText('x'.repeat(5000)).length, 4096);
  assert.deepEqual(withCanvasTooltips({tooltip:[{renderMode:'html'},{}]}).tooltip.map(t=>t.renderMode), ['richText','richText']);

  const { MathBlock } = await importTS('src/components/MathBlock.tsx', 'math.mjs');
  const fallback = renderToStaticMarkup(React.createElement(MathBlock, {latex:'\\invalidDojoMacro <b>literal</b>'}));
  assert(fallback.includes('&lt;b&gt;literal&lt;/b&gt;'), 'Invalid math fallback must be escaped React text');
  assert(!fallback.includes('<b>literal</b>'));
  const normal = renderToStaticMarkup(React.createElement(MathBlock, {latex:'\\frac{1}{2}'}));
  assert(normal.includes('class="katex"'));

  // Controlled worker doubles simulate lost worker messages, not malicious code.
  globalThis.window = { location: { href: 'https://example.invalid/', hostname: 'example.invalid' }, setTimeout, clearTimeout };
  let behavior = 'stall-init';
  const workers = [];
  class MockWorker {
    constructor() { workers.push(this); this.terminated = false; }
    postMessage(message) {
      if (message.type === 'init') {
        if (behavior !== 'stall-init') queueMicrotask(()=>this.onmessage?.({data:{type:'ready'}}));
      } else if (behavior === 'reply') {
        queueMicrotask(()=>this.onmessage?.({data:{type:'result',requestId:message.requestId,payload:{passed:true}}}));
      } else if (behavior === 'crash') {
        queueMicrotask(()=>this.onerror?.({message:'test worker error'}));
      }
    }
    terminate() { this.terminated = true; }
  }
  globalThis.Worker = MockWorker;
  const { DojoEngineClient } = await importTS('src/services/engine.ts', 'engine.mjs');
  const engine = new DojoEngineClient(50, 50);
  await engine.switchMode('pyodide');
  await assert.rejects(engine.evaluate('linear-regression','pass'), /initialization timed out/);
  assert(workers[0].terminated);
  behavior = 'reply';
  assert.equal((await engine.evaluate('linear-regression','pass')).passed, true);

  behavior = 'stall-eval';
  const timedOut = engine.evaluate('linear-regression','pass');
  const pendingCheck = assert.rejects(timedOut, /worker terminated/);
  await new Promise(r=>setTimeout(r, 5));
  await assert.rejects(engine.evaluate('linear-regression','pass'), /runtime is busy/);
  await pendingCheck;
  assert(workers[1].terminated);
  behavior = 'reply';
  assert.equal((await engine.evaluate('linear-regression','pass')).passed, true);

  behavior = 'crash';
  await assert.rejects(engine.evaluate('linear-regression','pass'), /test worker error/);
  assert(workers[2].terminated);
  behavior = 'reply';
  assert.equal((await engine.evaluate('linear-regression','pass')).passed, true);
  console.log('PASS: canvas-only tooltip policy, escaped invalid-math fallback, normal KaTeX, browser boot/eval timeouts, busy guard, error recovery.');
} finally {
  // The directory is newly created beneath this checkout's node_modules.
  if (path.resolve(tmp).startsWith(path.resolve('node_modules') + path.sep)) await rm(tmp,{recursive:true, force:true});
}
