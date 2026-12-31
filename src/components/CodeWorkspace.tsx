import React, { useEffect, useRef } from 'react';
import { EditorState } from '@codemirror/state';
import { EditorView, keymap } from '@codemirror/view';
import { defaultKeymap, indentWithTab } from '@codemirror/commands';
import { basicSetup } from 'codemirror';
import { python } from '@codemirror/lang-python';
import { GitCompare, Play, RotateCcw } from 'lucide-react';
import type { DojoUnit, EvaluationResult } from '../types/dojo';

interface CodeWorkspaceProps {
  unit: DojoUnit;
  code: string;
  running: boolean;
  result: EvaluationResult | null;
  lang: 'zh' | 'en';
  onChangeCode: (next: string) => void;
  onRun: () => void;
  onResetStarter: () => void;
  onRunReference: () => void;
  onOpenDiff: () => void;
}

const editorDarkTheme = EditorView.theme(
  {
    '&': {
      color: '#e6edf3',
      backgroundColor: '#0d1117',
      height: '100%',
    },
    '.cm-content': {
      caretColor: '#60a5fa',
      padding: '10px 0',
    },
    '.cm-gutters': {
      backgroundColor: '#080b10',
      color: '#6e7681',
      borderRight: '1px solid #1f2630',
    },
    '.cm-activeLineGutter': {
      backgroundColor: '#161b22',
      color: '#e6edf3',
    },
    '.cm-activeLine': {
      backgroundColor: 'rgba(96, 165, 250, 0.06)',
    },
    '&.cm-focused .cm-selectionBackground, ::selection': {
      backgroundColor: 'rgba(96, 165, 250, 0.28)',
    },
    '.cm-cursor': {
      borderLeftColor: '#60a5fa',
    },
  },
  { dark: true }
);

export const CodeWorkspace: React.FC<CodeWorkspaceProps> = ({
  unit,
  code,
  running,
  result,
  lang,
  onChangeCode,
  onRun,
  onResetStarter,
  onRunReference,
  onOpenDiff,
}) => {
  const hostRef = useRef<HTMLDivElement | null>(null);
  const viewRef = useRef<EditorView | null>(null);
  const onChangeRef = useRef(onChangeCode);
  const onRunRef = useRef(onRun);
  onChangeRef.current = onChangeCode;
  onRunRef.current = onRun;

  useEffect(() => {
    const el = hostRef.current;
    if (!el) return;

    const state = EditorState.create({
      doc: code,
      extensions: [
        basicSetup,
        python(),
        editorDarkTheme,
        keymap.of([
          ...defaultKeymap,
          indentWithTab,
          {
            key: 'Mod-Enter',
            run: () => {
              onRunRef.current();
              return true;
            },
          },
        ]),
        EditorView.updateListener.of((update) => {
          if (update.docChanged) {
            onChangeRef.current(update.state.doc.toString());
          }
        }),
      ],
    });

    const view = new EditorView({ state, parent: el });
    viewRef.current = view;

    return () => {
      view.destroy();
      viewRef.current = null;
    };
    // Re-create cleanly when switching units
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [unit.id]);

  useEffect(() => {
    const view = viewRef.current;
    if (!view) return;
    const currentDoc = view.state.doc.toString();
    if (currentDoc !== code) {
      view.dispatch({
        changes: { from: 0, to: currentDoc.length, insert: code },
      });
    }
  }, [code]);

  return (
    <div className="ide-wrap">
      <div className="ide-toolbar">
        <span style={{ fontFamily: 'var(--font-mono)', fontSize: 12, fontWeight: 600, color: 'var(--ink-secondary)' }}>
          {unit.folder}/solution.py
        </span>

        <div style={{ display: 'flex', alignItems: 'center', gap: 6, flexWrap: 'wrap' }}>
          <button type="button" className="btn" onClick={onResetStarter} title={lang === 'en' ? 'Reset to starter template' : '重置为初始脚手架'}>
            <RotateCcw size={12} /> {lang === 'en' ? 'Reset' : '重置'}
          </button>
          <button type="button" className="btn" onClick={() => { if (window.confirm(lang === 'en' ? 'Show the reference solution? Try your own implementation first, then use the comparison to diagnose differences.' : '查看参考实现？建议先独立实现，再用对比定位差异。')) onOpenDiff(); }} title={lang === 'en' ? 'Compare with reference after an attempt' : '独立尝试后对比参考实现'}>
            <GitCompare size={12} /> Diff
          </button>
          <button
            type="button"
            className="btn"
            disabled={running}
            onClick={onRunReference}
            title={lang === 'en' ? 'Run reference solution without overwriting your draft' : '独立运行参考实现（保留当前草稿，不计入通过）'}
          >
            {lang === 'en' ? 'Run Ref' : '运行参考'}
          </button>
          <button
            type="button"
            className="btn btn-primary"
            disabled={running}
            onClick={onRun}
            title={lang === 'en' ? 'Run your code tests (Ctrl/Cmd + Enter)' : '运行你的代码测试 (Ctrl/Cmd + Enter)'}
          >
            <Play size={12} /> {running ? (lang === 'en' ? 'Running...' : '运行中...') : (lang === 'en' ? 'Run' : '运行')}
          </button>
        </div>
      </div>

      <div ref={hostRef} className="ide-editor-host" />

      <div className="ide-console">
        <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: 7 }}>
          <span style={{ fontFamily: 'var(--font-mono)', fontSize: 11, fontWeight: 700, letterSpacing: '0.05em', textTransform: 'uppercase', color: 'var(--ink-muted)' }}>
            {lang === 'en' ? 'Test Output' : '测试输出'}
          </span>
          {result && (
            <span className={`run-pill ${result.source === 'reference' ? 'demo' : result.passed ? 'pass' : 'fail'}`}>
              {result.source === 'reference'
                ? (lang === 'en' ? `REF DEMO · ${result.passed ? 'PASS' : 'FAIL'}` : `参考演示 · ${result.passed ? '通过' : '未通过'}`)
                : (result.passed ? (lang === 'en' ? 'PASS' : '草稿通过') : (lang === 'en' ? 'FAIL' : '未通过'))}{' '}
              · {result.duration_ms.toFixed(1)} ms
            </span>
          )}
        </div>

        {result?.source === 'reference' && (
          <div className="demo-banner">
            {lang === 'en'
              ? 'Reference demo run — your editor draft is preserved and this run does not add a draft-pass result.'
              : '当前为参考实现独立演示 — 已完整保留你的编辑草稿，本次运行不计入草稿测试通过记录。'}
          </div>
        )}

        {!result ? (
          <div style={{ fontSize: 12, color: 'var(--ink-muted)' }}>
            {lang === 'en' ? (
              <>Press <code className="inline-code">Ctrl/Cmd + Enter</code> or click Run to execute tests.</>
            ) : (
              <>按 <code className="inline-code">Ctrl/Cmd + Enter</code> 或点击「运行」执行测试。</>
            )}
          </div>
        ) : (
          <>
            {result.tests.map((t) => (
              <div key={t.id} className="test-row">
                <span className={`test-badge ${t.passed ? 'pass' : 'fail'}`}>{t.passed ? 'PASS' : 'FAIL'}</span>
                <div>
                  <span style={{ fontWeight: 600, marginRight: 8 }}>{t.name}</span>
                  <span style={{ color: 'var(--ink-secondary)' }}>{t.message}</span>
                </div>
              </div>
            ))}
            {result.stdout && (
              <pre className="traceback-box" style={{ color: '#cbd5e1' }}>
                {result.stdout}
              </pre>
            )}
            {result.error && <pre className="traceback-box">{result.error}</pre>}
          </>
        )}
      </div>
    </div>
  );
};
