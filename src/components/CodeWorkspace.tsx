import React, { useEffect, useRef } from 'react';
import { Compartment, EditorState } from '@codemirror/state';
import { EditorView, keymap } from '@codemirror/view';
import { defaultKeymap, indentWithTab } from '@codemirror/commands';
import { basicSetup } from 'codemirror';
import { HighlightStyle, syntaxHighlighting } from '@codemirror/language';
import { tags } from '@lezer/highlight';
import { python } from '@codemirror/lang-python';
import { GitCompare, Play, RotateCcw } from 'lucide-react';
import type { DojoUnit, EvaluationResult } from '../types/dojo';

interface CodeWorkspaceProps {
  unit: DojoUnit;
  code: string;
  running: boolean;
  result: EvaluationResult | null;
  theme: 'light' | 'dark';
  lang: 'zh' | 'en';
  onChangeCode: (next: string) => void;
  onRun: () => void;
  onResetStarter: () => void;
  onRunReference: () => void;
  onOpenDiff: () => void;
}

const editorPalette = (dark: boolean) => EditorView.theme({
  '&': { color: dark ? '#e6edf3' : '#24374a', backgroundColor: dark ? '#161c26' : '#fdfcf9', height: '100%' },
  '.cm-scroller': { lineHeight: '1.7' },
  '.cm-content': { caretColor: dark ? '#9cbbe3' : '#245886', padding: '17px 8px 24px 0' },
  '.cm-gutters': { backgroundColor: dark ? '#121721' : '#f2f0ea', color: dark ? '#98a4b5' : '#777d84', borderRight: '1px solid '+(dark ? '#2b3546' : '#e0ddd5'), paddingRight: '5px' },
  '.cm-activeLineGutter': { backgroundColor: dark ? '#263142' : '#e8edf1', color: dark ? '#e8edf4' : '#22466f' },
  '.cm-activeLine': { backgroundColor: dark ? '#202a38' : '#eef2f5' },
  '&.cm-focused .cm-selectionBackground, ::selection': { backgroundColor: dark ? '#374b66' : '#cfdfeb' },
  '.cm-cursor': { borderLeftColor: dark ? '#9cbbe3' : '#245886' },
}, {dark});

const editorSyntax = (dark: boolean) => syntaxHighlighting(HighlightStyle.define([
  {tag: [tags.keyword, tags.modifier, tags.controlKeyword], color: dark ? '#a8c5fc' : '#274a91', fontWeight: '600'},
  {tag: [tags.comment, tags.lineComment, tags.blockComment], color: dark ? '#a0adbc' : '#657467', fontStyle: 'italic'},
  {tag: [tags.string, tags.special(tags.string)], color: dark ? '#a3cea2' : '#37684b'},
  {tag: [tags.number, tags.bool, tags.null], color: dark ? '#f3c391' : '#8d4e25'},
  {tag: [tags.function(tags.variableName), tags.definition(tags.variableName)], color: dark ? '#b6cdf2' : '#375e91'},
  {tag: [tags.operator, tags.punctuation], color: dark ? '#c6cedc' : '#52606d'},
]));

export const CodeWorkspace: React.FC<CodeWorkspaceProps> = ({
  unit,
  code,
  running,
  result,
  theme,
  lang,
  onChangeCode,
  onRun,
  onResetStarter,
  onRunReference,
  onOpenDiff,
}) => {
  const hostRef = useRef<HTMLDivElement | null>(null);
  const themeCompartment = useRef(new Compartment());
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
        themeCompartment.current.of([editorPalette(theme === 'dark'), editorSyntax(theme === 'dark')]),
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
    viewRef.current?.dispatch({
      effects: themeCompartment.current.reconfigure([editorPalette(theme === 'dark'), editorSyntax(theme === 'dark')]),
    });
  }, [theme]);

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
        <div className="editor-file"><div className="editor-file-type">PY</div><div><strong>solution.py</strong><small>{unit.folder}</small></div></div>

        <div className="ide-actions">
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

      <div className="ide-console" aria-live="polite">
        <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: 7 }}>
          <span style={{ fontFamily: 'var(--font-mono)', fontSize: 11, fontWeight: 700, letterSpacing: '0.05em', textTransform: 'uppercase', color: 'var(--ink-muted)' }}>
            {lang === 'en' ? 'TEST RESULTS' : '评测结果'}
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
          <div className="test-empty">
            {lang === 'en' ? (
              <>Press <code className="inline-code">Ctrl/Cmd + Enter</code> or click Run to execute tests.</>
            ) : (
              <>按 <code className="inline-code">Ctrl/Cmd + Enter</code> 或点击「运行」执行测试。</>
            )}
          </div>
        ) : (
          <>
            <div className="test-summary">{result.tests.filter(t => t.passed).length} / {result.tests.length} {lang === 'en' ? 'tests passed' : '项评测通过'}</div>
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
