import React from 'react';
import { ArrowLeft, ArrowRight, Code2, ExternalLink } from 'lucide-react';
import type { DatasetEntry, DojoUnit, PrimarySource } from '../types/dojo';
import { MathBlock } from './MathBlock';
import { DatasetEdaPanel } from './DatasetEdaPanel';
import { RichText } from './RichText';

interface TheoryPanelProps {
  unit: DojoUnit;
  prevUnit: DojoUnit | null;
  nextUnit: DojoUnit | null;
  sourceMap: Record<string, PrimarySource>;
  dataset?: DatasetEntry;
  checkedMap: Record<string, boolean>;
  lang: 'zh' | 'en';
  onToggleCheckpoint: (key: string) => void;
  onStartCoding: () => void;
  onSelectUnit: (id: string) => void;
}

const KIND_LABELS: Record<PrimarySource['kind'], string> = {
  paper: 'Paper',
  textbook: 'Textbook',
  visual_essay: 'Article',
  oss_repo: 'Code',
};

export const TheoryPanel: React.FC<TheoryPanelProps> = ({
  unit,
  prevUnit,
  nextUnit,
  sourceMap,
  dataset,
  checkedMap,
  lang,
  onToggleCheckpoint,
  onStartCoding,
  onSelectUnit,
}) => {
  return (
    <div className="pane-scroll">
      <header className="doc-header">
        <div className="doc-kicker-row">
          <div className="doc-kicker">
            <span>UNIT {String(unit.order).padStart(2, '0')}</span>
            <span>·</span>
            <span>{unit.difficulty}</span>
            <span>·</span>
            <span>{unit.estimated_minutes} MIN</span>
          </div>
          <span className="doc-domain">{unit.business_scenario.domain}</span>
        </div>
        <h1 className="doc-h1">{lang === 'en' ? unit.title_en : unit.title}</h1>
        <div className="doc-en-title">{lang === 'en' ? unit.title : unit.title_en}</div>
        <p className="doc-lead">
          <RichText text={unit.subtitle} />
        </p>
        <div className="doc-meta-strip">
          <div>
            <strong>{lang === 'en' ? 'Prerequisites' : '前置知识'}</strong>
            {unit.prerequisites.join(' · ')}
          </div>
        </div>
      </header>

      {/* 01 Business Scenario */}
      <section className="doc-section">
        <div className="section-heading">
          <h2>
            <span className="section-num">01</span>
            {unit.business_scenario.title}
          </h2>
        </div>
        <p className="prose-p">
          <RichText text={unit.business_scenario.problem} />
        </p>
        <p className="prose-p muted">
          <RichText text={unit.business_scenario.decision_impact} />
        </p>
        <div className="editorial-inset">
          <div className="editorial-inset-label">Acceptance Criteria</div>
          <RichText text={unit.business_scenario.evaluation_focus} />
        </div>
      </section>

      {/* 02 Dataset & EDA */}
      {dataset && (
        <section className="doc-section">
          <div className="section-heading">
            <h2>
              <span className="section-num">02</span>
              {lang === 'en' ? 'Benchmark Dataset & EDA' : '基准数据集与探索性分析'}
            </h2>
            <span className="section-note">{dataset.license}</span>
          </div>
          <div className="dataset-plate">
            <div style={{ fontWeight: 600, fontSize: 13.5, color: 'var(--ink-primary)' }}>{dataset.name}</div>
            <div style={{ fontSize: 12, color: 'var(--ink-secondary)', marginTop: 3, lineHeight: 1.55 }}>
              {dataset.source_citation}
            </div>
            <div className="dataset-meta-row">
              <span>n = {dataset.instances.toLocaleString()}</span>
              <span>d = {dataset.features}</span>
              {dataset.uci_id && <span>UCI #{dataset.uci_id}</span>}
              {dataset.doi && (
                <a href={`https://doi.org/${dataset.doi}`} target="_blank" rel="noreferrer">
                  doi:{dataset.doi}
                </a>
              )}
              <span>sha256:{dataset.files[0]?.sha256.slice(0, 12)}</span>
            </div>
            <div style={{ fontSize: 12.5, color: 'var(--ink-secondary)', lineHeight: 1.55 }}>
              {dataset.target_description}
            </div>
            <DatasetEdaPanel dataset={dataset} lang={lang} />
          </div>
        </section>
      )}

      {/* 03 Primary Bibliography */}
      <section className="doc-section">
        <div className="section-heading">
          <h2>
            <span className="section-num">03</span>
            {lang === 'en' ? 'Primary References' : '一手参考文献'}
          </h2>
          <span className="section-note">{unit.primary_readings.length} citations</span>
        </div>

        {unit.primary_readings.map((r, idx) => {
          const src = sourceMap[r.source_id];
          if (!src) return null;
          return (
            <div key={`${r.source_id}-${r.section}`} className="ref-item">
              <div className="ref-idx">[{idx + 1}]</div>
              <div>
                <div className="ref-title-row">
                  <div className="ref-title">
                    {r.essential && <span className="ref-req">REQUIRED</span>}
                    <a href={src.url} target="_blank" rel="noreferrer" style={{ color: 'inherit' }}>
                      {src.title} ({src.year})
                    </a>
                  </div>
                  <span className="tag">{KIND_LABELS[src.kind]}</span>
                </div>
                <div className="ref-authors">
                  {src.authors.join(', ')} · {src.venue}
                </div>
                <div className="ref-anchor">{r.section}</div>
                <div className="ref-focus">
                  <RichText text={r.focus} />
                </div>
                <div className="ref-links">
                  <a href={src.url} target="_blank" rel="noreferrer" style={{ display: 'inline-flex', alignItems: 'center', gap: 3 }}>
                    {lang === 'en' ? 'Source' : '原文'} <ExternalLink size={11} />
                  </a>
                  {src.pdf_url && (
                    <a href={src.pdf_url} target="_blank" rel="noreferrer" style={{ display: 'inline-flex', alignItems: 'center', gap: 3 }}>
                      PDF <ExternalLink size={11} />
                    </a>
                  )}
                  {src.repo_url && (
                    <a href={src.repo_url} target="_blank" rel="noreferrer" style={{ display: 'inline-flex', alignItems: 'center', gap: 3 }}>
                      {lang === 'en' ? 'Code' : '源码'} <ExternalLink size={11} />
                    </a>
                  )}
                  {src.doi && <span style={{ fontFamily: 'var(--font-mono)' }}>doi:{src.doi}</span>}
                  {src.arxiv && <span style={{ fontFamily: 'var(--font-mono)' }}>arXiv:{src.arxiv}</span>}
                  <span>{src.license}</span>
                </div>
              </div>
            </div>
          );
        })}
      </section>

      {/* 04 Canonical Equations */}
      <section className="doc-section">
        <div className="section-heading">
          <h2>
            <span className="section-num">04</span>
            {lang === 'en' ? 'Canonical Equations' : '核心数学公式'}
          </h2>
          <span className="section-note">Eq. (1)–({unit.canonical_equations.length})</span>
        </div>
        {unit.canonical_equations.map((eq, idx) => (
          <div key={idx} className="eq-plate">
            <div className="eq-header">
              <span>{eq.label}</span>
              <span className="eq-cite">{eq.citation_tag}</span>
            </div>
            <div className="eq-body-row">
              <MathBlock latex={eq.latex} />
              <span className="eq-num">({idx + 1})</span>
            </div>
          </div>
        ))}
      </section>

      {/* 05 Derivation Outline */}
      <section className="doc-section">
        <div className="section-heading">
          <h2>
            <span className="section-num">05</span>
            {lang === 'en' ? 'Derivation Outline' : '推导要点'}
          </h2>
        </div>
        <ol className="prose-list">
          {unit.derivation_steps.map((step, i) => (
            <li key={i}>
              <RichText text={step} />
            </li>
          ))}
        </ol>
      </section>

      {/* 06 Complexity & Numerical Stability */}
      <section className="doc-section">
        <div className="section-heading">
          <h2>
            <span className="section-num">06</span>
            {lang === 'en' ? 'Complexity & Numerical Stability' : '复杂度与数值边界'}
          </h2>
        </div>
        <div className="spec-grid">
          <div className="spec-cell">
            <div className="spec-k">Training</div>
            <div className="spec-v">{unit.complexity.train}</div>
          </div>
          <div className="spec-cell">
            <div className="spec-k">Inference</div>
            <div className="spec-v">{unit.complexity.inference}</div>
          </div>
          <div className="spec-cell">
            <div className="spec-k">Memory</div>
            <div className="spec-v">{unit.complexity.memory}</div>
          </div>
        </div>
        <p className="prose-p muted">
          <RichText text={unit.complexity.note} />
        </p>
        <ul className="prose-list" style={{ marginTop: 10 }}>
          {unit.industrial_pitfalls.map((pit, i) => (
            <li key={i}>
              <RichText text={pit} boldLeadIn />
            </li>
          ))}
        </ul>
      </section>

      {/* 07 Concept Self-Check */}
      <section className="doc-section">
        <div className="section-heading">
          <h2>
            <span className="section-num">07</span>
            {lang === 'en' ? 'Concept Checkpoints' : '概念自检'}
          </h2>
        </div>
        {unit.reading_checkpoints.map((cp, idx) => {
          const key = `${unit.id}:${idx}`;
          const checked = Boolean(checkedMap[key]);
          return (
            <label key={key} className={`checkpoint-item ${checked ? 'checked' : ''}`}>
              <input type="checkbox" checked={checked} onChange={() => onToggleCheckpoint(key)} />
              <span>
                <RichText text={cp} />
              </span>
            </label>
          );
        })}
      </section>

      {/* 08 Implementation & Research Questions */}
      <section className="doc-section">
        <div className="section-heading">
          <h2>
            <span className="section-num">08</span>
            {lang === 'en' ? 'Implementation & Ablations' : '实现要求与消融问题'}
          </h2>
        </div>
        <ol className="prose-list">
          {unit.implementation_tasks.map((t, i) => (
            <li key={i}>
              <RichText text={t} />
            </li>
          ))}
        </ol>

        <div className="research-box">
          <div className="editorial-inset-label" style={{ color: 'var(--terracotta)' }}>
            Ablation &amp; Analysis
          </div>
          <ul className="prose-list">
            {unit.research_questions.map((q, i) => (
              <li key={i}>
                <RichText text={q} />
              </li>
            ))}
          </ul>
        </div>

        <div className="unit-footer-nav">
          <button
            type="button"
            className="btn"
            disabled={!prevUnit}
            onClick={() => prevUnit && onSelectUnit(prevUnit.id)}
          >
            <ArrowLeft size={13} />
            {prevUnit ? `Unit ${String(prevUnit.order).padStart(2, '0')}` : lang === 'en' ? 'First Unit' : '起始单元'}
          </button>

          <button type="button" className="btn btn-primary" onClick={onStartCoding}>
            <Code2 size={13} /> {lang === 'en' ? 'Open Code Lab' : '进入代码实现'}
          </button>

          <button
            type="button"
            className="btn"
            disabled={!nextUnit}
            onClick={() => nextUnit && onSelectUnit(nextUnit.id)}
          >
            {nextUnit ? `Unit ${String(nextUnit.order).padStart(2, '0')}` : lang === 'en' ? 'All Units Complete' : '全部单元完'}
            <ArrowRight size={13} />
          </button>
        </div>
      </section>
    </div>
  );
};
