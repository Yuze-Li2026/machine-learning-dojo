import React from 'react';
import { ExternalLink, X } from 'lucide-react';
import type { CurriculumBundle } from '../types/dojo';

interface ProvenanceModalProps {
  bundle: CurriculumBundle;
  lang: 'zh' | 'en';
  onClose: () => void;
}

export const ProvenanceModal: React.FC<ProvenanceModalProps> = ({ bundle, lang, onClose }) => {
  return (
    <div className="modal-backdrop" onClick={onClose}>
      <div className="modal-panel" onClick={(e) => e.stopPropagation()}>
        <div className="modal-head">
          <div>
            <div style={{ fontFamily: 'var(--font-serif)', fontWeight: 700, fontSize: 15.5 }}>
              {lang === 'en' ? 'Primary Sources & Dataset Provenance' : '文献与数据集溯源清单'}
            </div>
            <div style={{ fontSize: 11.5, color: 'var(--ink-muted)', fontFamily: 'var(--font-mono)', marginTop: 2 }}>
              {bundle.datasets.length} datasets · {bundle.provenance.sources.length} references · {bundle.audit.checks_passed} checks passed
            </div>
          </div>
          <button type="button" className="btn btn-ghost" onClick={onClose}>
            <X size={15} />
          </button>
        </div>

        <div className="modal-body">
          <p style={{ fontSize: 13, lineHeight: 1.6 }}>
            {lang === 'en' ? 'Local hash and registry checks establish consistency, not source accuracy or redistribution rights. Consult the original materials. This workbench may contain AI-assisted code and documentation.' : '本地散列与引用登记检查用于验证一致性，不能证明文献内容准确或具有再分发权限。请核对原始资料。工具代码和文档可能包含 AI 辅助编写内容。'}
          </p>
          <div className="section-heading">
            <h2>
              <span className="section-num">01</span>
              {lang === 'en' ? 'Benchmark Datasets (SHA-256)' : '基准数据集 (SHA-256)'}
            </h2>
          </div>
          <div className="data-table-wrap" style={{ marginBottom: 24 }}>
            <table className="data-table">
              <thead>
                <tr>
                  <th style={{ textAlign: 'left' }}>Dataset</th>
                  <th>Shape</th>
                  <th style={{ textAlign: 'left' }}>License</th>
                  <th style={{ textAlign: 'left' }}>SHA-256</th>
                </tr>
              </thead>
              <tbody>
                {bundle.datasets.map((ds) => (
                  <tr key={ds.id}>
                    <td style={{ textAlign: 'left', fontFamily: 'var(--font-sans)', fontWeight: 600 }}>{ds.name}</td>
                    <td>
                      {ds.instances.toLocaleString()} × {ds.features}
                    </td>
                    <td style={{ textAlign: 'left' }}>{ds.license}</td>
                    <td style={{ textAlign: 'left' }}>{ds.files.map((f) => f.sha256.slice(0, 16)).join(', ')}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          <div className="section-heading">
            <h2>
              <span className="section-num">02</span>
              {lang === 'en' ? `Primary References (${bundle.provenance.sources.length})` : `一手参考文献 (${bundle.provenance.sources.length})`}
            </h2>
          </div>
          {bundle.provenance.sources.map((s, idx) => (
            <div key={s.id} className="ref-item">
              <div className="ref-idx">[{idx + 1}]</div>
              <div>
                <div className="ref-title-row">
                  <div className="ref-title">
                    {s.title} ({s.year})
                  </div>
                  <span className="tag">{s.license}</span>
                </div>
                <div className="ref-authors">
                  {s.authors.join(', ')} · {s.venue}
                </div>
                <div className="ref-links">
                  <a href={s.url} target="_blank" rel="noreferrer" style={{ display: 'inline-flex', alignItems: 'center', gap: 3 }}>
                    {s.url} <ExternalLink size={11} />
                  </a>
                  {s.doi && <span style={{ fontFamily: 'var(--font-mono)' }}>doi:{s.doi}</span>}
                  {s.arxiv && <span style={{ fontFamily: 'var(--font-mono)' }}>arXiv:{s.arxiv}</span>}
                </div>
              </div>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
};
