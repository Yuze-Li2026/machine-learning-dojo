import React, { useMemo, useState } from 'react';
import { Check } from 'lucide-react';
import type { DojoUnit } from '../types/dojo';

interface SidebarProps {
  units: DojoUnit[];
  selectedUnitId: string;
  passedUnits: Set<string>;
  lang: 'zh' | 'en';
  onSelectUnit: (unitId: string) => void;
}

type DiffFilter = 'All' | 'Foundation' | 'Intermediate' | 'Advanced';

const FILTER_LABELS_ZH: Record<DiffFilter, string> = {
  All: '全部',
  Foundation: '基础',
  Intermediate: '进阶',
  Advanced: '高阶',
};

const FILTER_LABELS_EN: Record<DiffFilter, string> = {
  All: 'All',
  Foundation: 'Basic',
  Intermediate: 'Inter.',
  Advanced: 'Adv.',
};

function splitStageLabel(stage: string, stageEn: string, lang: 'zh' | 'en'): { kicker: string; title: string } {
  const enPrefix = stageEn.split('·')[0]?.trim() || '';
  const enTitle = stageEn.includes('·') ? stageEn.split('·').slice(1).join('·').trim() : stageEn;
  const zhTitle = stage.includes('·') ? stage.split('·').slice(1).join('·').trim() : stage;
  return { kicker: enPrefix, title: lang === 'en' ? enTitle : zhTitle };
}

export const Sidebar: React.FC<SidebarProps> = ({
  units,
  selectedUnitId,
  passedUnits,
  lang,
  onSelectUnit,
}) => {
  const [filter, setFilter] = useState<DiffFilter>('All');
  const filterLabels = lang === 'en' ? FILTER_LABELS_EN : FILTER_LABELS_ZH;

  const grouped = useMemo(() => {
    const map = new Map<string, { kicker: string; title: string; items: DojoUnit[] }>();
    for (const u of units) {
      if (filter !== 'All' && u.difficulty !== filter) continue;
      let entry = map.get(u.stage);
      if (!entry) {
        const { kicker, title } = splitStageLabel(u.stage, u.stage_en, lang);
        entry = { kicker, title, items: [] };
        map.set(u.stage, entry);
      }
      entry.items.push(u);
    }
    return [...map.entries()];
  }, [units, filter, lang]);

  const pct = units.length > 0 ? Math.round((passedUnits.size / units.length) * 100) : 0;

  return (
    <aside className="sidebar" aria-label={lang === 'en' ? 'Curriculum' : '课程目录'}>
      <div className="sidebar-header">
        <div className="sidebar-kicker">{lang === 'en' ? 'COURSE LIBRARY' : '课程目录'}</div>
        <div className="sidebar-title">{lang === 'en' ? 'Learning path' : '学习路线'}</div>
        <div className="progress-row">
          <span>{lang === 'en' ? 'Draft passes' : '草稿测试通过'}</span>
          <span className="progress-count">
            {passedUnits.size} / {units.length}
          </span>
        </div>
        <div className="progress-track">
          <div className="progress-fill" style={{ width: `${pct}%` }} />
        </div>
        <div className="filter-segment">
          {(['All', 'Foundation', 'Intermediate', 'Advanced'] as DiffFilter[]).map((f) => (
            <button
              key={f}
              type="button"
              className={`filter-chip ${filter === f ? 'active' : ''}`}
              onClick={() => setFilter(f)}
              aria-pressed={filter === f}
            >
              {filterLabels[f]}
            </button>
          ))}
        </div>
      </div>

      <div className="sidebar-scroll">
        {grouped.length === 0 && <p className="empty-filter">{lang === 'en' ? 'No units at this level.' : '此难度暂无单元。'}</p>}
        {grouped.map(([stageKey, group]) => (
          <div key={stageKey} className="stage-group">
            <div className="stage-header">
              {group.kicker && <div className="stage-kicker">{group.kicker}</div>}
              <div className="stage-label">{group.title}</div>
            </div>
            {group.items.map((u) => {
              const isActive = u.id === selectedUnitId;
              const isPassed = passedUnits.has(u.id);
              return (
                <button
                  key={u.id}
                  type="button"
                  className={`unit-item ${isActive ? 'active' : ''} ${isPassed ? 'passed' : ''}`}
                  onClick={() => onSelectUnit(u.id)}
                  aria-current={isActive ? 'page' : undefined}
                >
                  <span className="unit-num">
                    {isPassed ? <Check size={12} strokeWidth={2.6} /> : String(u.order).padStart(2, '0')}
                  </span>
                  <span className="unit-meta-title">{lang === 'en' ? u.title_en : u.title}</span>
                </button>
              );
            })}
          </div>
        ))}
      </div>
      <div className="sidebar-footer">
        <span>{lang === 'en' ? 'Read. Implement. Verify.' : '阅读 · 实现 · 验证'}</span>
        <small>{lang === 'en' ? 'Reference runs do not add draft passes.' : '参考运行不计入草稿通过记录。'}</small>
      </div>
    </aside>
  );
};
