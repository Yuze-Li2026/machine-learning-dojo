import React, { useMemo, useState } from 'react';
import { Check } from 'lucide-react';
import type { DojoUnit } from '../types/dojo';

interface SidebarProps {
  units: DojoUnit[];
  selectedUnitId: string;
  passedUnits: Set<string>;
  onSelectUnit: (unitId: string) => void;
}

type DiffFilter = 'All' | 'Foundation' | 'Intermediate' | 'Advanced';

const FILTER_LABELS: Record<DiffFilter, string> = {
  All: '全部',
  Foundation: '基础',
  Intermediate: '进阶',
  Advanced: '高阶',
};

function splitStageLabel(stage: string, stageEn: string): { kicker: string; title: string } {
  const enPrefix = stageEn.split('·')[0]?.trim() || '';
  const zhTitle = stage.includes('·') ? stage.split('·').slice(1).join('·').trim() : stage;
  return { kicker: enPrefix, title: zhTitle };
}

export const Sidebar: React.FC<SidebarProps> = ({
  units,
  selectedUnitId,
  passedUnits,
  onSelectUnit,
}) => {
  const [filter, setFilter] = useState<DiffFilter>('All');

  const grouped = useMemo(() => {
    const map = new Map<string, { kicker: string; title: string; items: DojoUnit[] }>();
    for (const u of units) {
      if (filter !== 'All' && u.difficulty !== filter) continue;
      let entry = map.get(u.stage);
      if (!entry) {
        const { kicker, title } = splitStageLabel(u.stage, u.stage_en);
        entry = { kicker, title, items: [] };
        map.set(u.stage, entry);
      }
      entry.items.push(u);
    }
    return [...map.entries()];
  }, [units, filter]);

  const pct = units.length > 0 ? Math.round((passedUnits.size / units.length) * 100) : 0;

  return (
    <aside className="sidebar">
      <div className="sidebar-header">
        <div className="progress-row">
          <span>Curriculum</span>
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
            >
              {FILTER_LABELS[f]}
            </button>
          ))}
        </div>
      </div>

      <div className="sidebar-scroll">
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
                >
                  <span className="unit-num">
                    {isPassed ? <Check size={12} strokeWidth={2.6} /> : String(u.order).padStart(2, '0')}
                  </span>
                  <span className="unit-meta-title">{u.title}</span>
                </button>
              );
            })}
          </div>
        ))}
      </div>
    </aside>
  );
};
