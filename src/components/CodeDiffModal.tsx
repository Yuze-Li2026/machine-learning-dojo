import React, { useMemo } from 'react';
import { X } from 'lucide-react';

interface CodeDiffModalProps {
  unitTitle: string;
  userCode: string;
  referenceCode: string;
  onClose: () => void;
}

interface DiffLine {
  kind: 'same' | 'add' | 'del';
  leftNum?: number;
  rightNum?: number;
  text: string;
}

function computeLineDiff(leftText: string, rightText: string): DiffLine[] {
  const a = leftText.replace(/\r\n/g, '\n').split('\n');
  const b = rightText.replace(/\r\n/g, '\n').split('\n');
  const n = a.length;
  const m = b.length;

  const dp: Int32Array[] = Array.from({ length: n + 1 }, () => new Int32Array(m + 1));
  for (let i = n - 1; i >= 0; i--) {
    for (let j = m - 1; j >= 0; j--) {
      if (a[i] === b[j]) {
        dp[i][j] = dp[i + 1][j + 1] + 1;
      } else {
        dp[i][j] = Math.max(dp[i + 1][j], dp[i][j + 1]);
      }
    }
  }

  const out: DiffLine[] = [];
  let i = 0;
  let j = 0;
  while (i < n && j < m) {
    if (a[i] === b[j]) {
      out.push({ kind: 'same', leftNum: i + 1, rightNum: j + 1, text: a[i] });
      i++;
      j++;
    } else if (dp[i + 1][j] >= dp[i][j + 1]) {
      out.push({ kind: 'del', leftNum: i + 1, text: a[i] });
      i++;
    } else {
      out.push({ kind: 'add', rightNum: j + 1, text: b[j] });
      j++;
    }
  }
  while (i < n) {
    out.push({ kind: 'del', leftNum: i + 1, text: a[i] });
    i++;
  }
  while (j < m) {
    out.push({ kind: 'add', rightNum: j + 1, text: b[j] });
    j++;
  }
  return out;
}

export const CodeDiffModal: React.FC<CodeDiffModalProps> = ({
  unitTitle,
  userCode,
  referenceCode,
  onClose,
}) => {
  const diff = useMemo(() => computeLineDiff(userCode, referenceCode), [userCode, referenceCode]);
  const added = diff.filter((d) => d.kind === 'add').length;
  const deleted = diff.filter((d) => d.kind === 'del').length;

  return (
    <div className="modal-backdrop" onClick={onClose}>
      <div className="modal-panel" style={{ width: 'min(980px, 96vw)' }} onClick={(e) => e.stopPropagation()}>
        <div className="modal-head">
          <div>
            <div style={{ fontWeight: 700, fontSize: 14.5 }}>Diff · {unitTitle}</div>
            <div style={{ fontSize: 11.5, color: 'var(--ink-muted)', fontFamily: 'var(--font-mono)', marginTop: 2 }}>
              <span style={{ color: 'var(--vermilion)' }}>-{deleted}</span>{' '}
              <span style={{ color: 'var(--emerald)' }}>+{added}</span>
            </div>
          </div>
          <button type="button" className="btn btn-ghost" onClick={onClose}>
            <X size={15} />
          </button>
        </div>

        <div className="modal-body" style={{ padding: 0, background: '#0d1117', color: '#e6edf3' }}>
          <div style={{ fontFamily: 'var(--font-mono)', fontSize: 12, lineHeight: 1.55 }}>
            {diff.map((line, idx) => {
              const bg =
                line.kind === 'add'
                  ? 'rgba(63, 185, 80, 0.16)'
                  : line.kind === 'del'
                    ? 'rgba(248, 81, 73, 0.16)'
                    : 'transparent';
              const prefix = line.kind === 'add' ? '+' : line.kind === 'del' ? '-' : ' ';
              const color =
                line.kind === 'add' ? '#7ee787' : line.kind === 'del' ? '#ffa198' : '#c9d1d9';
              return (
                <div
                  key={idx}
                  style={{
                    display: 'grid',
                    gridTemplateColumns: '42px 42px 20px 1fr',
                    background: bg,
                    padding: '1px 12px',
                    whiteSpace: 'pre',
                    overflowX: 'auto',
                  }}
                >
                  <span style={{ color: '#6e7681', textAlign: 'right', paddingRight: 8 }}>{line.leftNum ?? ''}</span>
                  <span style={{ color: '#6e7681', textAlign: 'right', paddingRight: 8 }}>{line.rightNum ?? ''}</span>
                  <span style={{ color, fontWeight: 700 }}>{prefix}</span>
                  <span style={{ color }}>{line.text}</span>
                </div>
              );
            })}
          </div>
        </div>
      </div>
    </div>
  );
};
