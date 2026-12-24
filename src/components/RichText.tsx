import React from 'react';

interface RichTextProps {
  text: string;
  boldLeadIn?: boolean;
}

const MATH_TOKEN_RE =
  /([λ∇ΣσγδρπμθβΩε])(?:²)?_(?:\{([^}]+)\}|([a-zA-Z0-9]{1,4}))|(?<![A-Za-z0-9_])([dwxyqpzRASHQLKF])_(?:\{([^}]+)\}|([ijklnct0-9]{1,2}|ii|ij|ik|kj|bg))\b|\^\{([^}]+)\}|\^([t23])\b/g;

function renderMathFragment(segment: string, keyPrefix: string): React.ReactNode[] {
  const out: React.ReactNode[] = [];
  let lastIndex = 0;
  let match: RegExpExecArray | null;
  const re = new RegExp(MATH_TOKEN_RE.source, 'g');

  while ((match = re.exec(segment)) !== null) {
    if (match.index > lastIndex) {
      out.push(segment.slice(lastIndex, match.index));
    }
    if (match[1]) {
      const sym = match[0].startsWith(`${match[1]}²`) ? `${match[1]}²` : match[1];
      const sub = match[2] ?? match[3];
      out.push(
        <React.Fragment key={`${keyPrefix}-${match.index}`}>
          {sym}
          <sub>{sub}</sub>
        </React.Fragment>
      );
    } else if (match[4]) {
      const sub = match[5] ?? match[6];
      out.push(
        <React.Fragment key={`${keyPrefix}-${match.index}`}>
          {match[4]}
          <sub>{sub}</sub>
        </React.Fragment>
      );
    } else if (match[7]) {
      out.push(
        <sup key={`${keyPrefix}-${match.index}`}>
          {renderMathFragment(match[7], `${keyPrefix}-sup-${match.index}`)}
        </sup>
      );
    } else if (match[8]) {
      out.push(<sup key={`${keyPrefix}-${match.index}`}>{match[8]}</sup>);
    }
    lastIndex = match.index + match[0].length;
  }

  if (lastIndex < segment.length) {
    out.push(segment.slice(lastIndex));
  }
  return out;
}

function renderSegments(text: string, prefix: string): React.ReactNode[] {
  const parts = text.split(/(`[^`]+`)/g);
  return parts.map((part, i) => {
    if (part.startsWith('`') && part.endsWith('`') && part.length >= 2) {
      return (
        <code key={`${prefix}-${i}`} className="inline-code">
          {part.slice(1, -1)}
        </code>
      );
    }
    return <React.Fragment key={`${prefix}-${i}`}>{renderMathFragment(part, `${prefix}-${i}`)}</React.Fragment>;
  });
}

export const RichText: React.FC<RichTextProps> = ({ text, boldLeadIn = false }) => {
  if (boldLeadIn) {
    const colonIdx = text.indexOf('：');
    if (colonIdx > 0 && colonIdx <= 36) {
      const lead = text.slice(0, colonIdx);
      const rest = text.slice(colonIdx + 1);
      return (
        <>
          <strong>{renderSegments(lead, 'lead')}</strong>：{renderSegments(rest, 'rest')}
        </>
      );
    }
  }
  return <>{renderSegments(text, 'body')}</>;
};
