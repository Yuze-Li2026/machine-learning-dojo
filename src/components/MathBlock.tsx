import React, { useMemo } from 'react';
import katex from 'katex';

interface MathBlockProps {
  latex: string;
  displayMode?: boolean;
}

export const MathBlock: React.FC<MathBlockProps> = ({ latex, displayMode = true }) => {
  const html = useMemo(() => {
    try {
      if (latex.length > 10_000) return null;
      return katex.renderToString(latex, {
        displayMode,
        throwOnError: true,
        trust: false,
        maxExpand: 500,
        maxSize: 10,
        strict: false,
      });
    } catch {
      return null;
    }
  }, [latex, displayMode]);

  // Only KaTeX-generated markup may enter this HTML sink. Invalid/user-
  // controlled source is displayed through React's escaped text rendering.
  if (html === null) {
    return <div className="eq-math"><code className="math-fallback">{latex.slice(0, 10_000)}</code></div>;
  }
  return <div className="eq-math" dangerouslySetInnerHTML={{ __html: html }} />;
};
