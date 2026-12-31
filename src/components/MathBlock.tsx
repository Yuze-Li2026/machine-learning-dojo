import React, { useMemo } from 'react';
import katex from 'katex';

interface MathBlockProps {
  latex: string;
  displayMode?: boolean;
}

export const MathBlock: React.FC<MathBlockProps> = ({ latex, displayMode = true }) => {
  const html = useMemo(() => {
    try {
      return katex.renderToString(latex, {
        displayMode,
        throwOnError: false,
        strict: false,
      });
    } catch {
      return latex;
    }
  }, [latex, displayMode]);

  return <div className="eq-math" dangerouslySetInnerHTML={{ __html: html }} />;
};
