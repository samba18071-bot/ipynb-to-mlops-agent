import type { ReactNode } from 'react';

const PATTERNS: Record<string, RegExp> = {
  py: /(#.*$|"""[\s\S]*?"""|'''[\s\S]*?'''|"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|@[A-Za-z_][A-Za-z0-9_.]*|\b(?:def|class|import|from|return|async|await|if|elif|else|for|while|with|as|try|except|finally|raise|pass|True|False|None|and|or|not|in|is|lambda|yield|break|continue)\b|\b\d+(?:\.\d+)?\b)/g,
  yml: /(#.*$|"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|^[ \t-]*[A-Za-z0-9_.-]+(?=:)|\b(?:true|false|null)\b|\b\d+(?:\.\d+)?\b)/gm,
  dkr: /(#.*$|"(?:\\.|[^"\\])*"|^(?:FROM|AS|WORKDIR|ENV|ARG|COPY|ADD|RUN|USER|EXPOSE|HEALTHCHECK|CMD|ENTRYPOINT|LABEL|VOLUME)\b)/g,
  json: /("(?:\\.|[^"\\])*"(?=\s*:)|"(?:\\.|[^"\\])*"|\b(?:true|false|null)\b|-?\b\d+(?:\.\d+)?\b)/g,
};

function detectLang(path: string): string {
  const lower = path.toLowerCase();
  if (lower.endsWith('.py')) return 'py';
  if (lower.endsWith('.yml') || lower.endsWith('.yaml')) return 'yml';
  if (lower.endsWith('dockerfile')) return 'dkr';
  if (lower.endsWith('.json')) return 'json';
  return 'plain';
}

export function highlightLines(path: string, content: string): ReactNode[] {
  const lang = detectLang(path);
  const re = PATTERNS[lang];
  const lines = content.split('\n');
  if (!re) return [content];

  const nodes: ReactNode[] = [];
  lines.forEach((line, lineIdx) => {
    let last = 0;
    re.lastIndex = 0;
    let m: RegExpExecArray | null;
    while ((m = re.exec(line)) !== null) {
      if (m.index > last) {
        nodes.push(line.slice(last, m.index));
      }
      const tok = m[0];
      let cls = 'tok-kw';
      if (tok.startsWith('#')) cls = 'tok-cmt';
      else if (tok.startsWith('@')) cls = 'tok-dec';
      else if (tok.startsWith('"') || tok.startsWith("'")) {
        cls = lang === 'json' && /^\s*:/.test(line.slice(m.index + tok.length)) ? 'tok-key' : 'tok-str';
      } else if (/^-?\d/.test(tok)) cls = 'tok-num';
      else if (lang === 'yml' && /^\s*:/.test(line.slice(m.index + tok.length))) cls = 'tok-key';

      nodes.push(
        <span key={`${lineIdx}-${m.index}`} className={cls}>
          {tok}
        </span>,
      );
      last = re.lastIndex;
      if (m.index === re.lastIndex) re.lastIndex += 1;
    }
    if (last < line.length) nodes.push(line.slice(last));
    if (lineIdx < lines.length - 1) nodes.push('\n');
  });
  return nodes;
}
