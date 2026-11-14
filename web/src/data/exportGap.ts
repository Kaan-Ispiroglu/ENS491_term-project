// Gap report exports built in the browser: used in demo mode, where there is
// no server to render them, and for the numbered reference list on the report.

import { KIND_LABEL, VERDICT_LABEL } from '../components/Marks';
import { bandBasis, bandLabel } from './generate';
import type { Gap, Project } from './types';

export interface Ref {
  n: number;
  authors: string;
  year: number;
  title: string;
}

/** Number every cited paper once, in order of first citation. */
export function references(g: Gap) {
  const refs: Ref[] = [];
  const add = (authors: string, year: number, title: string) => {
    const hit = refs.find((r) => r.title === title);
    if (hit) return hit.n;
    refs.push({ n: refs.length + 1, authors, year, title });
    return refs.length;
  };
  const closedBy = g.closedBy ? add(g.closedBy.authors, g.closedBy.year, g.closedBy.paper) : null;
  const quotes = g.quotes.map((q) => add(q.authors, q.year, q.paper));
  const rebuttal = g.rebuttal ? add(g.rebuttal.authors, g.rebuttal.year, g.rebuttal.paper) : null;
  return { refs, closedBy, quotes, rebuttal };
}

export function gapMarkdown(p: Project, g: Gap): string {
  const basis = bandBasis(g);
  const { refs } = references(g);
  const lines = [
    `# ${g.title}`,
    '',
    `*Gap report from the map “${p.topic}”. ${KIND_LABEL[g.kind]}. Status: ${VERDICT_LABEL[g.verdict]}${basis ? `, ${bandLabel(g).toLowerCase()}` : ''}.*`,
    '',
    `**Abstract.** ${g.claim}`,
    '',
    ...(basis ? [`**Likelihood.** ${bandLabel(g)}. ${basis}`, ''] : []),
    `## 1. Evidence from the map`,
    ...g.grounds.map((x) => `- ${x}`),
    '',
    `## 2. Why it matters`,
    g.warrant,
    '',
    ...(g.quotes.length ? ['## 3. What authors have written', ...g.quotes.map((q) => `> ${q.text}\n>\n> ${q.authors} (${q.year}), ${q.section} section.\n`)] : []),
    ...(g.rebuttal ? ['## 4. Closest prior work', `${g.rebuttal.authors} (${g.rebuttal.year}). ${g.rebuttal.why}`, ''] : []),
    `## 5. Proposed research question`,
    g.question,
    '',
    `## 6. A minimal study`,
    `- Data: ${g.study.data}`,
    `- Method: ${g.study.method}`,
    `- Baseline: ${g.study.baseline}`,
    `- Measure: ${g.study.metric}`,
    '',
    ...(refs.length ? ['## References', ...refs.map((r) => `${r.n}. ${r.authors} (${r.year}). *${r.title}*.`), ''] : []),
    p.demo ? '_Demo data: papers and quotes are synthetic._' : '',
  ];
  return lines.join('\n');
}

/** The reference list of a gap as BibTeX. */
export function gapBibtex(g: Gap): string {
  const { refs } = references(g);
  return (
    refs
      .map((r) => {
        const surname = (r.authors.split(/[ ,]/)[0] || 'ref').replace(/[^A-Za-z]/g, '').toLowerCase() || 'ref';
        return `@article{${surname}${r.year}_${r.n},\n  author = {${r.authors}},\n  title = {${r.title}},\n  year = {${r.year}}\n}`;
      })
      .join('\n\n') + '\n'
  );
}

function saveText(name: string, text: string, type: string) {
  const url = URL.createObjectURL(new Blob([text], { type }));
  const a = document.createElement('a');
  a.href = url;
  a.download = name;
  a.click();
  URL.revokeObjectURL(url);
}

/** Downloads a gap report or its references from the data in the browser. */
export function downloadGapLocal(p: Project, g: Gap, format: 'md' | 'bib') {
  const stem = g.title.toLowerCase().replace(/[^a-z0-9]+/g, '-').slice(0, 40);
  if (format === 'md') saveText(`gap-report-${stem}.md`, gapMarkdown(p, g), 'text/markdown');
  else saveText(`gap-references-${stem}.bib`, gapBibtex(g), 'application/x-bibtex');
}

/** Downloads from the server's export URL. */
export function downloadFromUrl(url: string) {
  const a = document.createElement('a');
  a.href = url;
  a.download = '';
  a.click();
}
