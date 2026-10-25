// Demo research assistant. It answers only from the data of the map in view
// (papers, counts, gaps, verdicts) and cites what it uses. The real version
// sends the same context to /api/query; the reply shape stays the same.

import { cellKey, countCells, gapProbability, rankGap } from './generate';
import type { Question } from './conversation';
import type { Dimension, DimValue, Gap, GapKind, Paper, Project } from './types';

export type MapCommand =
  | { type: 'axes'; x?: string; y?: string }
  | { type: 'filter'; kind: 'all' | GapKind };

export interface Source {
  label: string;
  to?: string;
}

/** A one-click action under an answer. */
export type ReplyAction =
  | { type: 'command'; label: string; command: MapCommand }
  | { type: 'open'; label: string; to: string }
  | { type: 'watch'; label: string; gapId: string }
  | { type: 'export'; label: string; gapId: string; format: 'bib' | 'md' };

export interface Reply {
  /** Light markup: blank-line paragraphs, "- " bullets, **bold**, [n] citations. */
  text: string;
  sources: Source[];
  links: Array<{ label: string; to: string }>;
  /** Follow-up questions shown as chips; clicking one asks it. */
  suggestions?: string[];
  /** A clarifying question shown as a clickable card; the answer is sent as the next message. */
  ask?: Question;
  actions?: ReplyAction[];
  command?: MapCommand;
  /** Plain description of what the command changed, shown under the answer. */
  applied?: string;
}

export interface AssistantContext {
  projects: Project[];
  project?: Project;
  gap?: Gap;
}

const pct = (v: number) => `${Math.round(v * 100)}%`;

const KIND_WORDS: Array<[GapKind, RegExp, string]> = [
  ['contradiction', /contradict|conflict|disagree/, 'conflicting findings'],
  ['persistent', /recurring|persistent|repeated|limitation/, 'recurring limitations'],
  ['bridge', /missing link|bridge|link/, 'missing links'],
  ['empty-cell', /unstudied|empty|combination/, 'unstudied combinations'],
];

const STOP = new Set(['study', 'studies', 'model', 'models', 'family', 'method', 'based', 'learning', 'detection', 'generation', 'setting', 'other', 'with', 'from']);

function cite(p: Paper) {
  return `${p.authors} (${p.year}). ${p.title}. ${p.venue}.`;
}

function valueMentioned(q: string, v: DimValue) {
  const label = v.label.toLowerCase();
  if (q.includes(label)) return true;
  return label
    .split(/[^a-z0-9]+/)
    .filter((w) => w.length >= 4 && !STOP.has(w))
    .some((w) => new RegExp(`\\b${w}`).test(q));
}

function mentionedValues(q: string, dims: Dimension[]) {
  const hits: Array<{ dim: Dimension; value: DimValue }> = [];
  for (const dim of dims) for (const value of dim.values) if (valueMentioned(q, value)) hits.push({ dim, value });
  return hits;
}

function mentionedDims(q: string, dims: Dimension[]) {
  return dims.filter((d) => q.includes(d.name.toLowerCase()) || q.includes(d.id.toLowerCase()));
}

function gapLink(p: Project, g: Gap) {
  return { label: g.title, to: `/p/${p.id}/gaps/${g.id}` };
}

function ranked(p: Project) {
  return p.gaps.filter((g) => g.verdict === 'open' || g.verdict === 'partial').sort((a, b) => rankGap(b) - rankGap(a));
}

export const SUGGESTIONS = {
  home: ['Which map has the most open gaps?', 'How does a map get built?', 'What counts as a gap?'],
  map: ['Summarise this map', 'Which gap should I start with?', 'Show only conflicting findings', 'Which papers should I read first?'],
  gap: ['Why was this gap flagged?', 'What does the percentage mean?', 'Has anyone done this already?', 'How would I study it?'],
};

/** Opens the assistant (the shell listens) and asks it a question about what is in view. */
export const ASK_EVENT = 'researchlens:ask';
export function askAssistant(question: string) {
  window.dispatchEvent(new CustomEvent<string>(ASK_EVENT, { detail: question }));
}

/** Demo replies: the scripted answer plus follow-up chips and one-click actions. */
export function answer(raw: string, ctx: AssistantContext): Reply {
  const reply = answerCore(raw, ctx);
  const { project: p, gap: g } = ctx;
  const asked = raw.toLowerCase().trim();

  if (!reply.suggestions && !reply.ask) {
    const pool = g
      ? ['Why was this gap flagged?', 'Why is it still open?', 'Has anyone done this already?', 'How could I narrow it?', 'How would I study it?']
      : p
        ? ['Summarise this map', 'Which gap should I start with?', 'Which papers should I read first?', 'Show only conflicting findings', 'Compare two dimensions']
        : SUGGESTIONS.home;
    reply.suggestions = pool.filter((x) => x.toLowerCase() !== asked).slice(0, 3);
  }

  if (!reply.actions && !reply.ask) {
    const gapId = g?.id ?? reply.links.map((l) => l.to.match(/\/gaps\/([^/]+)$/)?.[1]).find(Boolean);
    const target = p?.gaps.find((x) => x.id === gapId);
    // Only an answer grounded in the map earns actions; "I could not match that" gets none.
    if (target && (reply.sources.length > 0 || reply.links.length > 0)) {
      const actions: ReplyAction[] = [{ type: 'watch', label: 'Watch this gap', gapId: target.id }];
      if (!g) actions.unshift({ type: 'open', label: 'Open the report', to: `/p/${p!.id}/gaps/${target.id}` });
      actions.push({ type: 'export', label: 'Download references', gapId: target.id, format: 'bib' });
      reply.actions = actions;
    }
  }
  return reply;
}

function answerCore(raw: string, ctx: AssistantContext): Reply {
  const q = raw.toLowerCase().trim();
  const { project: p, gap: g } = ctx;
  const reply: Reply = { text: '', sources: [], links: [] };

  if (/^(hi|hello|hey|merhaba)\b/.test(q)) {
    reply.text = p
      ? `Hello. I can answer questions about **${p.topic}** using the ${p.papers.length} papers and ${p.gaps.length} gaps in this map. I cite every paper I use, and I say so when the map has no answer.`
      : 'Hello. Open one of your maps and I can answer questions about its papers and gaps, or ask me how ResearchLens works.';
    return reply;
  }

  // Questions that do not need a map.
  if (/what counts as a gap|what is a gap|what's a gap/.test(q)) {
    reply.text =
      'A gap is a question the literature has not answered yet. ResearchLens looks for four kinds:\n\n- **Unstudied combinations**: two well-studied things nobody has studied together.\n- **Conflicting findings**: papers that report opposite results.\n- **Recurring limitations**: a weakness authors keep naming for years.\n- **Missing links**: A is linked to B and B to C, but nobody has tested A with C.\n\nEach one is then checked against the literature for papers that already fill it.';
    return reply;
  }
  if (/how (does|is) (a )?map (get )?(built|made)|how does this work|how do i start/.test(q)) {
    reply.text =
      'A map is built in five steps:\n\n- **Finding papers** with two independent searches, spread across years.\n- **Reading** each paper and placing it on your dimensions, keeping the sentence that justifies it.\n- **Looking for gaps** in the resulting table.\n- **Checking prior work**: searching for papers that already fill each gap.\n- **Writing reports** for the gaps that survive.\n\nYou confirm the dimensions before anything is searched.';
    reply.links.push({ label: 'Start a new map', to: '/new' });
    return reply;
  }

  if (!p) {
    if (/most open|which map|best map/.test(q)) {
      const counts = ctx.projects
        .filter((x) => x.status === 'ready')
        .map((x) => ({ x, n: x.gaps.filter((gg) => gg.verdict === 'open').length }))
        .sort((a, b) => b.n - a.n);
      if (!counts.length) {
        reply.text = 'None of your maps has been built yet.';
        return reply;
      }
      reply.text = counts.map(({ x, n }) => `- **${x.topic}**: ${n} open gap${n === 1 ? '' : 's'}`).join('\n');
      reply.links = counts.slice(0, 1).map(({ x }) => ({ label: `Open ${x.topic}`, to: `/p/${x.id}` }));
      return reply;
    }
    reply.text = 'Open a map first and I can answer from its papers and gaps. Here I can only compare your maps or explain how ResearchLens works.';
    return reply;
  }

  // Gap-specific questions.
  if (g) {
    const prob = gapProbability(g);
    if (/mean|percent|%|likel|probab|how sure|confiden|trust/.test(q)) {
      if (g.closedBy || prob === null || !g.confidence) {
        reply.text = g.closedBy
          ? `This gap has been addressed by a published paper, so its likelihood dropped to ${pct(prob ?? 0)}. See the "Addressed by" section of the report.`
          : 'This gap has not been checked yet, so there is no likelihood. It ranked below the ten candidates that were checked.';
        return reply;
      }
      const c = g.confidence;
      reply.text = `**${pct(prob!)}** is how likely it is that no paper has filled this gap yet.\n\nIt combines three measured numbers:\n\n- The searches found an estimated **${pct(c.coverage)}** of the relevant literature.\n- Papers were read correctly **${pct(c.extraction)}** of the time on a hand-checked sample.\n- Of gaps like this one, about **${pct(c.prior)}** usually turn out to be filled already.\n\nThe check read ${c.papersChecked} candidate papers and none filled the gap. Because the search could still have missed a paper, the figure is ${pct(prob!)} rather than 100%.`;
      return reply;
    }
    if (/prior|already|anyone|done before|closest|existing/.test(q)) {
      if (g.closedBy) {
        reply.text = `Yes. ${g.closedBy.why} [1]`;
        reply.sources.push({ label: `${g.closedBy.authors} (${g.closedBy.year}). ${g.closedBy.paper}.` });
      } else if (g.rebuttal) {
        reply.text = `The closest paper found is related but does not fill the gap: ${g.rebuttal.why} [1]`;
        reply.sources.push({ label: `${g.rebuttal.authors} (${g.rebuttal.year}). ${g.rebuttal.paper}.` });
      } else if (g.confidence) {
        reply.text = `Not that the check could find. It read ${g.confidence.papersChecked} candidate papers, including papers that cite the sources of this gap, and none studies it. If you know one, use **Challenge** on the report and give its DOI.`;
      } else {
        reply.text = 'This gap has not been checked for prior work yet.';
      }
      return reply;
    }
    if (/still open|why .*open|remain/.test(q) && g.confidence && !g.closedBy) {
      reply.text = `The check read ${g.confidence.papersChecked} candidate papers, including papers that cite the sources of this gap, and none studies it. Because some papers can be missed, it is reported as ${pct(gapProbability(g) ?? 0)} likely open rather than certain.`;
      reply.suggestions = ['What does the percentage mean?', 'Has anyone done this already?'];
      return reply;
    }
    if (/narrow|scope down|smaller|specific/.test(q)) {
      const vals = g.cell ? Object.entries(g.cell).map(([dimId, vId]) => p.dims.find((d) => d.id === dimId)?.values.find((v) => v.id === vId)?.label).filter(Boolean) : [];
      reply.text = `Three ways to make it smaller and easier to defend:\n\n- Pick **one** of the two values${vals.length ? ` (${vals.join(' or ')})` : ''} and fix a single setting for it, such as one language or one benchmark.\n- Shorten the time window to papers published since the nearest neighbours appeared.\n- Keep the baseline from the minimal study and drop the extra measures.\n\nOn the map you can also split a value into finer ones and re-check.`;
      reply.suggestions = ['How would I study it?', 'Has anyone done this already?'];
      return reply;
    }
    if (/why|flag|reason|evidence|grounds/.test(q)) {
      const quotes = g.quotes.slice(0, 2);
      reply.text = `It was flagged as ${kindPhrase(g.kind)} because:\n\n${g.grounds.map((x) => `- ${x}`).join('\n')}\n\n${g.warrant}${
        quotes.length ? `\n\nThe authors themselves point to it: “${quotes[0].text}” [1]` : ''
      }`;
      quotes.slice(0, 1).forEach((qq) => reply.sources.push({ label: `${qq.authors} (${qq.year}). ${qq.paper}. ${qq.section} section.` }));
      return reply;
    }
    if (/question|study|how (would|could|can|should) i|design|experiment|method|thesis/.test(q)) {
      if (g.verdict === 'closed' || g.verdict === 'unverified') {
        reply.text = 'There is no proposed study for this gap, because it has either been addressed or not been checked yet.';
        return reply;
      }
      reply.text = `A research question that would close it:\n\n**${g.question}**\n\nThe smallest study that answers it:\n\n- **Data:** ${g.study.data}\n- **Method:** ${g.study.method}\n- **Baseline:** ${g.study.baseline}\n- **Measure:** ${g.study.metric}`;
      return reply;
    }
  }

  // Map commands.
  for (const [kind, re, phrase] of KIND_WORDS) {
    if (re.test(q) && /show|only|filter|list|which|any|find/.test(q)) {
      const list = ranked(p).filter((x) => x.kind === kind);
      reply.command = { type: 'filter', kind };
      reply.applied = `Gap list filtered to ${phrase}.`;
      reply.text = list.length
        ? `There ${list.length === 1 ? 'is' : 'are'} ${list.length} ${phrase} in this map:\n\n${list.map((x) => `- **${x.title}** (${pct(gapProbability(x) ?? 0)} likely open)`).join('\n')}`
        : `This map has no ${phrase} that are still open.`;
      reply.links = list.slice(0, 3).map((x) => gapLink(p, x));
      return reply;
    }
  }

  const dimsHit = mentionedDims(q, p.dims);
  if (!dimsHit.length && p.dims.length > 1 && /compare|switch|swap|rows|columns|axes|axis/.test(q)) {
    reply.text = 'One quick question before I change the map.';
    reply.ask = {
      id: 'axis',
      kind: 'single',
      prompt: 'Which dimension should the rows show?',
      why: 'The columns keep their current dimension unless you name both.',
      options: p.dims.map((d) => ({ id: d.id, label: d.name, detail: `${d.values.length} values` })),
      allowOther: false,
      allowSkip: false,
    };
    return reply;
  }
  if (dimsHit.length && (/by|compare|switch|show|rows|columns|axis|across|against/.test(q) || q.split(/\s+/).length <= 4)) {
    const cmd: MapCommand = dimsHit.length >= 2 ? { type: 'axes', x: dimsHit[0].id, y: dimsHit[1].id } : { type: 'axes', y: dimsHit[0].id };
    reply.command = cmd;
    reply.applied =
      dimsHit.length >= 2 ? `Map set to ${dimsHit[1].name} by ${dimsHit[0].name}.` : `Map rows set to ${dimsHit[0].name}.`;
    const d = dimsHit[dimsHit.length >= 2 ? 1 : 0];
    const sizes = d.values.map((v) => ({ v, n: p.papers.filter((x) => x.facets[d.id] === v.id).length })).sort((a, b) => b.n - a.n);
    reply.text = `Papers by ${d.name.toLowerCase()}:\n\n${sizes.map(({ v, n }) => `- ${v.label}: ${n}`).join('\n')}\n\nThe least-studied value is **${sizes[sizes.length - 1].v.label}**.`;
    if (!ctx.gap) return reply;
    reply.links.push({ label: 'Back to the map', to: `/p/${p.id}` });
    return reply;
  }

  if (/start|recommend|best|strongest|which gap|where should|what should i|pick/.test(q)) {
    const list = ranked(p);
    if (!list.length) {
      reply.text = 'There are no open gaps in this map right now.';
      return reply;
    }
    const top = list[0];
    const feasible = [...list].sort((a, b) => b.feasibility - a.feasibility)[0];
    reply.text = `The highest-ranked gap is **${top.title}**: ${pct(gapProbability(top) ?? 0)} likely still open, feasibility ${pct(top.feasibility)}.${
      feasible !== top
        ? `\n\nIf you want the most feasible one for a ${p.goal === 'thesis' ? 'thesis' : 'first project'}, consider **${feasible.title}** (feasibility ${pct(feasible.feasibility)}).`
        : ''
    }\n\nRanking combines how strong the gap signal is, how likely it is still open, and how feasible it is to study.`;
    reply.links = [gapLink(p, top), ...(feasible !== top ? [gapLink(p, feasible)] : [])];
    return reply;
  }

  if (/most cited|key papers|important|read first|seminal|recent|newest|latest/.test(q)) {
    const recent = /recent|newest|latest/.test(q);
    const list = [...p.papers].sort((a, b) => (recent ? b.year - a.year || b.citations - a.citations : b.citations - a.citations)).slice(0, 5);
    reply.text = `${recent ? 'The most recent papers' : 'The most-cited papers'} in this map:\n\n${list.map((x, i) => `- ${x.title} [${i + 1}]`).join('\n')}`;
    reply.sources = list.map((x) => ({ label: cite(x) }));
    return reply;
  }

  const values = mentionedValues(q, p.dims);
  if (values.length) {
    const a = values[0];
    const b = values.find((v) => v.dim.id !== a.dim.id);
    if (b) {
      const n = countCells(p.papers, a.dim.id, b.dim.id).get(cellKey(a.value.id, b.value.id)) ?? 0;
      const papers = p.papers
        .filter((x) => x.facets[a.dim.id] === a.value.id && x.facets[b.dim.id] === b.value.id)
        .sort((x, y) => y.citations - x.citations)
        .slice(0, 3);
      const gap = p.gaps.find((gg) => gg.cell?.[a.dim.id] === a.value.id && gg.cell?.[b.dim.id] === b.value.id);
      reply.text =
        n === 0
          ? `The map has **no papers** on ${a.value.label.toLowerCase()} with ${b.value.label.toLowerCase()}.${
              gap ? ` It is flagged as a gap: **${gap.title}**.` : ' It was not flagged as a gap, so it may be an unlikely combination.'
            }`
          : `The map has **${n} papers** on ${a.value.label.toLowerCase()} with ${b.value.label.toLowerCase()}. The most cited:\n\n${papers
              .map((x, i) => `- ${x.title} [${i + 1}]`)
              .join('\n')}`;
      reply.sources = papers.map((x) => ({ label: cite(x) }));
      if (gap) reply.links.push(gapLink(p, gap));
      return reply;
    }
    const papers = p.papers.filter((x) => x.facets[a.dim.id] === a.value.id);
    const top = [...papers].sort((x, y) => y.citations - x.citations).slice(0, 3);
    const gaps = p.gaps.filter((gg) => gg.cell?.[a.dim.id] === a.value.id && gg.verdict !== 'closed');
    reply.text = `**${papers.length} papers** in the map involve ${a.value.label.toLowerCase()} (${a.dim.name.toLowerCase()}). The most cited:\n\n${top
      .map((x, i) => `- ${x.title} [${i + 1}]`)
      .join('\n')}${gaps.length ? `\n\nIt is part of ${gaps.length} open gap${gaps.length === 1 ? '' : 's'}.` : ''}`;
    reply.sources = top.map((x) => ({ label: cite(x) }));
    reply.links = gaps.slice(0, 3).map((x) => gapLink(p, x));
    return reply;
  }

  if (/summar|overview|about this map|explain the map|what is this|tell me about/.test(q)) {
    const [x, y] = p.dims;
    const counts = countCells(p.papers, x.id, y.id);
    let best = { k: '', n: 0 };
    counts.forEach((n, k) => {
      if (n > best.n) best = { k, n };
    });
    const [bx, by] = best.k.split('|');
    const open = p.gaps.filter((gg) => gg.verdict === 'open');
    const top = ranked(p)[0];
    reply.text = `This map covers **${p.papers.length} papers** from ${p.window[0]} to ${p.window[1]}, placed on ${p.dims.length} dimensions: ${p.dims
      .map((d) => d.name.toLowerCase())
      .join(', ')}.\n\nThe most-studied combination is ${x.values.find((v) => v.id === bx)?.label.toLowerCase()} with ${y.values
      .find((v) => v.id === by)
      ?.label.toLowerCase()} (${best.n} papers).\n\nThere are **${open.length} open gaps**${top ? `; the highest-ranked is **${top.title}**` : ''}. The searches found an estimated ${pct(
      p.coverage,
    )} of the relevant literature.`;
    if (top) reply.links.push(gapLink(p, top));
    return reply;
  }

  reply.text = `I can only answer from this map's papers and gaps, and I could not match that question to them. Try asking about a value on one of the dimensions (${p.dims
    .slice(0, 2)
    .map((d) => d.values[0]?.label)
    .join(', ')}), a type of gap, or ${g ? 'why this gap was flagged' : 'which gap to start with'}.`;
  return reply;
}

function kindPhrase(kind: GapKind) {
  return {
    'empty-cell': 'an unstudied combination',
    bridge: 'a missing link',
    contradiction: 'conflicting findings',
    persistent: 'a recurring limitation',
  }[kind];
}
