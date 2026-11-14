// The scoping conversation without a backend (VITE_DEMO=1). Same shapes as the
// real API; every number is drawn deterministically from the topic and labelled
// as demo data, so nothing here is presented as a real search.

import type { Answer, Conversation, Question, ScopeSummary } from './conversation';
import { rng } from './generate';
import { proposeDimensions } from './seed';
import type { Dimension, Goal } from './types';

interface State {
  topic: string;
  seed: number;
  answers: Record<string, Answer>;
  order: string[];
}

const states = new Map<string, State>();
const THIS_YEAR = new Date().getFullYear();
const ORDER = ['scope', 'goal', 'window', 'dims', 'exclude'];
const delay = (ms = 450) => new Promise((r) => setTimeout(r, ms));

function hash(s: string) {
  let h = 2166136261;
  for (let i = 0; i < s.length; i++) h = Math.imul(h ^ s.charCodeAt(i), 16777619);
  return h >>> 0;
}

const sampleSize = (st: State) => 30 + Math.floor(rng(st.seed)() * 30);

function years(st: State): Record<string, number> {
  const r = rng(st.seed + 7);
  const out: Record<string, number> = {};
  const n = sampleSize(st);
  for (let i = 9; i >= 0; i--) out[String(THIS_YEAR - i)] = Math.max(1, Math.round((n / 10) * (0.4 + (9 - i) * 0.14 + r() * 0.5)));
  return out;
}

function fills(st: State, dims: Dimension[]) {
  const r = rng(st.seed + 13);
  const out: Record<string, number> = {};
  dims.forEach((d, i) => (out[d.id] = Math.round((i === dims.length - 1 && dims.length > 2 ? 0.4 + r() * 0.2 : 0.65 + r() * 0.3) * 100) / 100));
  return out;
}

function buildQuestion(st: State, id: string): Question {
  const n = sampleSize(st);
  const r = rng(st.seed + id.length * 31);
  const demo = (k: number) => `${k} of ${n} sample papers (demo data)`;
  const dims = proposeDimensions(st.topic);
  switch (id) {
    case 'scope': {
      const sub = dims[0].values.slice(0, 2);
      return {
        id,
        kind: 'single',
        prompt: 'How wide should the map be?',
        why: 'A narrower topic gives a denser map with clearer gaps; a broader one shows more of the surrounding field.',
        options: [
          ...sub.map((v) => ({ id: `narrow-${v.id}`, label: `Narrow to ${v.label.toLowerCase()}`, detail: 'Only papers that take this approach.', evidence: demo(Math.round(n * (0.25 + r() * 0.25))) })),
          { id: 'keep', label: 'Keep the whole topic', detail: st.topic, evidence: demo(n) },
          { id: 'broaden', label: 'Broaden to the wider field', detail: 'Includes neighbouring subfields.', evidence: 'more than the sample (demo data)' },
        ],
        allowOther: true,
        allowSkip: false,
        preselected: ['keep'],
      };
    }
    case 'goal':
      return {
        id,
        kind: 'single',
        prompt: 'What is the map for?',
        why: 'It changes which gaps are ranked first.',
        options: [
          { id: 'thesis', label: 'A thesis topic', detail: 'Narrow gaps you could close in a year with public data.' },
          { id: 'grant', label: 'A grant proposal', detail: 'Gaps with large, growing neighbourhoods.' },
          { id: 'related-work', label: 'A related-work section', detail: 'Coverage: every dense area and who works there.' },
        ],
        allowOther: false,
        allowSkip: false,
      };
    case 'window': {
      const y = years(st);
      return {
        id,
        kind: 'single',
        prompt: 'Which publication years should it cover?',
        why: 'Older work is cheaper to read but may no longer describe the field.',
        options: [5, 8, 12].map((k) => ({
          id: `last-${k}`,
          label: `The last ${k} years`,
          detail: `${THIS_YEAR - k} to ${THIS_YEAR}`,
          evidence: demo(Object.entries(y).filter(([yr]) => Number(yr) >= THIS_YEAR - k).reduce((a, [, c]) => a + c, 0)),
        })),
        allowOther: true,
        allowSkip: false,
        preselected: ['last-8'],
        chart: { kind: 'years', counts: y },
      };
    }
    case 'dims': {
      const f = fills(st, dims);
      return {
        id,
        kind: 'multi',
        prompt: 'Which dimensions should the papers be placed on?',
        why: 'A gap is a combination of values that nobody has studied. Dimensions that abstracts rarely state make poor axes.',
        options: dims.map((d) => ({
          id: d.id,
          label: d.name,
          detail: d.values.map((v) => v.label).join(', '),
          evidence: `stated in ${demo(Math.round(f[d.id] * n))}`,
        })),
        allowOther: true,
        allowSkip: false,
        preselected: dims.filter((d) => f[d.id] >= 0.6).map((d) => d.id),
      };
    }
    default: {
      return {
        id: 'exclude',
        kind: 'multi',
        prompt: 'Are there kinds of papers to leave out?',
        why: 'They stay out of every count on the map.',
        options: ['Reviews and surveys', 'Simulation-only studies', 'Papers not peer reviewed', 'Papers not in English'].map((label, i) => ({
          id: `ex${i}`,
          label,
          evidence: demo(Math.round(n * (0.05 + r() * 0.2))),
        })),
        allowOther: true,
        allowSkip: true,
      };
    }
  }
}

function summarise(st: State): ScopeSummary {
  const a = st.answers;
  const n = sampleSize(st);
  const base = proposeDimensions(st.topic);
  const q = (id: string) => buildQuestion(st, id);
  const sc = a.scope;
  let topic = st.topic;
  let share = 1;
  if (sc?.other?.trim()) topic = sc.other.trim();
  else if (sc?.selected[0]?.startsWith('narrow-')) {
    const v = base[0].values.find((x) => `narrow-${x.id}` === sc.selected[0]);
    topic = `${st.topic}, ${v?.label.toLowerCase() ?? 'one approach'}`;
    share = 0.4;
  } else if (sc?.selected[0] === 'broaden') share = 2.2;
  const goal = ((a.goal?.selected[0] as Goal) ?? 'thesis') as Goal;

  let window: [number, number] = [THIS_YEAR - 8, THIS_YEAR];
  const w = a.window;
  if (w?.other) {
    const ys = (w.other.match(/\d{4}/g) ?? []).map(Number).sort();
    if (ys.length >= 2) window = [ys[0], ys[ys.length - 1]];
  } else if (w?.selected[0]) window = [THIS_YEAR - Number(w.selected[0].replace('last-', '')), THIS_YEAR];

  const chosen = new Set(a.dims?.selected ?? []);
  const dims: Dimension[] = base.filter((d) => chosen.has(d.id));
  const f = fills(st, base);
  const dimFill: Record<string, number> = {};
  dims.forEach((d) => (dimFill[d.id] = f[d.id]));
  const custom = a.dims?.other?.trim();
  if (custom) {
    const id = custom.toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-|-$/g, '') || 'custom';
    dims.push({ id, name: custom, values: ['Mainly', 'Partly', 'Not at all'].map((l) => ({ id: l.toLowerCase().replace(' ', '-'), label: l })) });
    dimFill[id] = 0.5;
  }
  const exq = q('exclude');
  const exclude = [...(a.exclude?.selected ?? []).map((id) => exq.options.find((o) => o.id === id)?.label ?? id), ...(a.exclude?.other ? [a.exclude.other] : [])].map((s) => s.toLowerCase());

  const span = window[1] - window[0] + 1;
  const estimatedPapers = Math.round((n * 14 * share * span) / 8 / 10) * 10;
  const notes: string[] = [];
  if (dims.length < 2) notes.push('A map needs at least two dimensions. Go back and choose another.');
  if (estimatedPapers < 200) notes.push('Few papers: the map will be thin.');
  dims.forEach((d) => dimFill[d.id] < 0.5 && notes.push(`Only about ${Math.round(dimFill[d.id] * 100)}% of abstracts state the ${d.name.toLowerCase()}, so some papers will stay unplaced on it.`));
  notes.push('These figures come from the built-in demo data, not a live search.');
  return { topic, goal, window, dims, exclude, estimatedPapers, dimFill, notes };
}

function view(id: string, st: State): Conversation {
  const answered = st.order.filter((q) => st.answers[q]);
  const next = ORDER.find((q) => !st.answers[q]) ?? null;
  const ids = next ? [...answered, next] : answered;
  return {
    projectId: id,
    questions: ids.map((q) => buildQuestion(st, q)),
    answers: structuredClone(st.answers),
    next,
    summary: next ? undefined : summarise(st),
    sample: { size: sampleSize(st), years: years(st) },
  };
}

export const demoConversation = {
  async start(topic: string): Promise<Conversation> {
    await delay(900);
    const id = `draft-${Math.random().toString(36).slice(2, 8)}`;
    const st: State = { topic, seed: hash(topic), answers: {}, order: [] };
    states.set(id, st);
    return view(id, st);
  },
  async get(id: string): Promise<Conversation> {
    const st = states.get(id);
    if (!st) throw new Error('This conversation is no longer available. Start again.');
    return view(id, st);
  },
  async answer(id: string, questionId: string, answer: Answer): Promise<Conversation> {
    await delay();
    const st = states.get(id);
    if (!st) throw new Error('This conversation is no longer available. Start again.');
    const i = ORDER.indexOf(questionId);
    for (const q of ORDER.slice(i)) delete st.answers[q];
    st.answers[questionId] = answer;
    st.order = ORDER.filter((q) => st.answers[q]);
    return view(id, st);
  },
  summary(id: string): ScopeSummary {
    const st = states.get(id);
    if (!st) throw new Error('This conversation is no longer available. Start again.');
    return summarise(st);
  },
};
