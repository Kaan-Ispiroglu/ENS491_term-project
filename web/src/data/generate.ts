import type { Confidence, Dimension, DimId, DimValue, Gap, GapBand, Paper, ValueId, ValueKind } from './types';

// Same rule as `value_kind` in backend/pipeline/base.py: the stored kind if there is one, else the label.
const CATCHALL = /^(other|others|multiple|various|several|general|hybrid of|combined)\b|^mixed$|\b(other|misc\w*)\b$/i;
const ABSENCE = /\bonly$|^(no|none|not|without|un(evaluated|reported|stated|specified|known))\b|\bnot (evaluated|stated|reported|applicable)\b/i;

export function valueKind(v: Pick<DimValue, 'label' | 'kind'>): ValueKind {
  if (v.kind === 'choice' || v.kind === 'catchall' || v.kind === 'absence') return v.kind;
  const label = v.label.trim();
  if (ABSENCE.test(label)) return 'absence';
  if (CATCHALL.test(label)) return 'catchall';
  return 'choice';
}

export function rng(seed: number) {
  let s = seed >>> 0;
  return () => {
    s = (s + 0x6d2b79f5) >>> 0;
    let t = s;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function pick<T>(r: () => number, items: T[], weights?: number[]): T {
  const w = weights && weights.length === items.length ? weights : items.map(() => 1);
  const total = w.reduce((a, b) => a + b, 0);
  let x = r() * total;
  for (let i = 0; i < items.length; i++) {
    x -= w[i];
    if (x <= 0) return items[i];
  }
  return items[items.length - 1];
}

const SURNAMES = [
  'Okafor', 'Lindqvist', 'Tanaka', 'Moreau', 'Haddad', 'Novak', 'Ribeiro', 'Kowalski', 'Achebe', 'Yilmaz',
  'Fischer', 'Castellanos', 'Ivanova', 'Mehta', 'Sato', 'Brennan', 'Aydın', 'Nguyen', 'Petrov', 'Oyelaran',
  'Silva', 'Kaur', 'Demir', 'Andersen', 'Rossi', 'Zhou', 'Mwangi', 'Laurent', 'Holm', 'Barzani',
];
const VENUES = ['ACL', 'EMNLP', 'NAACL', 'TACL', 'NeurIPS', 'ICLR', 'COLING', 'arXiv'];
const FRAMES = [
  (a: string, b: string) => `${a} for ${b}: an empirical study`,
  (a: string, b: string) => `Revisiting ${a.toLowerCase()} in ${b.toLowerCase()}`,
  (a: string, b: string) => `How reliable is ${a.toLowerCase()} for ${b.toLowerCase()}?`,
  (a: string, b: string) => `${a} under distribution shift in ${b.toLowerCase()}`,
  (a: string, b: string) => `A benchmark for ${a.toLowerCase()} in ${b.toLowerCase()}`,
  (a: string, b: string) => `Scaling ${a.toLowerCase()} to ${b.toLowerCase()}`,
];

export interface PaperSpec {
  dims: Dimension[];
  weights?: Record<DimId, number[]>;
  /** Facet combinations that must never occur (they become the map's holes). */
  holes: Array<Record<DimId, ValueId>>;
  n: number;
  years: [number, number];
  seed: number;
}

function matches(facets: Record<DimId, ValueId>, pattern: Record<DimId, ValueId>) {
  return Object.entries(pattern).every(([d, v]) => facets[d] === v);
}

/** About one paper in ten also states a second value of one dimension (never one that would fill a hole). */
function secondary(r: () => number, spec: PaperSpec, facets: Record<DimId, ValueId>): Partial<Paper> {
  if (r() >= 0.1) return {};
  const withValues = spec.dims.filter((d) => d.values.length > 1);
  if (withValues.length === 0) return {};
  const d = withValues[Math.floor(r() * withValues.length)];
  const options = d.values.filter((v) => v.id !== facets[d.id] && !spec.holes.some((h) => matches({ ...facets, [d.id]: v.id }, h)));
  if (options.length === 0) return {};
  return { alsoFacets: { [d.id]: [options[Math.floor(r() * options.length)].id] } };
}

/** A paper's values of one dimension: the main one first, then any it also states. */
export function paperValues(p: Paper, dim: DimId): ValueId[] {
  const first = p.facets[dim];
  const out = first ? [first] : [];
  for (const v of p.alsoFacets?.[dim] ?? []) if (!out.includes(v)) out.push(v);
  return out;
}

export function generatePapers(spec: PaperSpec): Paper[] {
  const r = rng(spec.seed);
  const [y0, y1] = spec.years;
  const years = Array.from({ length: y1 - y0 + 1 }, (_, i) => y0 + i);
  // Literature grows roughly exponentially: later years carry more papers.
  const yearWeights = years.map((_, i) => Math.pow(1.45, i));
  const papers: Paper[] = [];
  let guard = 0;
  while (papers.length < spec.n && guard < spec.n * 50) {
    guard++;
    const facets: Record<DimId, ValueId> = {};
    for (const d of spec.dims) {
      if (d.values.length === 0) continue;
      facets[d.id] = pick(r, d.values, spec.weights?.[d.id]).id;
    }
    if (spec.holes.some((h) => matches(facets, h))) continue;
    const [a, b] = spec.dims;
    const aLabel = a?.values.find((v) => v.id === facets[a.id])?.label ?? 'Method';
    const bLabel = b?.values.find((v) => v.id === facets[b.id])?.label ?? 'task';
    const year = pick(r, years, yearWeights);
    const first = pick(r, SURNAMES);
    const nAuthors = 1 + Math.floor(r() * 6);
    papers.push({
      id: `p${spec.seed % 997}-${papers.length}`,
      title: pick(r, FRAMES)(aLabel, bLabel),
      authors: nAuthors > 2 ? `${first} et al.` : nAuthors === 2 ? `${first} and ${pick(r, SURNAMES)}` : first,
      year,
      venue: pick(r, VENUES, [3, 3, 2, 1, 2, 2, 1, 4]),
      citations: Math.floor(Math.pow(r(), 2.2) * 40 * (y1 - year + 1)),
      openAccess: r() > 0.32,
      facets,
      ...secondary(r, spec, facets),
      // A few demo papers are placed from their titles, so the "Title only" tag shows in demo mode.
      // Decided by position, not by the random stream, so every other demo value stays as it was.
      ...(papers.length % 40 === 11 ? { titleOnly: true } : {}),
    });
  }
  return papers;
}

export const cellKey = (x: ValueId, y: ValueId) => `${x}|${y}`;

export function countCells(papers: Paper[], xDim: DimId, yDim: DimId) {
  const counts = new Map<string, number>();
  for (const p of papers) {
    for (const x of paperValues(p, xDim)) {
      for (const y of paperValues(p, yDim)) {
        const k = cellKey(x, y);
        counts.set(k, (counts.get(k) ?? 0) + 1);
      }
    }
  }
  return counts;
}

/** P(open | no closing paper found) — the formula from the design doc. */
export function pOpen(c: Confidence) {
  const d = c.coverage * c.extraction;
  return (1 - c.prior) / (1 - c.prior + c.prior * (1 - d));
}

/** Internal number used for ranking and sorting only; the interface shows `gapBand`. A partly open gap counts half. */
export function gapProbability(g: Gap): number | null {
  const m = measuredP(g);
  if (m !== null) return m;
  if (g.pOpenOverride !== undefined) return g.pOpenOverride;
  if (!g.confidence) return null;
  const p = pOpen(g.confidence);
  return g.verdict === 'partial' ? p / 2 : p;
}

const P_FLOOR_CLOSED = 0.01;

/**
 * Measured likelihood (model v2) recomputed from the inputs stored on the gap's confidence; null means show the band.
 * Mirror of measured_p / probability_from_inputs in backend/pipeline/confidence.py; the shared cases are in
 * backend/tests/fixtures/likelihood_cases.json (run `npm run test:likelihood`).
 */
export function likelihoodFromInputs(
  c: Pick<Confidence, 'expected' | 'pi0' | 's' | 'lambda' | 'f' | 'closingPapers'>,
  verdict: string,
): number | null {
  if (c.pi0 === undefined || c.s === undefined || c.f === undefined) return null;
  const p0 = c.pi0 / (c.pi0 + (1 - c.pi0) * Math.exp(-Math.max(c.expected ?? 0, 0)));
  if (verdict === 'open') return p0 / (p0 + (1 - p0) * (1 - c.s));
  if (verdict === 'partial') {
    if (c.lambda === undefined || c.lambda === null) return null;
    return p0 / (p0 + (1 - p0) * Math.max(c.lambda, 1));
  }
  if (verdict === 'closed') {
    const k = c.closingPapers ?? 0;
    if (k < 1) return null;
    const w = p0 * c.f ** k;
    return Math.max(w / (w + (1 - p0)), P_FLOOR_CLOSED);
  }
  return null;
}

export function measuredP(g: Gap): number | null {
  const c = g.confidence;
  if (!c || c.measured !== true || c.model !== 'v2' || c.verdict !== g.verdict) return null;
  return likelihoodFromInputs(c, g.verdict);
}

export const percentOf = (p: number) => Math.floor(p * 100 + 0.5);

/** Mirror of gap_band in backend/pipeline/confidence.py. */
export const LIKELY_EXPECTED = 3;
export function gapBand(g: Gap): GapBand | null {
  if (g.verdict === 'closed') return 'unlikely';
  if (g.verdict === 'partial') return 'uncertain';
  if (g.verdict === 'open') return (g.expected ?? 0) >= LIKELY_EXPECTED ? 'likely' : 'uncertain';
  return null;
}

export const BAND_LABEL: Record<GapBand, string> = {
  likely: 'Likely still open',
  uncertain: 'Uncertain',
  unlikely: 'Probably already studied',
};
export const NO_BAND_LABEL = 'Not checked yet';
export const bandLabel = (g: Gap) => {
  const m = measuredP(g);
  if (m !== null) return `About ${percentOf(m)}% likely still open`;
  const b = gapBand(g);
  return b ? BAND_LABEL[b] : NO_BAND_LABEL;
};
export const CALIBRATION_NOTE = 'The figure will be given as a percentage once it has been calibrated against the evaluation.';

/** What the band rests on, in plain words (mirror of band_basis in confidence.py); null while unchecked. */
export function bandBasis(g: Gap): string | null {
  let found = { closed: 'found a paper on both ideas together', partial: 'found work on one of the two ideas that refers to the other, but none that covers both', open: 'found none that covers both ideas or comes close' }[g.verdict as 'closed' | 'partial' | 'open'];
  if (!found) return null;
  const closing = g.verdict === 'closed' ? g.closingPapers : undefined;
  if (closing) found = closing > 1 ? `found ${closing} papers on both ideas together` : 'found a paper on both ideas together';
  const n = g.confidence?.papersChecked;
  let out = n !== undefined ? `The prior-work check read ${n} papers and ${found}.` : `The prior-work check ${found}.`;
  if (g.expected !== undefined) out += ` By chance alone this combination would be expected to hold about ${g.expected.toFixed(1)} papers.`;
  if (measuredP(g) !== null) return `${out} Calibrated on ${g.confidence?.calibratedOn} gaps from the backtest.`;
  return `${out} ${CALIBRATION_NOTE}`;
}

/**
 * Empty-cell detector used for projects without hand-written gaps: a zero
 * cell scores by how busy its row and column are (the doc's heuristic
 * fallback for the tensor-factorization model).
 */
export function detectEmptyCells(
  papers: Paper[],
  dims: Dimension[],
  implausible: Array<Record<DimId, ValueId>>,
  seed: number,
): Gap[] {
  const [xd, yd] = dims;
  if (!xd || !yd) return [];
  const counts = countCells(papers, xd.id, yd.id);
  const rowSum = new Map<string, number>();
  const colSum = new Map<string, number>();
  for (const x of xd.values) for (const y of yd.values) {
    const c = counts.get(cellKey(x.id, y.id)) ?? 0;
    colSum.set(x.id, (colSum.get(x.id) ?? 0) + c);
    rowSum.set(y.id, (rowSum.get(y.id) ?? 0) + c);
  }
  const maxNeighbour = Math.max(1, ...[...colSum.values()], ...[...rowSum.values()]);
  const r = rng(seed + 7);
  const gaps: Gap[] = [];
  for (const x of xd.values) for (const y of yd.values) {
    if (valueKind(x) !== 'choice' || valueKind(y) !== 'choice') continue; // shown on the map, never a gap
    if ((counts.get(cellKey(x.id, y.id)) ?? 0) > 0) continue;
    if (implausible.some((h) => h[xd.id] === x.id && h[yd.id] === y.id)) continue;
    const density = ((colSum.get(x.id) ?? 0) + (rowSum.get(y.id) ?? 0)) / (2 * maxNeighbour);
    const coverage = 0.74 + r() * 0.18;
    const extraction = 0.82 + r() * 0.12;
    gaps.push({
      id: `g${seed % 997}-${gaps.length + 1}`,
      kind: 'empty-cell',
      title: `${x.label} × ${y.label}`,
      claim: `No paper in the map combines ${x.label.toLowerCase()} with ${y.label.toLowerCase()}.`,
      cell: { [xd.id]: x.id, [yd.id]: y.id },
      verdict: 'unverified',
      confidence: { prior: 0.5, coverage, extraction, papersChecked: 12 + Math.floor(r() * 20) },
      detectorScore: density,
      expected: Math.round((0.6 + density * 4.4) * 10) / 10,
      feasibility: 0.5 + r() * 0.4,
      grounds: [
        `${colSum.get(x.id) ?? 0} papers use ${x.label.toLowerCase()} elsewhere in the map.`,
        `${rowSum.get(y.id) ?? 0} papers cover ${y.label.toLowerCase()} with other ${xd.name.toLowerCase()} values.`,
        `0 papers combine the two.`,
      ],
      warrant: `Both neighbouring areas are active, so the empty combination is unlikely to be an accident of interest.`,
      quotes: [],
      question: `What does ${x.label.toLowerCase()} find when applied to ${y.label.toLowerCase()}, and what has to change for it to work there?`,
      study: {
        data: `An existing ${y.label.toLowerCase()} benchmark from the dense neighbouring cells`,
        method: `Apply ${x.label.toLowerCase()} as published, then adapt it`,
        baseline: `The strongest approach already used for ${y.label.toLowerCase()}`,
        metric: `The metric the ${y.label.toLowerCase()} papers already report`,
      },
      detectedOn: '2026-10-25',
    });
  }
  // The Tribunal checks the top six: the strongest half survive as open.
  gaps.sort((a, b) => b.detectorScore - a.detectorScore);
  gaps.forEach((g, i) => {
    if (i >= 6) {
      g.verdict = 'unverified';
      g.confidence = undefined;
    } else {
      g.verdict = i < 3 ? 'open' : 'partial';
    }
  });
  return gaps;
}

export function slug(text: string) {
  return text
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, '-')
    .replace(/^-|-$/g, '')
    .slice(0, 24) || 'value';
}

/** Ranking used everywhere gaps are listed: strength × P(open) × feasibility. */
export function rankGap(g: Gap) {
  const p = gapProbability(g) ?? 0.2;
  return g.detectorScore * p * (0.5 + g.feasibility / 2);
}
