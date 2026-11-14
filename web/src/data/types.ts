// Shapes mirror the API in the design doc (projects, schemas, papers, gaps,
// verdicts, dossiers). The demo store in ./store.ts implements them locally.

export type DimId = string;
export type ValueId = string;

/** What a dimension value is: a thing a study can set out to do, a group of several or other cases, or the lack of something. */
export type ValueKind = 'choice' | 'catchall' | 'absence';

export interface DimValue {
  id: ValueId;
  label: string;
  /** Only choice values can be part of an unstudied combination. Missing means the label rule decides (`valueKind`). */
  kind?: ValueKind;
}

export interface Dimension {
  id: DimId;
  name: string;
  values: DimValue[];
}

export interface Paper {
  id: string;
  title: string;
  authors: string;
  year: number;
  venue: string;
  citations: number;
  openAccess: boolean;
  facets: Record<DimId, ValueId>;
  /** Further values of a dimension the paper also states; the main one is in `facets`. */
  alsoFacets?: Record<DimId, ValueId[]>;
  /** No abstract was available: the paper is placed from its title alone. */
  titleOnly?: boolean;
}

export type GapKind = 'empty-cell' | 'bridge' | 'contradiction' | 'persistent';
export type Verdict = 'open' | 'partial' | 'closed' | 'unverified';

export interface Quote {
  text: string;
  paper: string;
  authors: string;
  year: number;
  section: string;
  span: [number, number];
}

export interface PriorWork {
  paper: string;
  authors: string;
  year: number;
  why: string;
}

export interface Confidence {
  /** Prior chance this kind of candidate is already filled. */
  prior: number;
  /** Upper bound on search coverage. */
  coverage: number;
  /** Extraction recall measured on the gold set. */
  extraction: number;
  papersChecked: number;
  /** False while the extraction figure is an assumed default, not yet measured on a gold set. */
  extractionMeasured?: boolean;
  /** Present only when the likelihood rests on measured parameters; the web recomputes it from these inputs. */
  model?: 'v2';
  /** Papers the combination would hold by chance. */
  expected?: number;
  /** Share of empty combinations that are truly unstudied. */
  pi0?: number;
  /** Detection rate of the prior-work check. */
  s?: number;
  /** Likelihood ratio for a partly open verdict; null while not measured. */
  lambda?: number | null;
  /** Chance a confirmed closing paper is wrong. */
  f?: number;
  closingPapers?: number;
  /** Backtest gaps the parameters were fitted on. */
  calibratedOn?: number;
  /** Verdict the figure was computed for; the percentage is shown only while it still matches. */
  verdict?: Verdict;
  /** The probability as computed by the backend; measuredP must agree with it. */
  p?: number;
  measured?: boolean;
}

export interface StudySketch {
  data: string;
  method: string;
  baseline: string;
  metric: string;
}

export type GapBand = 'likely' | 'uncertain' | 'unlikely';

export interface Gap {
  id: string;
  kind: GapKind;
  title: string;
  claim: string;
  /** Map coordinates for empty cells; partial for other kinds. */
  cell?: Record<DimId, ValueId>;
  verdict: Verdict;
  confidence?: Confidence;
  /** Set when a closing paper overrides the formula. */
  pOpenOverride?: number;
  /** Papers the combination would hold by chance (unstudied combinations only); missing counts as 0. */
  expected?: number;
  detectorScore: number;
  feasibility: number;
  grounds: string[];
  warrant: string;
  quotes: Quote[];
  rebuttal?: PriorWork;
  closedBy?: PriorWork;
  /** Papers that passed the check on both values and close the gap (verdict closed only). */
  closingPapers?: number;
  question: string;
  study: StudySketch;
  detectedOn: string;
  /** Flagged as implausible by the plausibility check: kept, not checked against prior work, restorable. */
  setAside?: 'implausible';
}

export type Goal = 'thesis' | 'grant' | 'related-work';
export type ProjectStatus = 'scoping' | 'building' | 'ready';

export interface WatchEvent {
  gapId: string;
  date: string;
  kind: 'closed' | 'strengthened' | 'weakened' | 'new-evidence';
  text: string;
}

export interface Project {
  id: string;
  topic: string;
  goal: Goal;
  window: [number, number];
  status: ProjectStatus;
  dims: Dimension[];
  papers: Paper[];
  gaps: Gap[];
  implausible: Array<Record<DimId, ValueId>>;
  createdOn: string;
  builtOn?: string;
  /** Upper bound on the share of the field found; see coverageEstimated. */
  coverage: number;
  /** False when the coverage could not be estimated (coverage is then only a low working value). */
  coverageEstimated?: boolean;
  sinceLastVisit: string[];
  events: WatchEvent[];
  seed: number;
  demo: boolean;
  /** API mode: known before the full project (papers, gaps) has been fetched. */
  paperCount?: number;
}
