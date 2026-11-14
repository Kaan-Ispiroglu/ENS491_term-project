// Clickable questions: the scoping conversation, the assistant's clarifying
// questions and map refinements all use these shapes (docs/API.md, "Questions").

import type { Dimension, Goal } from './types';

export interface QuestionOption {
  id: string;
  label: string;
  /** One line under the label. */
  detail?: string;
  /** What the option rests on, counted from real papers, e.g. "27 of 30 papers". */
  evidence?: string;
}

export interface Question {
  /** Stable within a conversation, e.g. "scope", "goal", "window", "dims", "exclude". */
  id: string;
  kind: 'single' | 'multi';
  prompt: string;
  /** One sentence of context shown under the prompt. */
  why?: string;
  options: QuestionOption[];
  /** Offers "Something else…" with a text field. */
  allowOther: boolean;
  allowSkip: boolean;
  preselected?: string[];
  /** Small papers-per-year chart shown with the question. */
  chart?: { kind: 'years'; counts: Record<string, number> };
}

export interface Answer {
  selected: string[];
  other?: string;
  skipped?: boolean;
}

export interface ScopeSummary {
  topic: string;
  goal: Goal;
  window: [number, number];
  dims: Dimension[];
  /** Kinds of papers to leave out, in plain words. */
  exclude: string[];
  /** Rough size of the map, from the sample search. */
  estimatedPapers: number;
  /** Share of sampled abstracts that state a value on each dimension (0–1). */
  dimFill: Record<string, number>;
  /** Plain warnings, e.g. "Few papers: the map will be thin." */
  notes: string[];
}

export interface Conversation {
  projectId: string;
  /** Questions asked so far, in order; the last one is the open question unless `next` is null. */
  questions: Question[];
  answers: Record<string, Answer>;
  /** Id of the question waiting for an answer, or null when the summary is ready. */
  next: string | null;
  summary?: ScopeSummary;
  sample: { size: number; years: Record<string, number> };
}

/** The answer read back as a sentence, for history and the assistant. */
export function answerText(q: Question, a: Answer): string {
  if (a.skipped) return 'Skip';
  const labels = a.selected.map((id) => q.options.find((o) => o.id === id)?.label ?? id);
  if (a.other?.trim()) labels.push(a.other.trim());
  return labels.join(', ');
}
