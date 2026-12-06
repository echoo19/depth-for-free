import raw from './data.json';

export interface Interval {
  /** model minus control, percentage points */
  diff: number;
  lo: number;
  hi: number;
  /** interval level, percent */
  level: number;
  /** set when the comparison is against one run of the control, not its mean over seeds */
  pair: string | null;
}

export interface Training {
  /** millions of training tokens seen */
  tokens: number[];
  loss: number[];
  gate: { mean: number[]; p25: number[]; p75: number[]; final: number; cap: number } | null;
}

export interface Snippet {
  tokens: string[];
  gate: number[] | null;
  route: number[] | null;
}

export interface Trace {
  gateMean: number | null;
  routeMean: number | null;
  nTokens: number;
  snippets: Snippet[];
}

export interface Model {
  id: string;
  name: string;
  short: string;
  tag: string | null;
  flags: { loop: boolean; gate: boolean; dca: boolean; lora: boolean };
  /** pooled agent loop score, percent, mean over seeds */
  score: number;
  seeds: number[];
  grid: Record<'humaneval' | 'mbpp', { single: number; agent: number }>;
  vsControl: Interval | null;
  /** generated tokens per second */
  speed: number;
  layerPasses: number;
  params: number;
  perplexity: number;
  hub: string | null;
  training: Training | null;
  passes: { passes: number; score: number; trained: boolean }[] | null;
  trace: Trace | null;
}

export interface Data {
  generated_from: string;
  base: string;
  tasks: number;
  blocks: Record<'prelude' | 'middle' | 'coda', [number, number]>;
  noise: { lo: number; hi: number; level: number };
  control: string;
  models: Model[];
}

export const data = raw as unknown as Data;
export const byId = (id: string): Model | undefined => data.models.find((m) => m.id === id);
export const control = byId(data.control)!;
export const baseline = byId('A')!;
/** Leaderboard order: highest pooled agent loop score first. */
export const ranked = [...data.models].sort((a, b) => b.score - a.score);
