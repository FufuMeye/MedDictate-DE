import rawQuickPrompts from '../../../eval/real_eval_prompts_de.json';
import rawMedAsrBenchPrompts from '../../../eval/medasr_bench_de_prompts.json';
import type { BenchCategory, EvalPrompt } from './metrics';

export interface RecordedEvalClip {
  promptId: string;
  samples: Float32Array;
  durationMs: number;
  recordedAt: string;
}

export const REAL_EVAL_PROMPTS: EvalPrompt[] = (rawQuickPrompts.prompts as EvalPrompt[]).map((p) => ({
  ...p,
  suite: 'quick-set',
}));

export const MEDASR_BENCH_DE_PROMPTS: EvalPrompt[] = (
  rawMedAsrBenchPrompts.prompts as EvalPrompt[]
).map((p) => ({
  ...p,
  suite: 'medasr-bench-de',
}));

export const ALL_EVAL_PROMPTS: EvalPrompt[] = [...MEDASR_BENCH_DE_PROMPTS, ...REAL_EVAL_PROMPTS];

export const BENCH_CATEGORY_LABELS: Record<BenchCategory, string> = {
  lasa_drugs: 'LASA-Arzneistoffe',
  dosages: 'Dosierungen',
  vitals_labs: 'Vitalwerte & Labor',
  negations: 'Kritische Negationen',
  long_reports: 'Lange Arztbriefe',
  silence_noise: 'Stille & Störgeräusche',
};
