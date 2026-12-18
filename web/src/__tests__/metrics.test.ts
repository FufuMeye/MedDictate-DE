import { describe, expect, it } from 'vitest';
import {
  computeWer,
  evaluateClip,
  summarizeEngineBenchmark,
  type EvalPrompt,
} from '../benchmark/metrics';

describe('Clinical benchmark metrics & Phase-2 Gate decision', () => {
  const sampleShort: EvalPrompt = {
    id: 'short-03',
    category: 'short',
    specialty: 'Medikation',
    targetDurationSec: '3-5',
    text: 'Metoprolol 47,5 mg 1-0-1 sowie Ramipril 5 mg 1-0-0.',
    medTerms: ['Metoprolol', 'Ramipril'],
    dosages: ['47,5 mg', '1-0-1', '5 mg', '1-0-0'],
  };

  const sampleSilence: EvalPrompt = {
    id: 'silence-01',
    category: 'silence',
    specialty: 'Stille',
    targetDurationSec: '4',
    text: '',
    medTerms: [],
    dosages: [],
  };

  it('computes exact 0 WER and 100% Med-Term/Dosage recall on clean match', () => {
    expect(computeWer(sampleShort.text, sampleShort.text)).toBe(0);
    const clip = evaluateClip({
      prompt: sampleShort,
      rawHypothesis: sampleShort.text,
      formattedHypothesis: sampleShort.text,
      audioDurationMs: 4000,
      inferenceMs: 900,
      peakMemoryMb: 320,
    });
    expect(clip.wer).toBe(0);
    expect(clip.medTermsHit).toBe(2);
    expect(clip.dosagesHit).toBe(4);
  });

  it('recommends PATH_A_READY when all clinical gate thresholds pass', () => {
    const c1 = evaluateClip({
      prompt: sampleShort,
      rawHypothesis: sampleShort.text,
      formattedHypothesis: sampleShort.text,
      audioDurationMs: 4000,
      inferenceMs: 800,
      peakMemoryMb: 420,
    });
    const c2 = evaluateClip({
      prompt: sampleSilence,
      rawHypothesis: '',
      formattedHypothesis: '',
      audioDurationMs: 4000,
      inferenceMs: 2,
      peakMemoryMb: 420,
    });

    const summary = summarizeEngineBenchmark({
      engineId: 'nemo-fastconformer-de-115m',
      engineLabel: 'FastConformer 115M',
      resolvedModelId: 'local',
      loadTimeMs: 1200,
      threadsUsed: 4,
      clips: [c1, c2],
    });
    expect(summary.gateVerdict).toBe('PATH_A_READY');
    expect(summary.medTermRecallPct).toBe(100);
    expect(summary.silenceHallucinationRatePct).toBe(0);
  });

  it('recommends PATH_B_FINETUNE when medical terms are missed despite fast CPU speed', () => {
    const c1 = evaluateClip({
      prompt: sampleShort,
      rawHypothesis: 'Metroprolol 47,5 mg 1-0-1 sowie Ramil 5 mg 1-0-0.',
      formattedHypothesis: 'Metroprolol 47,5 mg 1-0-1 sowie Ramil 5 mg 1-0-0.',
      audioDurationMs: 4000,
      inferenceMs: 900,
      peakMemoryMb: 300,
    });

    const summary = summarizeEngineBenchmark({
      engineId: 'primeline-whisper-tiny-de',
      engineLabel: 'Whisper-Tiny DE',
      resolvedModelId: 'local',
      loadTimeMs: 600,
      threadsUsed: 4,
      clips: [c1],
    });
    expect(summary.gateVerdict).toBe('PATH_B_FINETUNE');
    expect(summary.topMissedMedTerms.map((t) => t.term)).toContain('Metoprolol');
  });

  it('flags REJECTED_RESOURCE_OR_ERROR when peak RAM exceeds 8GB clinic PC limit', () => {
    const c1 = evaluateClip({
      prompt: sampleShort,
      rawHypothesis: sampleShort.text,
      formattedHypothesis: sampleShort.text,
      audioDurationMs: 4000,
      inferenceMs: 900,
      peakMemoryMb: 2100,
    });

    const summary = summarizeEngineBenchmark({
      engineId: 'mediform-parakeet-medical-de',
      engineLabel: 'Parakeet 627M',
      resolvedModelId: 'local',
      loadTimeMs: 8000,
      threadsUsed: 4,
      clips: [c1],
    });
    expect(summary.gateVerdict).toBe('REJECTED_RESOURCE_OR_ERROR');
  });

  it('tracks clinical negation preservation and LASA drug swap detections', () => {
    const lasaNegPrompt: EvalPrompt = {
      id: 'bench-lasa-neg',
      suite: 'medasr-bench-de',
      category: 'short',
      benchCategory: 'lasa_drugs',
      specialty: 'Infektiologie',
      targetDurationSec: '5',
      text: 'Umstellung auf Cefotaxim, kein Perikarderguss.',
      medTerms: ['Cefotaxim', 'Perikarderguss'],
      dosages: [],
      negations: ['kein Perikarderguss'],
      lasaConfusers: ['Cefuroxim', 'Ceftriaxon'],
    };

    const badClip = evaluateClip({
      prompt: lasaNegPrompt,
      rawHypothesis: 'Umstellung auf Cefuroxim, Perikarderguss.',
      formattedHypothesis: 'Umstellung auf Cefuroxim, Perikarderguss.',
      audioDurationMs: 4000,
      inferenceMs: 300,
    });
    expect(badClip.negationsHit).toBe(0);
    expect(badClip.lasaSwapsDetected).toEqual(['Cefuroxim']);

    const goodClip = evaluateClip({
      prompt: lasaNegPrompt,
      rawHypothesis: 'Umstellung auf Cefotaxim, kein Perikarderguss.',
      formattedHypothesis: 'Umstellung auf Cefotaxim, kein Perikarderguss.',
      audioDurationMs: 4000,
      inferenceMs: 300,
    });
    expect(goodClip.negationsHit).toBe(1);
    expect(goodClip.lasaSwapsDetected).toEqual([]);
  });
});
