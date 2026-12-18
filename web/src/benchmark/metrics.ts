/**
 * Clinical ASR evaluation metrics for the Phase 2 Decision Gate:
 * - Standard WER & CER (German-aware normalization)
 * - Medical-Term Recall (exact clinical term hit rate)
 * - Dosage & Numeric Accuracy (mg, µg, 1-0-1, 135/85, etc.)
 * - Silence Hallucination Rate
 * - Automated Gate Recommendation (Path A: Production Ready vs. Path B: Targeted Finetuning)
 */

export type BenchCategory =
  | 'lasa_drugs'
  | 'dosages'
  | 'vitals_labs'
  | 'negations'
  | 'long_reports'
  | 'silence_noise';

export interface EvalPrompt {
  id: string;
  suite?: 'quick-set' | 'medasr-bench-de';
  category: 'short' | 'long' | 'silence';
  benchCategory?: BenchCategory;
  specialty: string;
  targetDurationSec: string;
  text: string;
  medTerms: string[];
  dosages: string[];
  /** Critical clinical negations that MUST NOT be dropped ("kein Perikarderguss", "Ausschluss") */
  negations?: string[];
  /** Look-Alike / Sound-Alike confuser drugs that MUST NOT replace the spoken drug */
  lasaConfusers?: string[];
}

export interface ClipEvaluation {
  promptId: string;
  category: EvalPrompt['category'];
  referenceText: string;
  rawHypothesis: string;
  formattedHypothesis: string;
  audioDurationMs: number;
  inferenceMs: number;
  rtf: number;
  wer: number;
  cer: number;
  medTermsTotal: number;
  medTermsHit: number;
  missedMedTerms: string[];
  dosagesTotal: number;
  dosagesHit: number;
  missedDosages: string[];
  negationsTotal: number;
  negationsHit: number;
  missedNegations: string[];
  lasaConfusersChecked: number;
  lasaSwapsDetected: string[];
  hallucinatedOnSilence: boolean;
  peakMemoryMb?: number;
}

export interface EngineBenchmarkSummary {
  engineId: string;
  engineLabel: string;
  resolvedModelId: string;
  loadTimeMs: number;
  threadsUsed: number;
  clipsEvaluated: number;
  overallWerPct: number;
  overallCerPct: number;
  medTermRecallPct: number;
  dosageAccuracyPct: number;
  negationPreservationPct: number | null;
  lasaSwapCount: number;
  lasaSwapRatePct: number | null;
  silenceHallucinationRatePct: number;
  avgShortLatencyMs: number | null;
  avgShortRtf: number | null;
  avgLongLatencyMs: number | null;
  avgLongRtf: number | null;
  peakMemoryMb: number | null;
  topMissedMedTerms: Array<{ term: string; count: number }>;
  gateVerdict: 'PATH_A_READY' | 'PATH_B_FINETUNE' | 'REJECTED_RESOURCE_OR_ERROR';
  gateReason: string;
  clips: ClipEvaluation[];
}

export function normalizeGermanForWer(text: string): string {
  return text
    .toLowerCase()
    .replace(/[^\p{L}\p{N}\s/-]/gu, ' ')
    .replace(/\s+/g, ' ')
    .trim();
}

export function levenshteinDistance<T>(a: readonly T[], b: readonly T[]): number {
  const m = a.length;
  const n = b.length;
  if (m === 0) return n;
  if (n === 0) return m;

  let prev = new Int32Array(n + 1);
  let curr = new Int32Array(n + 1);
  for (let j = 0; j <= n; j++) prev[j] = j;

  for (let i = 1; i <= m; i++) {
    curr[0] = i;
    const ai = a[i - 1];
    for (let j = 1; j <= n; j++) {
      const cost = ai === b[j - 1] ? 0 : 1;
      const del = prev[j] + 1;
      const ins = curr[j - 1] + 1;
      const sub = prev[j - 1] + cost;
      curr[j] = Math.min(del, ins, sub);
    }
    const tmp = prev;
    prev = curr;
    curr = tmp;
  }
  return prev[n];
}

export function computeWer(reference: string, hypothesis: string): number {
  const refWords = normalizeGermanForWer(reference).split(' ').filter(Boolean);
  const hypWords = normalizeGermanForWer(hypothesis).split(' ').filter(Boolean);
  if (refWords.length === 0) {
    return hypWords.length === 0 ? 0 : 1;
  }
  return levenshteinDistance(refWords, hypWords) / refWords.length;
}

export function computeCer(reference: string, hypothesis: string): number {
  const refChars = Array.from(normalizeGermanForWer(reference).replace(/\s+/g, ''));
  const hypChars = Array.from(normalizeGermanForWer(hypothesis).replace(/\s+/g, ''));
  if (refChars.length === 0) {
    return hypChars.length === 0 ? 0 : 1;
  }
  return levenshteinDistance(refChars, hypChars) / refChars.length;
}

function normalizeTokenForLookup(str: string): string {
  return str
    .toLowerCase()
    .replace(/\s+/g, ' ')
    .replace(/\s*\/\s*/g, '/')
    .replace(/\s*-\s*/g, '-')
    .trim();
}

export function evaluateClip(params: {
  prompt: EvalPrompt;
  rawHypothesis: string;
  formattedHypothesis: string;
  audioDurationMs: number;
  inferenceMs: number;
  peakMemoryMb?: number;
}): ClipEvaluation {
  const { prompt, rawHypothesis, formattedHypothesis, audioDurationMs, inferenceMs, peakMemoryMb } = params;
  const rtf = audioDurationMs > 0 ? inferenceMs / audioDurationMs : 0;

  if (prompt.category === 'silence') {
    const cleaned = normalizeGermanForWer(formattedHypothesis);
    return {
      promptId: prompt.id,
      category: 'silence',
      referenceText: '',
      rawHypothesis,
      formattedHypothesis,
      audioDurationMs,
      inferenceMs,
      rtf: Number(rtf.toFixed(3)),
      wer: cleaned.length === 0 ? 0 : 1,
      cer: cleaned.length === 0 ? 0 : 1,
      medTermsTotal: 0,
      medTermsHit: 0,
      missedMedTerms: [],
      dosagesTotal: 0,
      dosagesHit: 0,
      missedDosages: [],
      negationsTotal: 0,
      negationsHit: 0,
      missedNegations: [],
      lasaConfusersChecked: 0,
      lasaSwapsDetected: [],
      hallucinatedOnSilence: cleaned.length > 0,
      peakMemoryMb,
    };
  }

  const wer = computeWer(prompt.text, formattedHypothesis);
  const cer = computeCer(prompt.text, formattedHypothesis);

  const normHyp = normalizeTokenForLookup(formattedHypothesis);
  const missedMedTerms: string[] = [];
  let medTermsHit = 0;

  for (const term of prompt.medTerms) {
    const needle = normalizeTokenForLookup(term);
    if (normHyp.includes(needle)) {
      medTermsHit += 1;
    } else {
      missedMedTerms.push(term);
    }
  }

  const missedDosages: string[] = [];
  let dosagesHit = 0;
  for (const dose of prompt.dosages) {
    const needle = normalizeTokenForLookup(dose);
    // Allow minor decimal dot/comma or spacing equivalence (e.g. "48%" vs "48 %")
    const compactHyp = normHyp.replace(/\s+/g, '').replace(/\./g, ',');
    const compactNeedle = needle.replace(/\s+/g, '').replace(/\./g, ',');
    if (normHyp.includes(needle) || compactHyp.includes(compactNeedle)) {
      dosagesHit += 1;
    } else {
      missedDosages.push(dose);
    }
  }

  const promptNegations = prompt.negations ?? [];
  const missedNegations: string[] = [];
  let negationsHit = 0;
  for (const neg of promptNegations) {
    const needle = normalizeTokenForLookup(neg);
    // Check either the full negation phrase ("kein perikarderguss") or that the negation cue
    // word ("kein"/"keine"/"ohne"/"ausschluss"/"verneint"/"ausgeschlossen"/"unauffällig") survives
    const cueWord = needle.split(' ')[0];
    if (normHyp.includes(needle) || (cueWord.length >= 4 && new RegExp(`\\b${cueWord}`, 'i').test(normHyp))) {
      negationsHit += 1;
    } else {
      missedNegations.push(neg);
    }
  }

  const promptLasa = prompt.lasaConfusers ?? [];
  const lasaSwapsDetected: string[] = [];
  for (const confuser of promptLasa) {
    const needle = normalizeTokenForLookup(confuser);
    if (needle && normHyp.includes(needle) && !normalizeTokenForLookup(prompt.text).includes(needle)) {
      lasaSwapsDetected.push(confuser);
    }
  }

  return {
    promptId: prompt.id,
    category: prompt.category,
    referenceText: prompt.text,
    rawHypothesis,
    formattedHypothesis,
    audioDurationMs,
    inferenceMs,
    rtf: Number(rtf.toFixed(3)),
    wer: Number(wer.toFixed(4)),
    cer: Number(cer.toFixed(4)),
    medTermsTotal: prompt.medTerms.length,
    medTermsHit,
    missedMedTerms,
    dosagesTotal: prompt.dosages.length,
    dosagesHit,
    missedDosages,
    negationsTotal: promptNegations.length,
    negationsHit,
    missedNegations,
    lasaConfusersChecked: promptLasa.length,
    lasaSwapsDetected,
    hallucinatedOnSilence: false,
    peakMemoryMb,
  };
}

export function summarizeEngineBenchmark(params: {
  engineId: string;
  engineLabel: string;
  resolvedModelId: string;
  loadTimeMs: number;
  threadsUsed: number;
  clips: ClipEvaluation[];
}): EngineBenchmarkSummary {
  const { engineId, engineLabel, resolvedModelId, loadTimeMs, threadsUsed, clips } = params;

  const speechClips = clips.filter((c) => c.category !== 'silence');
  const shortClips = clips.filter((c) => c.category === 'short');
  const longClips = clips.filter((c) => c.category === 'long');
  const silenceClips = clips.filter((c) => c.category === 'silence');

  // Word-weighted WER across speech clips
  let totalRefWords = 0;
  let totalWordErrors = 0;
  let totalRefChars = 0;
  let totalCharErrors = 0;
  let medTotal = 0;
  let medHit = 0;
  let doseTotal = 0;
  let doseHit = 0;
  let negTotal = 0;
  let negHit = 0;
  let lasaChecked = 0;
  let lasaSwapCount = 0;
  const missedCounter = new Map<string, number>();

  for (const c of speechClips) {
    const refWords = normalizeGermanForWer(c.referenceText).split(' ').filter(Boolean);
    const hypWords = normalizeGermanForWer(c.formattedHypothesis).split(' ').filter(Boolean);
    totalRefWords += refWords.length;
    totalWordErrors += levenshteinDistance(refWords, hypWords);

    const refChars = Array.from(normalizeGermanForWer(c.referenceText).replace(/\s+/g, ''));
    const hypChars = Array.from(normalizeGermanForWer(c.formattedHypothesis).replace(/\s+/g, ''));
    totalRefChars += refChars.length;
    totalCharErrors += levenshteinDistance(refChars, hypChars);

    medTotal += c.medTermsTotal;
    medHit += c.medTermsHit;
    doseTotal += c.dosagesTotal;
    doseHit += c.dosagesHit;
    negTotal += c.negationsTotal;
    negHit += c.negationsHit;
    lasaChecked += c.lasaConfusersChecked;
    lasaSwapCount += c.lasaSwapsDetected.length;
    for (const term of c.missedMedTerms) {
      missedCounter.set(term, (missedCounter.get(term) ?? 0) + 1);
    }
  }

  const overallWerPct = totalRefWords > 0 ? round1((totalWordErrors / totalRefWords) * 100) : 0;
  const overallCerPct = totalRefChars > 0 ? round1((totalCharErrors / totalRefChars) * 100) : 0;
  const medTermRecallPct = medTotal > 0 ? round1((medHit / medTotal) * 100) : 100;
  const dosageAccuracyPct = doseTotal > 0 ? round1((doseHit / doseTotal) * 100) : 100;
  const negationPreservationPct = negTotal > 0 ? round1((negHit / negTotal) * 100) : null;
  const lasaSwapRatePct = lasaChecked > 0 ? round1((lasaSwapCount / lasaChecked) * 100) : null;

  const hallucCount = silenceClips.filter((c) => c.hallucinatedOnSilence).length;
  const silenceHallucinationRatePct =
    silenceClips.length > 0 ? round1((hallucCount / silenceClips.length) * 100) : 0;

  const avgShortLatencyMs =
    shortClips.length > 0
      ? Math.round(shortClips.reduce((s, c) => s + c.inferenceMs, 0) / shortClips.length)
      : null;
  const avgShortRtf =
    shortClips.length > 0
      ? Number((shortClips.reduce((s, c) => s + c.rtf, 0) / shortClips.length).toFixed(3))
      : null;
  const avgLongLatencyMs =
    longClips.length > 0
      ? Math.round(longClips.reduce((s, c) => s + c.inferenceMs, 0) / longClips.length)
      : null;
  const avgLongRtf =
    longClips.length > 0
      ? Number((longClips.reduce((s, c) => s + c.rtf, 0) / longClips.length).toFixed(3))
      : null;

  const memSamples = clips.map((c) => c.peakMemoryMb).filter((m): m is number => typeof m === 'number');
  const peakMemoryMb = memSamples.length > 0 ? Math.max(...memSamples) : null;

  const topMissedMedTerms = Array.from(missedCounter.entries())
    .sort((a, b) => b[1] - a[1])
    .slice(0, 15)
    .map(([term, count]) => ({ term, count }));

  // Phase 2 Decision Gate logic
  let gateVerdict: EngineBenchmarkSummary['gateVerdict'] = 'PATH_B_FINETUNE';
  let gateReason = '';

  const longRtfTooSlow = avgLongRtf !== null && avgLongRtf > 0.85;
  const ramTooHigh = peakMemoryMb !== null && peakMemoryMb > 1800;

  if (longRtfTooSlow || ramTooHigh) {
    gateVerdict = 'REJECTED_RESOURCE_OR_ERROR';
    gateReason = ramTooHigh
      ? `Peak-RAM (${peakMemoryMb} MB) überschreitet das Limit für 8-GB-Klinikrechner.`
      : `CPU-Geschwindigkeit zu langsam (Lang-RTF ${avgLongRtf} > 0,85).`;
  } else if (
    overallWerPct <= 10.0 &&
    medTermRecallPct >= 90.0 &&
    dosageAccuracyPct >= 95.0 &&
    silenceHallucinationRatePct === 0
  ) {
    gateVerdict = 'PATH_A_READY';
    gateReason =
      'Zielwerte erreicht (WER ≤ 10 %, Med-Recall ≥ 90 %, Dosierung ≥ 95 %, 0 % Stille-Halluzination) → Pfad A: Sofort produktiv ohne eigenes Finetuning!';
  } else {
    gateVerdict = 'PATH_B_FINETUNE';
    const gaps: string[] = [];
    if (overallWerPct > 10.0) gaps.push(`WER ${overallWerPct} % > 10 %`);
    if (medTermRecallPct < 90.0) gaps.push(`Med-Recall ${medTermRecallPct} % < 90 %`);
    if (dosageAccuracyPct < 95.0) gaps.push(`Dosierung ${dosageAccuracyPct} % < 95 %`);
    if (silenceHallucinationRatePct > 0) gaps.push(`Stille-Halluzination ${silenceHallucinationRatePct} %`);
    gateReason = `Ressourcen passen, aber medizinische Genauigkeit hat Lücken (${gaps.join(', ')}) → Pfad B: Gezieltes Colab-Finetuning für diesen Kandidaten.`;
  }

  return {
    engineId,
    engineLabel,
    resolvedModelId,
    loadTimeMs,
    threadsUsed,
    clipsEvaluated: clips.length,
    overallWerPct,
    overallCerPct,
    medTermRecallPct,
    dosageAccuracyPct,
    negationPreservationPct,
    lasaSwapCount,
    lasaSwapRatePct,
    silenceHallucinationRatePct,
    avgShortLatencyMs,
    avgShortRtf,
    avgLongLatencyMs,
    avgLongRtf,
    peakMemoryMb,
    topMissedMedTerms,
    gateVerdict,
    gateReason,
    clips,
  };
}

function round1(val: number): number {
  return Math.round(val * 10) / 10;
}
