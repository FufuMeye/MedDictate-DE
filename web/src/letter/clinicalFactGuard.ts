import drugData from '../../../ml/lexicon/arzneistoffe_de_v2.json';

/**
 * Deterministic Clinical Fact-Integrity Guard (< 2 ms, 100 % client-side).
 *
 * Audits any assembled or SLM-generated Arztbrief against the raw clinical inputs
 * (dictation + slot notes + Befundomat + vitals) to catch:
 *   1. Unsupported / hallucinated numbers, dosages, or vital values (critical)
 *   2. Dropped numbers / dosages from the input (warning)
 *   3. Dropped German clinical negations ("kein", "ohne", "Ausschluss", ...) (critical)
 *   4. Invented / LASA-swapped or dropped IMPP-651 active drug substances (critical/warning)
 */

export interface FactGuardReport {
  status: 'ok' | 'warning' | 'critical';
  checkedNumbers: number;
  checkedNegations: number;
  checkedDrugs: number;
  unsupportedNumbers: string[];
  droppedNumbers: string[];
  droppedNegations: string[];
  unsupportedDrugs: string[];
  droppedDrugs: string[];
  lateralizationFlips: string[];
  unsupportedOrgans: string[];
  inventedEntities: string[];
  expansionOverflow: boolean;
}

const CLINICAL_NUMBER_RE =
  /\b\d+(?:[.,]\d+)?(?:\s*\/\s*\d+(?:[.,]\d+)?|\s*-\s*\d+\s*-\s*\d+(?:\s*-\s*\d+)?)?(?:\s*(?:mg\/dl|mmol\/l|g\/dl|U\/l|mg|µg|ug|mcg|ml|l|mmHg|\/min|°C|%|IE|IU|J\.|Jahre))?/gi;

const NEGATION_CUE_RE =
  /\b(kein(?:e|en|er|es|em)?|ohne|nicht|nie|niemals|verneint|ausschluss|ausgeschlossen|unauffällig|negativ)\b/gi;

function buildImppDrugLookup(): Map<string, string> {
  const map = new Map<string, string>();
  const data = drugData as {
    primary_substances?: string[];
    additional_representatives?: string[];
    combinations?: string[];
  };
  const all = [
    ...(data.primary_substances ?? []),
    ...(data.additional_representatives ?? []),
    ...(data.combinations ?? []),
  ];
  for (const raw of all) {
    for (const part of raw.split(/[+/()]+/)) {
      const clean = part.trim();
      if (clean.length >= 6 && /^[A-Za-zÄÖÜäöüß-]+$/.test(clean)) {
        map.set(clean.toLowerCase(), clean);
      }
    }
  }
  return map;
}

const IMPP_DRUG_LOOKUP = buildImppDrugLookup();

function normalizeNumericCore(token: string): string {
  // Extract just the numeric/ratio/schedule pattern normalized to comma decimals
  const m = token.match(/\d+(?:[.,]\d+)?(?:\s*\/\s*\d+(?:[.,]\d+)?|\s*-\s*\d+\s*-\s*\d+(?:\s*-\s*\d+)?)?/);
  if (!m) return '';
  return m[0].replace(/\s+/g, '').replace(/\./g, ',');
}

function extractNumericTokens(text: string): Map<string, string> {
  const out = new Map<string, string>();
  if (!text) return out;
  CLINICAL_NUMBER_RE.lastIndex = 0;
  let m: RegExpExecArray | null;
  while ((m = CLINICAL_NUMBER_RE.exec(text)) !== null) {
    const raw = m[0].trim();
    const core = normalizeNumericCore(raw);
    if (!core) continue;
    // Ignore isolated single-digit list numbering ("1", "2") unless paired with unit/schedule/ratio
    if (/^\d$/.test(core) && raw === core) continue;
    if (!out.has(core)) {
      out.set(core, raw);
    }
  }
  return out;
}

function normalizeNegationStem(cue: string): string {
  const low = cue.toLowerCase();
  if (low.startsWith('kein')) return 'kein';
  if (low.startsWith('ausschl') || low.startsWith('ausgeschl')) return 'ausschluss';
  return low;
}

function extractNegationCounts(text: string): Map<string, { count: number; sample: string }> {
  const out = new Map<string, { count: number; sample: string }>();
  if (!text) return out;
  NEGATION_CUE_RE.lastIndex = 0;
  let m: RegExpExecArray | null;
  while ((m = NEGATION_CUE_RE.exec(text)) !== null) {
    const raw = m[1];
    const stem = normalizeNegationStem(raw);
    const cur = out.get(stem);
    if (cur) {
      cur.count += 1;
    } else {
      out.set(stem, { count: 1, sample: raw });
    }
  }
  return out;
}

function extractImppDrugs(text: string): Map<string, string> {
  const out = new Map<string, string>();
  if (!text) return out;
  const words = text.match(/[A-Za-zÄÖÜäöüß-]{6,}/g) ?? [];
  for (const w of words) {
    const low = w.toLowerCase();
    const canonical = IMPP_DRUG_LOOKUP.get(low);
    if (canonical) {
      out.set(low, canonical);
    }
  }
  return out;
}

export function auditLetterFacts(sourceText: string, generatedText: string): FactGuardReport {
  const srcNums = extractNumericTokens(sourceText);
  const genNums = extractNumericTokens(generatedText);

  const unsupportedNumbers: string[] = [];
  for (const [core, raw] of genNums.entries()) {
    if (!srcNums.has(core)) {
      // Allow GCS total/15 or standard anatomical phrases like "45°" only if present in source
      unsupportedNumbers.push(raw);
    }
  }

  const droppedNumbers: string[] = [];
  for (const [core, raw] of srcNums.entries()) {
    if (!genNums.has(core)) {
      droppedNumbers.push(raw);
    }
  }

  const srcNegs = extractNegationCounts(sourceText);
  const genNegs = extractNegationCounts(generatedText);
  const droppedNegations: string[] = [];
  let totalSrcNegs = 0;
  let totalGenNegs = 0;
  for (const info of srcNegs.values()) totalSrcNegs += info.count;
  for (const info of genNegs.values()) totalGenNegs += info.count;
  // Allow clinical paraphrasing of negations (e.g., "keine Alkohol" -> "Alkoholkonsum verneint" / "ohne Alkohol")
  // and only flag when total negation polarity count actually drops.
  if (totalGenNegs < totalSrcNegs) {
    for (const [stem, info] of srcNegs.entries()) {
      const genCount = genNegs.get(stem)?.count ?? 0;
      if (genCount < info.count) {
        droppedNegations.push(info.sample);
      }
    }
  }

  const srcDrugs = extractImppDrugs(sourceText);
  const genDrugs = extractImppDrugs(generatedText);
  const unsupportedDrugs: string[] = [];
  for (const [low, canonical] of genDrugs.entries()) {
    if (!srcDrugs.has(low)) {
      unsupportedDrugs.push(canonical);
    }
  }
  const droppedDrugs: string[] = [];
  for (const [low, canonical] of srcDrugs.entries()) {
    if (!genDrugs.has(low)) {
      droppedDrugs.push(canonical);
    }
  }

  // 5. Lateralization guard: catch unilateral rechts <-> links flips
  const lateralizationFlips: string[] = [];
  const srcHasRight = /\b(rechts\w*|re\.|rechtsseitig\w*|bds\.?|beidseit\w*)\b/i.test(sourceText);
  const srcHasLeft = /\b(links\w*|li\.|linksseitig\w*|bds\.?|beidseit\w*)\b/i.test(sourceText);
  const genHasRight = /\b(rechts\w*|rechtsseitig\w*)\b/i.test(generatedText);
  const genHasLeft = /\b(links\w*|linksseitig\w*)\b/i.test(generatedText);
  if (srcHasRight && !srcHasLeft && genHasLeft) {
    lateralizationFlips.push('Seitenverwechslung: links statt rechts');
  }
  if (srcHasLeft && !srcHasRight && genHasRight) {
    lateralizationFlips.push('Seitenverwechslung: rechts statt links');
  }

  // 6. Organ normal-finding hallucination guard (prevents inventing unexamined organs in Befund)
  const unsupportedOrgans: string[] = [];
  const organRules: Array<{ name: string; srcRe: RegExp; genNormalRe: RegExp }> = [
    {
      name: 'Neurologie',
      srcRe: /\b(neuro\w*|gcs|orientier\w*|pupill\w*|hirnnerv\w*|meningism\w*|parese\w*|reflex\w*|vigilan\w*|wach)\b/i,
      genNormalRe: /\b(neurologisch(?:er\s+status)?\s*[:\-]?\s*(?:grob[\s-]*)?(?:unauffällig|o\.?\s*b\.?)|kein\s+fokal[\s-]*neurologisches\s+defizit)\b/i,
    },
    {
      name: 'Cor/Herz',
      srcRe: /\b(cor\b|herz\w*|ht\b|herztön\w*|vitien|tachykard\w*|bradykard\w*|rhythm\w*|arrhythm\w*|ekg|hf\b)\b/i,
      genNormalRe: /\b(cor\s*[:\-]?\s*(?:rein|rhythmisch|herztöne\s+rein|o\.?\s*b\.?)|herztöne\s+rein)\b/i,
    },
    {
      name: 'Pulmo/Lunge',
      srcRe: /\b(pulmo\w*|lung\w*|atemgeräusch\w*|ag\b|vesikulär\w*|klopfschall|giemen|rasselgeräusch\w*|dyspnoe|spo2|thorax|pneumo\w*)\b/i,
      genNormalRe: /\b(pulmo\s*[:\-]?\s*(?:vesikulär|seitengleich|frei|einwandfrei|o\.?\s*b\.?)|vesikuläratmen\s+beidseits)\b/i,
    },
    {
      name: 'Abdomen',
      srcRe: /\b(abdom\w*|bauch\w*|ds\b|druckschmerz|abwehrspannung|peristaltik|darmgeräusch\w*|dg\b|leber|milz|nierenlager)\b/i,
      genNormalRe: /\b(abdomen\s*[:\-]?\s*(?:weich|o\.?\s*b\.?|unauffällig)|bauchdecke\s+weich)\b/i,
    },
  ];
  for (const rule of organRules) {
    if (!rule.srcRe.test(sourceText) && rule.genNormalRe.test(generatedText)) {
      unsupportedOrgans.push(rule.name);
    }
  }

  // 7. Invented major clinical diagnoses / therapies guard (catches memorized training comorbidities)
  const inventedEntities: string[] = [];
  const entityRules: Array<{ name: string; srcRe: RegExp; genRe: RegExp }> = [
    { name: 'Arterielle Hypertonie', srcRe: /\b(hyperton\w*|htn\b|bluthochdruck)\b/i, genRe: /\b(hyperton\w*|bluthochdruck)\b/i },
    { name: 'Diabetes mellitus', srcRe: /\b(diabet\w*|dm\s*(?:typ|1|2)|hba1c)\b/i, genRe: /\b(diabetes\s+mellitus|typ-?2-?diabetes)\b/i },
    { name: 'Vorhofflimmern', srcRe: /\b(vorhofflimmern|vhf\b|afib)\b/i, genRe: /\b(vorhofflimmern)\b/i },
    { name: 'Morbus Parkinson', srcRe: /\b(parkinson\w*|l-?dopa|levodopa)\b/i, genRe: /\b(parkinson\w*)\b/i },
    { name: 'Osteoporose', srcRe: /\b(osteoporos\w*|wirbelkörperfraktur\w*)\b/i, genRe: /\b(osteoporos\w*|wirbelkörperfraktur\w*)\b/i },
    { name: 'BPH / Prostatahyperplasie', srcRe: /\b(bph\b|prostata\w*|tamsulosin)\b/i, genRe: /\b(prostatahyperplasie|bph\b)\b/i },
    { name: 'Niereninsuffizienz / CKD', srcRe: /\b(ckd\b|niereninsuffizienz|kreatinin|krea\b|egfr|dialyse)\b/i, genRe: /\b(niereninsuffizienz|ckd\s*g?\d)\b/i },
    { name: 'pAVK', srcRe: /\b(pavk\b|verschlusskrankheit)\b/i, genRe: /\b(pavk\b|periphere\s+arterielle\s+verschlusskrankheit)\b/i },
    { name: 'COPD', srcRe: /\b(copd\b|emphysem|gold\s*[iv1-4])\b/i, genRe: /\b(copd\b)\b/i },
    { name: 'Antibiotische Therapie', srcRe: /\b(antibiot\w*|cef\w+|amoxi\w+|piperacillin|meropenem|infekt|pneumonie|hwi|sepsis)\b/i, genRe: /\b(antibiot\w+)\b/i },
    { name: 'Physiotherapie', srcRe: /\b(physio\w*|krankengymnastik|mobilisation|reha\w*)\b/i, genRe: /\b(physiotherap\w*)\b/i },
    { name: 'Allergien', srcRe: /\b(allerg\w*|unverträglich\w*)\b/i, genRe: /\b(allergie\w*)\b/i },
    { name: 'Hauptstamm-Läsion', srcRe: /\b(hauptstamm|riva|rcx|rca|lad|stenose|läsion)\b/i, genRe: /\b(hauptstamm|hauptkoronar\w*|läsion\s+im\s+distalen)\b/i },
  ];
  for (const rule of entityRules) {
    if (!rule.srcRe.test(sourceText) && rule.genRe.test(generatedText)) {
      inventedEntities.push(rule.name);
    }
  }

  // 8. Expansion overflow guard (prevents blowing up 3-15 word notes or inventing numbered diagnosis lists)
  const srcWords = sourceText.trim().split(/\s+/).filter(Boolean).length;
  const genWords = generatedText.trim().split(/\s+/).filter(Boolean).length;
  const srcHasNumberedList = /\b2\.\s+[A-ZÄÖÜ]/.test(sourceText);
  const genHasNumberedList = /\b2\.\s+[A-ZÄÖÜ]/.test(generatedText);
  const expansionOverflow =
    (!srcHasNumberedList && genHasNumberedList) ||
    (srcWords > 0 && srcWords <= 15 && genWords > Math.max(48, srcWords * 4.5));

  const hasCritical =
    unsupportedNumbers.length > 0 ||
    droppedNegations.length > 0 ||
    unsupportedDrugs.length > 0 ||
    lateralizationFlips.length > 0 ||
    unsupportedOrgans.length > 0 ||
    inventedEntities.length > 0 ||
    expansionOverflow;
  const hasWarning = droppedNumbers.length > 0 || droppedDrugs.length > 0;

  return {
    status: hasCritical ? 'critical' : hasWarning ? 'warning' : 'ok',
    checkedNumbers: srcNums.size,
    checkedNegations: totalSrcNegs,
    checkedDrugs: srcDrugs.size,
    unsupportedNumbers,
    droppedNumbers,
    droppedNegations,
    unsupportedDrugs,
    droppedDrugs,
    lateralizationFlips,
    unsupportedOrgans,
    inventedEntities,
    expansionOverflow,
  };
}
