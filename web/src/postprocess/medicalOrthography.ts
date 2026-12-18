import terminologyData from '../../../ml/lexicon/klinik_terminologie_de.json';
import drugData from '../../../ml/lexicon/arzneistoffe_de_v2.json';
import oovGuardData from '../../../ml/lexicon/german_common_oov_guard.json';

/**
 * German Clinical Orthography & BfArM Terminology Corrector (ICD-10-GM + OPS + Anatomy).
 *
 * Two-layer deterministic architecture (< 1 ms per full report, 0 MB extra ONNX RAM):
 *   1. Greek/Latin medical morpheme & anatomical phrase orthography rules:
 *      - Fixes systematic ASR orthography errors like "Hämi-" -> "Hemi-" (ONLY on true
 *        Greek hemi- stems, NEVER touching blood Häm- terms like Hämoglobin / Hämatom),
 *        "athro-" -> "arthro-", "Arthrodöse" -> "Arthrodese", "Faziotomie" -> "Fasziotomie",
 *        "Myostenia gravis" -> "Myasthenia gravis", "Systemameliodose" -> "Systemamyloidose",
 *        "Tacuzubokardiomyopathie" -> "Takotsubo-Kardiomyopathie", Latin anatomical phrases, etc.
 *   2. Fast bucketed phonetic clinical terminology corrector powered by 4,833 official
 *      BfArM ICD-10-GM & OPS terms (`ml/lexicon/klinik_terminologie_de.json`).
 *      - Strict clinical safety guards:
 *        * Never alters exact known clinical terms or any of the 651 German INN drugs.
 *        * Never alters short words (< 9 chars) or generic German prose suffixes.
 *        * Requires high blended similarity (>= 0.85) AND clear safety margin (>= 0.06).
 */

interface IndexedTerm {
  canonical: string;
  lower: string;
  phonetic: string;
  isCapitalized: boolean;
}

function germanClinicalPhoneticKey(word: string): string {
  return word
    .toLowerCase()
    .replace(/ä/g, 'e')
    .replace(/ö/g, 'e') // Catches Arthrodöse -> Arthrodese, Ösophagus
    .replace(/ü/g, 'i')
    .replace(/ß/g, 'ss')
    .replace(/sch/g, 'sh')
    .replace(/ch/g, 'k')
    .replace(/ph/g, 'f')
    .replace(/th/g, 't')
    .replace(/rh/g, 'r')
    .replace(/ck/g, 'k')
    .replace(/tz/g, 'z')
    .replace(/sz/g, 'z')
    .replace(/c(?=[eiyäö])/g, 'z')
    .replace(/c/g, 'k')
    .replace(/x/g, 'ks')
    .replace(/v/g, 'f')
    .replace(/y/g, 'i')
    .replace(/ie/g, 'i')
    .replace(/([a-z])\1+/g, '$1');
}

function levenshtein(a: string, b: string): number {
  const m = a.length;
  const n = b.length;
  if (m === 0) return n;
  if (n === 0) return m;
  let prev = new Int32Array(n + 1);
  let curr = new Int32Array(n + 1);
  for (let j = 0; j <= n; j++) prev[j] = j;
  for (let i = 1; i <= m; i++) {
    curr[0] = i;
    const ca = a.charCodeAt(i - 1);
    for (let j = 1; j <= n; j++) {
      const cost = ca === b.charCodeAt(j - 1) ? 0 : 1;
      curr[j] = Math.min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost);
    }
    const tmp = prev;
    prev = curr;
    curr = tmp;
  }
  return prev[n];
}

function sim(a: string, b: string): number {
  const maxLen = Math.max(a.length, b.length);
  if (maxLen === 0) return 1;
  return 1 - levenshtein(a, b) / maxLen;
}

function onsetBucketKey(phonetic: string): string {
  if (!phonetic) return '_';
  const ch = phonetic[0];
  // Group acoustically confusable German clinical onsets (e.g. Cholezyst-/Scholest-/Kolezyst-)
  if (ch === 'k' || ch === 's' || ch === 'z') return 's';
  if (ch === 'f' || ch === 'p') return 'f';
  if (ch === 't' || ch === 'd') return 't';
  return ch;
}

const PROTECTED_EXACT = new Set<string>();
const BUCKETS = new Map<string, IndexedTerm[]>();

function initTerminologyIndex(): void {
  if (BUCKETS.size > 0) return;

  // 1. Protect 18,000+ frequent everyday German words -> ONLY genuine OOV non-words may be repaired!
  const commonWords = (oovGuardData as { words?: string[] }).words ?? [];
  for (const w of commonWords) {
    PROTECTED_EXACT.add(w);
  }

  // 2. Protect all 651 INN drugs so clinical terminology fuzzy matching NEVER touches a drug
  const dData = drugData as {
    primary_substances?: string[];
    additional_representatives?: string[];
    combinations?: string[];
    vaccines?: string[];
  };
  for (const list of [
    dData.primary_substances,
    dData.additional_representatives,
    dData.combinations,
    dData.vaccines,
  ]) {
    for (const item of list ?? []) {
      for (const part of item.split(/[+/()\s]+/)) {
        if (part.trim()) PROTECTED_EXACT.add(part.trim().toLowerCase());
      }
    }
  }

  const rawTerms = (terminologyData as { terms?: string[] }).terms ?? [];
  const seen = new Set<string>();

  for (const raw of rawTerms) {
    const clean = raw.trim();
    if (!clean || clean.length < 8 || clean.includes(' ')) continue;
    const lower = clean.toLowerCase();
    PROTECTED_EXACT.add(lower);
    if (seen.has(lower)) continue;
    seen.add(lower);

    const phonetic = germanClinicalPhoneticKey(clean);
    if (!phonetic) continue;
    const bucketKey = onsetBucketKey(phonetic);
    let list = BUCKETS.get(bucketKey);
    if (!list) {
      list = [];
      BUCKETS.set(bucketKey, list);
    }
    list.push({
      canonical: clean,
      lower,
      phonetic,
      isCapitalized: clean[0] === clean[0].toUpperCase() && clean[0] !== clean[0].toLowerCase(),
    });
  }
}

interface OrthographyRule {
  pattern: RegExp;
  replacement: string;
}

/**
 * Layer 1: Deterministic Greek/Latin medical morpheme & anatomical phrase orthography rules.
 * Every rule is clinically safe and protects blood Häm- terms (Hämoglobin, Hämatom, Hämorrhagie).
 */
const DETERMINISTIC_ORTHOGRAPHY_RULES: OrthographyRule[] = [
  // Greek Hemi- (half) vs. Häm- (blood): ONLY fix unambiguous Hemi- compounds!
  {
    pattern:
      /\bHämi(pelvektomie|kolektomie|parese|plegie|thorax|anopsie|sphär\w*|kraniektomie|kraniotomie|thyreoidektomie|laryngektomie|nephrektomie|pankreatektomie|fazial\w*|spasm\w*)\b/g,
    replacement: 'Hemi$1',
  },
  {
    pattern:
      /\bhämi(pelvektomie|kolektomie|parese|plegie|thorax|anopsie|sphär\w*|kraniektomie|kraniotomie|thyreoidektomie|laryngektomie|nephrektomie|pankreatektomie|fazial\w*|spasm\w*)\b/g,
    replacement: 'hemi$1',
  },
  // arthro- often drops the first 'r' in German speech ("athroskopisch" -> "arthroskopisch")
  { pattern: /\bAthro(skop\w*|dese\w*|plastik\w*|pathie\w*|tomie\w*|zentese\w*|se\w*)\b/g, replacement: 'Arthro$1' },
  { pattern: /\bathro(skop\w*|dese\w*|plastik\w*|pathie\w*|tomie\w*|zentese\w*|se\w*)\b/g, replacement: 'arthro$1' },
  // -dese misheard as -döse
  { pattern: /\bArthrodöse\b/g, replacement: 'Arthrodese' },
  { pattern: /\bSpondylodöse\b/g, replacement: 'Spondylodese' },
  // Fasziotomie vs. Faziotomie
  { pattern: /\bFaziotomie\b/g, replacement: 'Fasziotomie' },
  // kraniofazial
  { pattern: /\bKran(?:io)?fa[rt]zial(\w*)\b/g, replacement: 'Kraniofazial$1' },
  { pattern: /\bkran(?:io)?fa[rt]zial(\w*)\b/g, replacement: 'kraniofazial$1' },
  // Cholezystektomie & Thyreoidektomie
  { pattern: /\bScholest?ektomie\b/gi, replacement: 'Cholezystektomie' },
  { pattern: /\bCholezistektomie\b/gi, replacement: 'Cholezystektomie' },
  { pattern: /\bThyrektomie\b/gi, replacement: 'Thyreoidektomie' },
  // Amyloidose & Takotsubo
  { pattern: /\bSystemameliodose\b/gi, replacement: 'Systemamyloidose' },
  { pattern: /\bAmeliodose\b/gi, replacement: 'Amyloidose' },
  { pattern: /\b(?:Tacuzubo|Takozubo|Takotsubo)\s*-?\s*kardiomyopathie\b/gi, replacement: 'Takotsubo-Kardiomyopathie' },
  // Neurologie
  { pattern: /\bMyostenia\s+gravis\b/gi, replacement: 'Myasthenia gravis' },
  { pattern: /\bMyastenia\s+gravis\b/gi, replacement: 'Myasthenia gravis' },
  { pattern: /\bDiadokinese\b/g, replacement: 'Diadochokinese' },
  { pattern: /\bDysdiadokinese\b/g, replacement: 'Dysdiadochokinese' },
  { pattern: /\bzerebrell(e|er|en|em|es)\b/gi, replacement: 'zerebellär$1' },
  { pattern: /\bDysymmetrie\b/g, replacement: 'Dysmetrie' },
  { pattern: /\bFingernase-?Versuch\b/gi, replacement: 'Finger-Nase-Versuch' },
  { pattern: /\belektrophyosologisch(\w*)\b/gi, replacement: 'elektrophysiologisch$1' },
  // German ß orthography in common orthopedic/clinical terms
  { pattern: /\bAussen(rotation|band\w*|knöchel\w*|meniskus|seite\w*)\b/g, replacement: 'Außen$1' },
  // Latin anatomical phrases (capitalization & exact clinical spelling)
  { pattern: /\bProzessus\s+stiloideus\b/gi, replacement: 'Processus styloideus' },
  { pattern: /\bProcessus\s+stiloideus\b/gi, replacement: 'Processus styloideus' },
  { pattern: /\bforamen\s+Intervertebrale\b/gi, replacement: 'Foramen intervertebrale' },
  { pattern: /\b(?:Fasciatoroaco\s*lumbalis|Fascia\s+turaculumbalis|Fascia\s+thorako\s*lumbalis)\b/gi, replacement: 'Fascia thoracolumbalis' },
  { pattern: /\bSpatium\s+retropharynale\b/gi, replacement: 'Spatium retropharyngeale' },
  { pattern: /\bNervi\s*largie\s+rekurrentes\b/gi, replacement: 'Nervi laryngei recurrentes' },
  { pattern: /\bNervi\s+laryngei\s+currentis\b/gi, replacement: 'Nervi laryngei recurrentes' },
  { pattern: /\bLigamentum\s+hepato-duodenale\b/gi, replacement: 'Ligamentum hepatoduodenale' },
  // Re-join VAD-split "Defekt. Deckung" compound
  { pattern: /\bDefekt\.\s+Deckung\b/g, replacement: 'Defektdeckung' },
];

// Ordinary German prose suffixes that must NEVER be overwritten by a fuzzy medical term
const GENERIC_GERMAN_SUFFIX_RE = /(?:heit|keit|schaft|ierung|ierungen|ungen|lichkeit|samkeit|weise)$/i;

const TOKEN_RE = /\b[A-Za-zÄÖÜäöüß][A-Za-zÄÖÜäöüß-]{8,38}\b/g;

export interface MedicalOrthographyResult {
  text: string;
  corrections: number;
  applied: Array<{ from: string; to: string }>;
}

/**
 * Applies Greek/Latin medical orthography rules + BfArM ICD-10-GM/OPS phonetic correction.
 */
export function applyMedicalOrthography(input: string): MedicalOrthographyResult {
  if (!input.trim()) {
    return { text: input, corrections: 0, applied: [] };
  }

  initTerminologyIndex();

  let current = input;
  let corrections = 0;
  const applied: Array<{ from: string; to: string }> = [];

  // Layer 1: Deterministic Greek/Latin morpheme & anatomical phrase rules
  for (const rule of DETERMINISTIC_ORTHOGRAPHY_RULES) {
    current = current.replace(rule.pattern, (...args: string[]) => {
      const match = args[0];
      // Expand $1 capture group if present
      let replaced = rule.replacement;
      if (replaced.includes('$1') && typeof args[1] === 'string') {
        replaced = replaced.replace(/\$1/g, args[1]);
      }
      if (replaced !== match) {
        corrections += 1;
        applied.push({ from: match, to: replaced });
      }
      return replaced;
    });
  }

  // Layer 2: Bucketed phonetic BfArM ICD-10-GM + OPS terminology corrector
  current = current.replace(TOKEN_RE, (token) => {
    const lower = token.toLowerCase();
    if (PROTECTED_EXACT.has(lower)) {
      return token;
    }
    if (GENERIC_GERMAN_SUFFIX_RE.test(lower)) {
      return token;
    }

    const phon = germanClinicalPhoneticKey(token);
    if (phon.length < 7) return token;

    const bucket = BUCKETS.get(onsetBucketKey(phon));
    if (!bucket || bucket.length === 0) return token;

    let best: IndexedTerm | null = null;
    let bestScore = 0;
    let secondScore = 0;

    for (const cand of bucket) {
      if (Math.abs(cand.lower.length - lower.length) > 3) continue;
      if (Math.abs(cand.phonetic.length - phon.length) > 3) continue;

      const rawSim = sim(lower, cand.lower);
      if (rawSim < 0.65) continue;
      const phonSim = sim(phon, cand.phonetic);
      const score = 0.35 * rawSim + 0.65 * phonSim;

      if (score > bestScore) {
        secondScore = bestScore;
        bestScore = score;
        best = cand;
      } else if (score > secondScore) {
        secondScore = score;
      }
    }

    if (best && bestScore >= 0.86 && bestScore - secondScore >= 0.06 && best.lower !== lower) {
      // Preserve capitalization of original token if it was lowercase adjective/adverb
      const inputStartsUpper = token[0] === token[0].toUpperCase() && token[0] !== token[0].toLowerCase();
      const finalWord =
        !inputStartsUpper && !best.isCapitalized
          ? best.canonical.toLowerCase()
          : best.canonical;

      if (finalWord !== token) {
        corrections += 1;
        applied.push({ from: token, to: finalWord });
        return finalWord;
      }
    }

    return token;
  });

  return { text: current, corrections, applied };
}

export function getLoadedBfArmTerminologyCount(): number {
  return ((terminologyData as { terms?: string[] }).terms ?? []).length;
}

/**
 * Returns top phonetic BfArM clinical term suggestions for an uncertain / OOV word
 * (used by the 1-click confidence review popover in the editor).
 */
export function suggestClinicalTermCandidates(token: string, max = 3): string[] {
  const clean = token.replace(/^[^\p{L}]+|[^\p{L}]+$/gu, '');
  if (clean.length < 6) return [];
  initTerminologyIndex();
  const lower = clean.toLowerCase();
  const phon = germanClinicalPhoneticKey(clean);
  const bucket = BUCKETS.get(onsetBucketKey(phon));
  if (!bucket) return [];

  const scored: Array<{ canonical: string; score: number }> = [];
  for (const cand of bucket) {
    if (cand.lower === lower) continue;
    if (Math.abs(cand.lower.length - lower.length) > 4) continue;
    const score = 0.35 * sim(lower, cand.lower) + 0.65 * sim(phon, cand.phonetic);
    if (score >= 0.72) {
      scored.push({ canonical: cand.canonical, score });
    }
  }
  scored.sort((a, b) => b.score - a.score);
  return scored.slice(0, max).map((s) => s.canonical);
}
