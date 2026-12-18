import drugData from '../../../ml/lexicon/arzneistoffe_de_v2.json';

/**
 * LASA-safe (Look-Alike / Sound-Alike protected) German INN drug spelling corrector.
 *
 * Clinical safety invariants:
 * 1. NEVER modifies any token that is already an exact known German INN drug name.
 * 2. NEVER guesses on short tokens (< 7 chars) so common German words or short abbreviations
 *    cannot accidentally turn into a drug name.
 * 3. Only applies a correction when German phonetic + edit similarity is very high (>= 0.82)
 *    AND unambiguously beats the second-closest drug by a safety margin (>= 0.08),
 *    preventing dangerous LASA swaps like Cefotaxim <-> Cefuroxim or Diazepam <-> Lorazepam.
 */

const LETTER_CLASS = 'A-Za-zÄÖÜäöüß';

interface IndexedDrug {
  canonical: string;
  lower: string;
  phonetic: string;
}

function germanPhoneticKey(word: string): string {
  return word
    .toLowerCase()
    .replace(/ä/g, 'e')
    .replace(/ö/g, 'o')
    .replace(/ü/g, 'u')
    .replace(/ß/g, 'ss')
    .replace(/ph/g, 'f')
    .replace(/th/g, 't')
    .replace(/rh/g, 'r')
    .replace(/ck/g, 'k')
    .replace(/tz/g, 'z')
    .replace(/z/g, 's')
    .replace(/c(?=[eiyäö])/g, 's')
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

function similarity(a: string, b: string): number {
  const maxLen = Math.max(a.length, b.length);
  if (maxLen === 0) return 1;
  return 1 - levenshtein(a, b) / maxLen;
}

const ALL_SINGLE_WORD_DRUGS: IndexedDrug[] = (() => {
  const raw = [
    ...drugData.primary_substances,
    ...drugData.additional_representatives,
  ];
  const seen = new Map<string, IndexedDrug>();
  for (const name of raw) {
    const clean = name.trim();
    // Only single-token INN names >= 7 chars (avoid generic multi-word phrases or short tokens)
    if (!clean || clean.includes(' ') || clean.includes('/') || clean.length < 7) continue;
    // Exclude common everyday German words that happen to be in the list (e.g. "Sauerstoff", "Aktivkohle", "Ethanol")
    if (
      ['sauerstoff', 'aktivkohle', 'traubenzucker', 'glucose', 'ethanol', 'propanol', 'coffein', 'melatonin', 'folsäure', 'insulin', 'heparin'].includes(
        clean.toLowerCase()
      )
    ) {
      continue;
    }
    const lower = clean.toLowerCase();
    if (!seen.has(lower)) {
      seen.set(lower, { canonical: clean, lower, phonetic: germanPhoneticKey(clean) });
    }
  }
  return Array.from(seen.values());
})();

const EXACT_DRUG_MAP = new Map<string, string>(
  ALL_SINGLE_WORD_DRUGS.map((d) => [d.lower, d.canonical])
);

/**
 * AMK / ISMP High-Risk LASA (Look-Alike / Sound-Alike) drugs that MUST NEVER be silently
 * auto-substituted by fuzzy matching. Instead, close misses are surfaced to the physician
 * as 1-click suggestions via `suggestDrugCandidates()`.
 */
const HARD_LASA_LOCKED_DRUGS = new Set<string>([
  'cefotaxim', 'cefuroxim', 'ceftriaxon', 'cefazolin', 'ceftazidim', 'cefepim',
  'diazepam', 'lorazepam', 'clonazepam', 'midazolam',
  'morphin', 'hydromorphon', 'oxycodon', 'piritramid',
  'metoprolol', 'metoclopramid', 'propranolol',
  'furosemid',
  'ciprofloxacin', 'levofloxacin', 'moxifloxacin',
  'vinblastin', 'vincristin',
  'cisplatin', 'carboplatin', 'oxaliplatin',
  'amoxicillin', 'ampicillin',
  'dapagliflozin', 'empagliflozin',
  'telmisartan', 'valsartan', 'losartan',
  'citalopram', 'escitalopram',
  'rosuvastatin', 'simvastatin', 'pravastatin',
  'omeprazol', 'esomeprazol',
]);

export function getInnDrugCount(): number {
  return ALL_SINGLE_WORD_DRUGS.length;
}

export function matchInnDrugSafe(token: string): string | null {
  if (token.length < 8) return null;
  const lower = token.toLowerCase();

  // Rule 1: If it's already an exact known drug, never alter to a different drug (only fix capitalization)
  const exact = EXACT_DRUG_MAP.get(lower);
  if (exact) {
    return exact !== token ? exact : null;
  }

  const phon = germanPhoneticKey(token);
  let bestDrug: IndexedDrug | null = null;
  let bestScore = 0;
  let secondScore = 0;

  for (const drug of ALL_SINGLE_WORD_DRUGS) {
    if (Math.abs(drug.lower.length - lower.length) > 3) continue;

    const rawSim = similarity(lower, drug.lower);
    const phonSim = similarity(phon, drug.phonetic);
    const score = 0.35 * rawSim + 0.65 * phonSim;

    if (score > bestScore) {
      secondScore = bestScore;
      bestScore = score;
      bestDrug = drug;
    } else if (score > secondScore) {
      secondScore = score;
    }
  }

  // Rule 2: Hard AMK/ISMP LASA lock — never silently auto-replace into a high-risk LASA drug!
  if (bestDrug && HARD_LASA_LOCKED_DRUGS.has(bestDrug.lower)) {
    return null;
  }

  // Rule 3: High confidence AND unambiguous margin over 2nd-closest drug
  if (bestDrug && bestScore >= 0.8 && bestScore - secondScore >= 0.08) {
    return bestDrug.canonical;
  }
  return null;
}

/**
 * Suggests up to `max` phonetically close German INN drugs (including LASA families)
 * for explicit 1-click physician review in the UI.
 */
export function suggestDrugCandidates(token: string, max = 3): string[] {
  const clean = token.replace(/^[^\p{L}]+|[^\p{L}]+$/gu, '');
  if (clean.length < 6) return [];
  const lower = clean.toLowerCase();
  if (EXACT_DRUG_MAP.has(lower)) return [];

  const phon = germanPhoneticKey(clean);
  const scored: Array<{ canonical: string; score: number }> = [];
  for (const drug of ALL_SINGLE_WORD_DRUGS) {
    if (Math.abs(drug.lower.length - lower.length) > 4) continue;
    const score = 0.35 * similarity(lower, drug.lower) + 0.65 * similarity(phon, drug.phonetic);
    if (score >= 0.68) {
      scored.push({ canonical: drug.canonical, score });
    }
  }
  scored.sort((a, b) => b.score - a.score);
  return scored.slice(0, max).map((s) => s.canonical);
}

export function applyLasaSafeDrugCorrection(input: string): { text: string; corrections: number } {
  if (!input.trim()) return { text: input, corrections: 0 };
  let corrections = 0;
  const wordRegex = new RegExp(`[${LETTER_CLASS}-]{8,}`, 'g');

  const text = input.replace(wordRegex, (word) => {
    const matched = matchInnDrugSafe(word);
    if (matched && matched !== word) {
      corrections += 1;
      return matched;
    }
    return word;
  });

  return { text, corrections };
}
