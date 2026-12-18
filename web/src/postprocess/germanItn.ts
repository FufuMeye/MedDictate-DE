/**
 * Deterministic German Clinical Inverse Text Normalization (ITN):
 * Converts spoken German number words (0–9999), spoken decimals, and
 * narrative medication dosing phrases ("morgens eine, abends eine" -> "1-0-1")
 * into canonical clinical numeric notation.
 *
 * Safety rule: only converts number words in clinical contexts (or compound numbers >= 20,
 * decimals with "Komma", or immediately before clinical units / vitals / "Prozent" / "Tage" / "Stunden")
 * so ordinary German articles ("ein Patient", "eine Pneumonie") are NEVER turned into "1 Patient"!
 */

const UNITS: Record<string, number> = {
  null: 0,
  ein: 1,
  eine: 1,
  einen: 1,
  einem: 1,
  einer: 1,
  eins: 1,
  zwei: 2,
  zwo: 2,
  drei: 3,
  vier: 4,
  fünf: 5,
  sechs: 6,
  sieben: 7,
  acht: 8,
  neun: 9,
  zehn: 10,
  elf: 11,
  zwölf: 12,
  dreizehn: 13,
  vierzehn: 14,
  fünfzehn: 15,
  sechzehn: 16,
  siebzehn: 17,
  achtzehn: 18,
  neunzehn: 19,
};

const TENS: Record<string, number> = {
  zwanzig: 20,
  dreißig: 30,
  dreissig: 30,
  vierzig: 40,
  fünfzig: 50,
  sechzig: 60,
  siebzig: 70,
  achtzig: 80,
  neunzig: 90,
};

const UNIT_PREFIX: Record<string, number> = {
  ein: 1,
  zwei: 2,
  zwo: 2,
  drei: 3,
  vier: 4,
  fünf: 5,
  sechs: 6,
  sieben: 7,
  acht: 8,
  neun: 9,
};

/**
 * Parses a single German integer number phrase (0..9999), e.g.:
 * - "achtundvierzig" -> 48
 * - "acht und vierzig" -> 48
 * - "einhundertfünfunddreißig" -> 135
 * - "zweihundertvierzig" -> 240
 * - "eintausend" -> 1000
 * Returns null if the phrase is not a valid German number word.
 */
export function parseGermanNumberPhrase(raw: string): number | null {
  const cleaned = raw
    .toLowerCase()
    .trim()
    .replace(/\s+und\s+/g, 'und')
    .replace(/\s+/g, '');

  if (!cleaned) return null;
  if (cleaned in UNITS) return UNITS[cleaned];
  if (cleaned in TENS) return TENS[cleaned];

  let rest = cleaned;
  let total = 0;

  // Thousands: "(ein|zwei|...|neun)?tausend"
  const thousandIdx = rest.indexOf('tausend');
  if (thousandIdx !== -1) {
    const prefix = rest.slice(0, thousandIdx);
    const mult = prefix === '' ? 1 : UNIT_PREFIX[prefix];
    if (mult === undefined) return null;
    total += mult * 1000;
    rest = rest.slice(thousandIdx + 'tausend'.length);
    if (rest.startsWith('und')) rest = rest.slice(3);
  }

  // Hundreds: "(ein|zwei|...|neun)?hundert"
  const hundredIdx = rest.indexOf('hundert');
  if (hundredIdx !== -1) {
    const prefix = rest.slice(0, hundredIdx);
    const mult = prefix === '' ? 1 : UNIT_PREFIX[prefix];
    if (mult === undefined) return null;
    total += mult * 100;
    rest = rest.slice(hundredIdx + 'hundert'.length);
    if (rest.startsWith('und')) rest = rest.slice(3);
  }

  if (!rest) return total;
  if (rest in UNITS) return total + UNITS[rest];
  if (rest in TENS) return total + TENS[rest];

  // Compound 21..99: "<unit>und<ten>" (e.g. "siebenundvierzig", "fünfundachtzig")
  const undMatch = rest.match(/^(ein|zwei|zwo|drei|vier|fünf|sechs|sieben|acht|neun)und([a-zäöüß]+)$/);
  if (undMatch) {
    const u = UNIT_PREFIX[undMatch[1]];
    const t = TENS[undMatch[2]];
    if (u !== undefined && t !== undefined) {
      return total + u + t;
    }
  }

  return null;
}

const SINGLE_NUM_WORD =
  '(?:(?:ein|zwei|zwo|drei|vier|fünf|sechs|sieben|acht|neun)?tausend(?:(?:ein|zwei|zwo|drei|vier|fünf|sechs|sieben|acht|neun)?hundert)?(?:(?:ein|zwei|zwo|drei|vier|fünf|sechs|sieben|acht|neun)und)?(?:zwanzig|dreißig|dreissig|vierzig|fünfzig|sechzig|siebzig|achtzig|neunzig|neunzehn|achtzehn|siebzehn|sechzehn|fünfzehn|vierzehn|dreizehn|zwölf|elf|zehn|neun|acht|sieben|sechs|fünf|vier|drei|zwei|zwo|eins|ein|null)?|(?:ein|zwei|zwo|drei|vier|fünf|sechs|sieben|acht|neun)?hundert(?:und)?(?:(?:ein|zwei|zwo|drei|vier|fünf|sechs|sieben|acht|neun)und)?(?:zwanzig|dreißig|dreissig|vierzig|fünfzig|sechzig|siebzig|achtzig|neunzig|neunzehn|achtzehn|siebzehn|sechzehn|fünfzehn|vierzehn|dreizehn|zwölf|elf|zehn|neun|acht|sieben|sechs|fünf|vier|drei|zwei|zwo|eins|ein|null)?|(?:ein|zwei|zwo|drei|vier|fünf|sechs|sieben|acht|neun)\\s*und\\s*(?:zwanzig|dreißig|dreissig|vierzig|fünfzig|sechzig|siebzig|achtzig|neunzig)|zwanzig|dreißig|dreissig|vierzig|fünfzig|sechzig|siebzig|achtzig|neunzig|neunzehn|achtzehn|siebzehn|sechzehn|fünfzehn|vierzehn|dreizehn|zwölf|elf|zehn|neun|acht|sieben|sechs|fünf|vier|drei|zwei|zwo|eins|null)';

const CLINICAL_UNIT_FOLLOW =
  '(?:Milligramm|Mikrogramm|Nanogramm|Gramm|Milliliter|Liter|Millimol|Internationale\\s+Einheiten|Einheiten|mg|µg|g|ml|l|IE|mmHg|Prozent|%|Grad|°C|pro\\s+Minute|Schläge|\\/min|Tage|Tagen|Wochen|Monate|Monaten|Stunden|Jahre|Jahren|jährig\\w*)';

const NARRATIVE_DOSE_QTY: Record<string, string> = {
  keine: '0',
  nichts: '0',
  null: '0',
  '0': '0',
  einhalb: '0,5',
  halb: '0,5',
  halbe: '0,5',
  '0,5': '0,5',
  ein: '1',
  eine: '1',
  eins: '1',
  '1': '1',
  zwei: '2',
  '2': '2',
  drei: '3',
  '3': '3',
  vier: '4',
  '4': '4',
};

const QTY_ALT = Object.keys(NARRATIVE_DOSE_QTY).join('|');

/**
 * Converts spoken narrative German medication schedules such as:
 *   "morgens eine, abends eine" -> "1-0-1"
 *   "morgens eine, mittags keine, abends eine" -> "1-0-1"
 *   "morgens eine halbe, abends eine" -> "0,5-0-1"
 *   "morgens eins, mittags eins, abends eins, zur Nacht eins" -> "1-1-1-1"
 */
function normalizeNarrativeDosing(input: string): { text: string; changes: number } {
  let changes = 0;
  // Match sequences containing at least two time-of-day dosing clauses
  const clause = `(?:morgens|mittags|abends|zur\\s+Nacht|nachts)\\s+(?:eine\\s+halbe|${QTY_ALT})(?:\\s+Tabletten?)?`;
  const seqRe = new RegExp(`\\b(${clause}(?:\\s*(?:,|und)\\s*${clause})+)\\b`, 'gi');

  const text = input.replace(seqRe, (full) => {
    const slots: [string, string, string, string | null] = ['0', '0', '0', null];
    const partRe = new RegExp(
      `(morgens|mittags|abends|zur\\s+Nacht|nachts)\\s+(eine\\s+halbe|${QTY_ALT})`,
      'gi'
    );
    let found = 0;
    let m: RegExpExecArray | null;
    while ((m = partRe.exec(full)) !== null) {
      const tod = m[1].toLowerCase().replace(/\s+/g, ' ');
      const rawQty = m[2].toLowerCase().replace(/\s+/g, ' ');
      const qty = rawQty === 'eine halbe' ? '0,5' : (NARRATIVE_DOSE_QTY[rawQty] ?? '1');
      if (tod === 'morgens') slots[0] = qty;
      else if (tod === 'mittags') slots[1] = qty;
      else if (tod === 'abends') slots[2] = qty;
      else slots[3] = qty;
      found += 1;
    }
    if (found < 2) return full;
    changes += 1;
    return slots[3] !== null ? `${slots[0]}-${slots[1]}-${slots[2]}-${slots[3]}` : `${slots[0]}-${slots[1]}-${slots[2]}`;
  });

  return { text, changes };
}

export interface GermanItnResult {
  text: string;
  changes: number;
}

export function applyGermanClinicalItn(input: string): GermanItnResult {
  if (!input.trim()) return { text: '', changes: 0 };

  let text = input;
  let changes = 0;

  // 1. Narrative medication schedules ("morgens eine, abends eine" -> "1-0-1")
  const narr = normalizeNarrativeDosing(text);
  text = narr.text;
  changes += narr.changes;

  // 2. Spoken blood pressure with German number words:
  //    "Blutdruck einhundertfünfunddreißig zu fünfundachtzig" -> "Blutdruck 135 zu 85"
  const bpWordRe = new RegExp(
    `\\b(Blutdruck|RR)\\s+(?:von\\s+)?(${SINGLE_NUM_WORD})\\s+(zu|über|\\/)\\s+(${SINGLE_NUM_WORD})\\b`,
    'gi'
  );
  text = text.replace(bpWordRe, (full, label: string, a: string, sep: string, b: string) => {
    const na = parseGermanNumberPhrase(a);
    const nb = parseGermanNumberPhrase(b);
    if (na === null || nb === null) return full;
    changes += 1;
    return `${label} ${na} ${sep === '/' ? '/' : 'zu'} ${nb}`;
  });

  // 3. Spoken decimals with German number words:
  //    "siebenundvierzig Komma fünf" -> "47,5", "eins Komma eins" -> "1,1"
  const decWordRe = new RegExp(
    `\\b(${SINGLE_NUM_WORD})\\s+Komma\\s+(${SINGLE_NUM_WORD})\\b`,
    'gi'
  );
  text = text.replace(decWordRe, (full, whole: string, frac: string) => {
    const nw = parseGermanNumberPhrase(whole);
    const nf = parseGermanNumberPhrase(frac);
    if (nw === null || nf === null) return full;
    changes += 1;
    return `${nw},${nf}`;
  });

  // 4. German number words immediately before clinical units / vitals / durations
  //    e.g. "vierzig Milligramm" -> "40 Milligramm", "achtundvierzig Prozent" -> "48 Prozent",
  //         "achtundsechzig-jährige" -> "68-jährige"
  const unitNumRe = new RegExp(
    `\\b(${SINGLE_NUM_WORD})([\\s-]+)(${CLINICAL_UNIT_FOLLOW})\\b`,
    'gi'
  );
  text = text.replace(unitNumRe, (full, numWord: string, sep: string, unit: string) => {
    const val = parseGermanNumberPhrase(numWord);
    if (val === null) return full;
    // Do not turn "ein" / "eine" into "1" unless numeric "eins" or >= 2
    if (val === 1 && /^eine?$/i.test(numWord.trim())) return full;
    changes += 1;
    return `${val}${sep}${unit}`;
  });

  // 5. Heart rate / SpO2 / Temperature with spoken numbers:
  //    "Herzfrequenz zweiundsiebzig" -> "Herzfrequenz 72"
  const vitalNumRe = new RegExp(
    `\\b(Herzfrequenz|Puls|Sauerstoffsättigung|Sättigung|Temperatur|Typ|Stadium|GOLD\\s+Stadium)\\s+(?:von\\s+)?(${SINGLE_NUM_WORD})\\b`,
    'gi'
  );
  text = text.replace(vitalNumRe, (full, label: string, numWord: string) => {
    const val = parseGermanNumberPhrase(numWord);
    if (val === null) return full;
    changes += 1;
    return `${label} ${val}`;
  });

  return { text, changes };
}
