/**
 * Deterministic German clinical formatting rules:
 * - Decimal spoken numbers ("38 Komma 4" -> "38,4")
 * - Vital signs ("Blutdruck 135 zu 85" -> "RR 135/85 mmHg", "Sättigung 98 Prozent" -> "SpO2 98 %")
 * - Medication dosing schedules ("1 0 1" / "eins null eins" -> "1-0-1")
 * - SI / medical units (Milligramm -> mg, Mikrogramm -> µg, Milliliter -> ml, etc.)
 * - Optional clinical abbreviations (Zustand nach -> Z. n., Verdacht auf -> V. a., etc.)
 */

import { applyGermanClinicalItn } from './germanItn';

export interface ClinicalFormatOptions {
  formatVitalsAndUnits: boolean;
  formatDosingSchedules: boolean;
  useClinicalAbbreviations: boolean;
}

export const DEFAULT_CLINICAL_FORMAT_OPTIONS: ClinicalFormatOptions = {
  formatVitalsAndUnits: true,
  formatDosingSchedules: true,
  useClinicalAbbreviations: false,
};

const SPOKEN_DOSE_TOKEN: Record<string, string> = {
  null: '0',
  eins: '1',
  ein: '1',
  eine: '1',
  zwei: '2',
  drei: '3',
  vier: '4',
  einhalb: '0,5',
  halb: '0,5',
  halbe: '0,5',
  '0': '0',
  '1': '1',
  '2': '2',
  '3': '3',
  '4': '4',
  '0,5': '0,5',
  '½': '0,5',
};

const DOSE_WORD_ALT = Object.keys(SPOKEN_DOSE_TOKEN).join('|');

export interface ClinicalFormatResult {
  text: string;
  changes: number;
}

export function applyClinicalFormatting(
  input: string,
  options: ClinicalFormatOptions = DEFAULT_CLINICAL_FORMAT_OPTIONS
): ClinicalFormatResult {
  if (!input.trim()) return { text: '', changes: 0 };

  let text = input;
  let changes = 0;

  if (options.formatVitalsAndUnits || options.formatDosingSchedules) {
    const itn = applyGermanClinicalItn(text);
    text = itn.text;
    changes += itn.changes;
  }

  const replaceCounted = (pattern: RegExp, replacer: string | ((...args: string[]) => string)) => {
    if (typeof replacer === 'string') {
      const matches = text.match(pattern);
      if (matches) {
        changes += matches.length;
        text = text.replace(pattern, replacer);
      }
      return;
    }
    text = text.replace(pattern, (...args: string[]) => {
      changes += 1;
      return replacer(...args);
    });
  };

  if (options.formatVitalsAndUnits) {
    // Normalize Greek Mu (U+03BC) -> German Micro Sign (U+00B5)
    replaceCounted(/(\d+(?:,\d+)?)\s*μg\b/g, '$1 µg');

    // Fix Parakeet missing degree symbol ("36,8 <unk>C<unk>" or "36,8 C" after Temperatur/Fieber)
    replaceCounted(/\b(\d{2},\d)\s*(?:<unk>)?\s*°?\s*C(?:<unk>)?\b/g, '$1 °C');

    // Decimal spoken numbers: "38 Komma 4" -> "38,4"
    replaceCounted(/(\d+)\s+Komma\s+(\d+)/gi, '$1,$2');

    // Blood pressure: "Blutdruck 135 zu 85 (mmHg)?" or misheard "LR 85/55 mmHg" -> "RR 135/85 mmHg"
    replaceCounted(
      /\b(?:Blutdruck|RR|LR)\s+(?:von\s+)?(\d{2,3})\s*(?:zu|\/)\s*(\d{2,3})(?:\s*(?:mm\s*Hg|Millimeter\s+Quecksilbersäule))?\b/gi,
      'RR $1/$2 mmHg'
    );

    // Heart rate: "Herzfrequenz 72 pro Minute" / "96 Schläge/min" / "72 Läge/min" -> "HF 72/min"
    replaceCounted(
      /\b(?:Herzfrequenz|Puls)\s+(?:von\s+)?(\d{2,3})\s*(?:pro\s+Minute|Schläge\s+pro\s+Minute|(?:Schläge|Läge)\/min(?:ze)?|\/min)\b/gi,
      'HF $1/min'
    );

    // Oxygen saturation: "Sauerstoffsättigung 98 Prozent" -> "SpO2 98 %"
    replaceCounted(
      /\b(?:Sauerstoffsättigung|Sättigung)\s+(?:von\s+)?(\d{2,3})\s*(?:Prozent|%)\b/gi,
      'SpO2 $1 %'
    );

    // Temperature: "38,4 Grad Celsius" / "38,4 Grad" -> "38,4 °C"
    replaceCounted(/\b(\d{2}(?:,\d)?)\s*Grad(?:\s+Celsius)?\b/gi, '$1 °C');

    // IMPP German combination drugs & common salts emitted with comma/space instead of slash/hyphen
    replaceCounted(/\bPiperacillin\s*,\s*Tazobactam\b/gi, 'Piperacillin/Tazobactam');
    replaceCounted(/\bAmpicillin\s*,\s*Sulbactam\b/gi, 'Ampicillin/Sulbactam');
    replaceCounted(/\bAmoxicillin\s*,\s*Clavulansäure\b/gi, 'Amoxicillin/Clavulansäure');
    replaceCounted(/\bLevodopa\s*,\s*Benserazid\b/gi, 'Levodopa/Benserazid');
    replaceCounted(/\bLevodopa\s*,\s*Carbidopa\b/gi, 'Levodopa/Carbidopa');
    replaceCounted(/\bSacubitril\s*,\s*Valsartan\b/gi, 'Sacubitril/Valsartan');
    replaceCounted(/\bTilidin\s*,\s*Naloxon\b/gi, 'Tilidin/Naloxon');
    replaceCounted(/\bImipenem\s*,\s*Cilastatin\b/gi, 'Imipenem/Cilastatin');
    replaceCounted(/\bTrimethoprim\s*,\s*Sulfamethoxazol\b/gi, 'Trimethoprim/Sulfamethoxazol');
    replaceCounted(/\bMetoprolol\s+Su[ck]?cinat\b/gi, 'Metoprololsuccinat');
    replaceCounted(/\bEnoxaparin\s*,\s*Natrium\b/gi, 'Enoxaparin-Natrium');
    replaceCounted(/\bInsulin[-\s]+Gla[r]?gin\b/gi, 'Insulin glargin');

    // Percentage
    replaceCounted(/\b(\d+(?:,\d+)?)\s*Prozent\b/gi, '$1 %');

    // Compound SI units MUST come before simple units (e.g., mg/dl before mg)
    replaceCounted(/\b(\d+(?:,\d+)?)\s*Milligramm\s+pro\s+Deziliter\b/gi, '$1 mg/dl');
    replaceCounted(/\b(\d+(?:,\d+)?)\s*mg\s+pro\s+Dezil(?:iter)?\b/gi, '$1 mg/dl');
    replaceCounted(/\b(\d+(?:,\d+)?)\s*Milliliter\s+pro\s+Minute\b/gi, '$1 ml/min');
    replaceCounted(/\b(\d+(?:,\d+)?)\s*Millimol\s+pro\s+Liter\b/gi, '$1 mmol/l');
    replaceCounted(/\b(\d+(?:,\d+)?)\s*Gramm\s+pro\s+Deziliter\b/gi, '$1 g/dl');
    replaceCounted(/\b(\d+(?:,\d+)?)\s*Nanogramm\s+pro\s+Liter\b/gi, '$1 ng/l');
    replaceCounted(/\b(\d+(?:,\d+)?)\s*Milligramm\b/gi, '$1 mg');
    replaceCounted(/\b(\d+(?:,\d+)?)\s*Mikrogramm\b/gi, '$1 µg');
    replaceCounted(/\b(\d+(?:,\d+)?)\s*Milliliter\b/gi, '$1 ml');
    replaceCounted(/\b(\d+(?:,\d+)?)\s*Gramm\b/gi, '$1 g');
    replaceCounted(/\b(\d+(?:,\d+)?)\s*Zentimeter\b/gi, '$1 cm');
    replaceCounted(/\b(\d+(?:,\d+)?)\s*Millimeter\b/gi, '$1 mm');
    replaceCounted(/\b(\d+(?:,\d+)?)\s*Internationale\s+Einheiten\b/gi, '$1 IE');
  }

  if (options.formatDosingSchedules) {
    // Glued dosing schedules emitted by ASR right after a dose unit: "5 mg 101" -> "5 mg 1-0-1"
    replaceCounted(
      /\b(mg|µg|g|ml|IE|Tabletten?)\s+(1010|1110|1111|101|100|001|111|010|110|011)\b/g,
      (_m, unit: string, code: string) => `${unit} ${code.split('').join('-')}`
    );

    // 4-part dosing schedule: "1 0 1 0" or "eins null eins null"
    const fourPart = new RegExp(
      `\\b(${DOSE_WORD_ALT})\\s+(${DOSE_WORD_ALT})\\s+(${DOSE_WORD_ALT})\\s+(${DOSE_WORD_ALT})\\b`,
      'gi'
    );
    replaceCounted(fourPart, (_m, a: string, b: string, c: string, d: string) => {
      return [a, b, c, d].map((t) => SPOKEN_DOSE_TOKEN[t.toLowerCase()] ?? t).join('-');
    });

    // 3-part dosing schedule: "1 0 1" or "eins null eins"
    const threePart = new RegExp(
      `\\b(${DOSE_WORD_ALT})\\s+(${DOSE_WORD_ALT})\\s+(${DOSE_WORD_ALT})\\b`,
      'gi'
    );
    replaceCounted(threePart, (_m, a: string, b: string, c: string) => {
      return [a, b, c].map((t) => SPOKEN_DOSE_TOKEN[t.toLowerCase()] ?? t).join('-');
    });
  }

  if (options.useClinicalAbbreviations) {
    replaceCounted(/\bZustand\s+nach\b/g, 'Z. n.');
    replaceCounted(/\bVerdacht\s+auf\b/g, 'V. a.');
    replaceCounted(/\bohne\s+pathologischen\s+Befund\b/gi, 'o. p. B.');
    replaceCounted(/\bkein\s+Hinweis\s+auf\b/gi, 'k. H. a.');
    replaceCounted(/\bbei\s+Bedarf\b/gi, 'b. B.');
    replaceCounted(/\bunter\s+Raumluft\b/gi, 'u. RL');
  }

  return { text, changes };
}

/**
 * Extracts clinical numbers/dosages/vitals so the UI can highlight them
 * for rapid physician verification (MDR safety aid).
 */
export function extractClinicalNumberHighlights(text: string): string[] {
  const regex =
    /\b(?:\d{2,3}\/\d{2,3}\s*mmHg|\d+(?:,\d+)?\s*(?:mg|µg|g|ml|ml\/min|mmol\/l|mg\/dl|g\/dl|ng\/l|IE|°C|%)|(?:0|1|2|3|4|0,5)-(?:0|1|2|3|4|0,5)-(?:0|1|2|3|4|0,5)(?:-(?:0|1|2|3|4|0,5))?)\b/g;
  const matches = text.match(regex) ?? [];
  return Array.from(new Set(matches));
}
