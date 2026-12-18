import { describe, expect, it } from 'vitest';
import {
  applyClinicalFormatting,
  extractClinicalNumberHighlights,
} from '../postprocess/clinicalFormatting';
import { runMedicalPostProcess } from '../postprocess/pipeline';

describe('applyClinicalFormatting', () => {
  it('formats German vital signs and units accurately', () => {
    const res = applyClinicalFormatting(
      'Blutdruck 135 zu 85 mmHg, Herzfrequenz 72 pro Minute, Sauerstoffsättigung 98 Prozent, Temperatur 38 Komma 4 Grad Celsius.'
    );
    expect(res.text).toBe('RR 135/85 mmHg, HF 72/min, SpO2 98 %, Temperatur 38,4 °C.');
  });

  it('formats medication dosing schedules and units', () => {
    const res = applyClinicalFormatting(
      'Metoprolol 47 Komma 5 Milligramm eins null eins und L-Thyroxin 75 Mikrogramm 1 0 0.'
    );
    expect(res.text).toBe('Metoprolol 47,5 mg 1-0-1 und L-Thyroxin 75 µg 1-0-0.');
  });

  it('applies clinical abbreviations only when explicitly enabled', () => {
    const raw = 'Zustand nach Pneumonie, kein Hinweis auf Erguss, Verdacht auf Gastritis.';
    const withoutAbbr = applyClinicalFormatting(raw, {
      formatVitalsAndUnits: true,
      formatDosingSchedules: true,
      useClinicalAbbreviations: false,
    });
    expect(withoutAbbr.text).toContain('Zustand nach');

    const withAbbr = applyClinicalFormatting(raw, {
      formatVitalsAndUnits: true,
      formatDosingSchedules: true,
      useClinicalAbbreviations: true,
    });
    expect(withAbbr.text).toBe('Z. n. Pneumonie, k. H. a. Erguss, V. a. Gastritis.');
  });

  it('extracts dosages and vitals for physician MDR review highlights', () => {
    const out = runMedicalPostProcess(
      'Blutdruck 130 zu 80 Komma Metroprolol 47 Komma 5 Milligramm eins null eins Punkt'
    );
    expect(out.formattedText).toBe('RR 130/80 mmHg, Metoprolol 47,5 mg 1-0-1.');
    const highlights = extractClinicalNumberHighlights(out.formattedText);
    expect(highlights).toContain('130/80 mmHg');
    expect(highlights).toContain('47,5 mg');
    expect(highlights).toContain('1-0-1');
  });
});
