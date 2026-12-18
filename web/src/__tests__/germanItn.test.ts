import { describe, expect, it } from 'vitest';
import { applyGermanClinicalItn, parseGermanNumberPhrase } from '../postprocess/germanItn';
import { runMedicalPostProcess } from '../postprocess/pipeline';

describe('German Clinical Inverse Text Normalization (ITN)', () => {
  it('parses German compound numbers accurately from 0 to 9999', () => {
    expect(parseGermanNumberPhrase('null')).toBe(0);
    expect(parseGermanNumberPhrase('achtzehn')).toBe(18);
    expect(parseGermanNumberPhrase('siebenundvierzig')).toBe(47);
    expect(parseGermanNumberPhrase('acht und sechzig')).toBe(68);
    expect(parseGermanNumberPhrase('einhundertfünfunddreißig')).toBe(135);
    expect(parseGermanNumberPhrase('zweihundertvierzig')).toBe(240);
    expect(parseGermanNumberPhrase('eintausend')).toBe(1000);
    expect(parseGermanNumberPhrase('Patient')).toBeNull();
  });

  it('normalizes spoken vitals, decimals, units and age in clinical context', () => {
    const out = runMedicalPostProcess(
      'Der achtundsechzig-jährige Patient hat Blutdruck einhundertfünfunddreißig zu fünfundachtzig Millimeter Quecksilbersäule Komma Herzfrequenz zweiundsiebzig pro Minute Komma Metoprolol siebenundvierzig Komma fünf Milligramm eins null eins Punkt'
    );
    expect(out.formattedText).toContain('68-jährige');
    expect(out.formattedText).toContain('RR 135/85 mmHg');
    expect(out.formattedText).toContain('HF 72/min');
    expect(out.formattedText).toContain('Metoprolol 47,5 mg 1-0-1.');
  });

  it('normalizes narrative German medication schedules into clinical 1-0-1 notation', () => {
    const res1 = applyGermanClinicalItn('Apixaban fünf Milligramm morgens eine, abends eine.');
    expect(res1.text).toBe('Apixaban 5 Milligramm 1-0-1.');

    const res2 = applyGermanClinicalItn('Bisoprolol morgens eine halbe, abends eine.');
    expect(res2.text).toBe('Bisoprolol 0,5-0-1.');

    const res3 = applyGermanClinicalItn('Metamizol morgens eins, mittags eins, abends eins, zur Nacht eins.');
    expect(res3.text).toBe('Metamizol 1-1-1-1.');
  });

  it('never turns ordinary German articles ("ein Patient", "eine Pneumonie") into digits', () => {
    const res = applyGermanClinicalItn('Ein Patient hat eine akute Pneumonie und ein leichtes Fieber.');
    expect(res.text).toBe('Ein Patient hat eine akute Pneumonie und ein leichtes Fieber.');
  });
});
