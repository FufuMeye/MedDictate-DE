import { describe, expect, it } from 'vitest';
import { applyMedicalLexicon, mergeLexicons } from '../postprocess/medicalLexicon';

describe('medicalLexicon', () => {
  it('corrects common small-model misspellings of German drugs and Komposita', () => {
    const entries = mergeLexicons([]);
    const res = applyMedicalLexicon(
      'Röntgen Thorax ohne Pleura erguss, Therapie mit Apixa Bahn und Panto prazol.',
      entries
    );
    expect(res.text).toBe('Röntgenthorax ohne Pleuraerguss, Therapie mit Apixaban und Pantoprazol.');
    expect(res.replacements).toBe(4);
  });

  it('lets custom clinic rules override defaults cleanly', () => {
    const entries = mergeLexicons([
      { wrong: 'Kardio Konsil', correct: 'Kardiologisches Konsil', category: 'Klinik' },
    ]);
    const res = applyMedicalLexicon('Bitte Kardio Konsil anmelden.', entries);
    expect(res.text).toBe('Bitte Kardiologisches Konsil anmelden.');
  });
});
