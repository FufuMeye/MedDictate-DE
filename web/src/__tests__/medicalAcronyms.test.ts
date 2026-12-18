import { describe, expect, it } from 'vitest';
import { applyMedicalAcronyms } from '../postprocess/medicalAcronyms';
import { runMedicalPostProcess } from '../postprocess/pipeline';

describe('applyMedicalAcronyms', () => {
  it('normalizes NSTEMI and STEMI phonetic ASR variants', () => {
    expect(applyMedicalAcronyms('Verdacht auf Enstemi ohne ST-Hebung.').text).toBe(
      'Verdacht auf NSTEMI ohne ST-Hebung.'
    );
    expect(applyMedicalAcronyms('V. a. Enstämie, kein SDEMI und keine Stemie.').text).toBe(
      'V. a. NSTEMI, kein STEMI und keine STEMI.'
    );
    expect(applyMedicalAcronyms('Z. n. N-Stemi und Hinterwand-Stemi.').text).toBe(
      'Z. n. NSTEMI und Hinterwand-STEMI.'
    );
    expect(applyMedicalAcronyms('Akuter Stemmi mit Troponinanstieg.').text).toBe(
      'Akuter STEMI mit Troponinanstieg.'
    );
    expect(applyMedicalAcronyms('Diagnose N S T E M I bei K H K.').text).toBe(
      'Diagnose NSTEMI bei KHK.'
    );
  });

  it('normalizes cardiology, pulmonology, lab, and imaging acronyms', () => {
    expect(
      applyMedicalAcronyms(
        'Bekannte Hefref, Copd, p A V K, N T pro B N P erhöht, Hb A eins c 7,2 Prozent.'
      ).text
    ).toBe('Bekannte HFrEF, COPD, pAVK, NT-proBNP erhöht, HbA1c 7,2 Prozent.');

    expect(
      applyMedicalAcronyms('Nach Tawi, E R C P und c M R T Ausschluss L A E und T V T.').text
    ).toBe('Nach TAVI, ERCP und cMRT Ausschluss LAE und TVT.');

    expect(
      applyMedicalAcronyms('Labor: e g f r, a p t t, C K M B, C R P und M R S A negativ.').text
    ).toBe('Labor: eGFR, aPTT, CK-MB, CRP und MRSA negativ.');
  });

  it('protects everyday German words from false acronym conversion', () => {
    const res = applyMedicalAcronyms('Der Patient trank eine Tasse Tee und lag auf dem Sofa.');
    expect(res.text).toBe('Der Patient trank eine Tasse Tee und lag auf dem Sofa.');
    expect(res.replacements).toBe(0);
  });

  it('integrates acronyms cleanly into the full clinical post-processing pipeline', () => {
    const out = runMedicalPostProcess(
      'Überschrift Diagnose Endstemi bei bekannter K H K Neue Zeile Aufzählung Hefref unter Doak Punkt'
    );
    expect(out.formattedText).toContain('Diagnose:\nNSTEMI bei bekannter KHK');
    expect(out.formattedText).toContain('- HFrEF unter DOAK.');
  });
});
