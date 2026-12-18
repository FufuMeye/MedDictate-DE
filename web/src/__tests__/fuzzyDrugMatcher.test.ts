import { describe, expect, it } from 'vitest';
import {
  getInnDrugCount,
  matchInnDrugSafe,
  suggestDrugCandidates,
} from '../postprocess/fuzzyDrugMatcher';
import { runMedicalPostProcess } from '../postprocess/pipeline';

describe('LASA-safe German INN drug matcher (Arzneistoffliste V2.0)', () => {
  it('indexes 400+ German INN drug names cleanly', () => {
    expect(getInnDrugCount()).toBeGreaterThan(400);
  });

  it('fixes real phonetic ASR misspellings observed in Phase-2 voice recordings via pipeline', () => {
    const res = runMedicalPostProcess(
      'Entlassungsmedikation: Apicaban 5 mg 1-0-1, Thorazimid 10 mg 1-0-0, Bizoprolol 2,5 mg, Kandasatan 16 mg, Atovastatin 40 mg, Pantopatzol 40 mg, Halloperidol.'
    );
    expect(res.formattedText).toContain('Apixaban');
    expect(res.formattedText).toContain('Torasemid');
    expect(res.formattedText).toContain('Bisoprolol');
    expect(res.formattedText).toContain('Candesartan');
    expect(res.formattedText).toContain('Atorvastatin');
    expect(res.formattedText).toContain('Pantoprazol');
    expect(res.formattedText).toContain('Haloperidol');
  });

  it('NEVER confuses Look-Alike / Sound-Alike (LASA) clinical drug pairs', () => {
    const lasaDrugs = [
      'Cefotaxim',
      'Cefuroxim',
      'Ceftriaxon',
      'Cefazolin',
      'Diazepam',
      'Lorazepam',
      'Clonazepam',
      'Citalopram',
      'Escitalopram',
      'Atorvastatin',
      'Rosuvastatin',
      'Simvastatin',
      'Clopidogrel',
      'Prasugrel',
      'Ticagrelor',
      'Hydromorphon',
      'Oxycodon',
    ];
    for (const drug of lasaDrugs) {
      expect(matchInnDrugSafe(drug)).toBeNull();
    }
  });

  it('NEVER corrupts normal German clinical words into drug names', () => {
    const safeWords = [
      'Patienten',
      'Medikation',
      'Untersuchung',
      'Verlaufskontrolle',
      'Schmerzpunkt',
      'Krankenhaus',
      'Entlassungsmedikation',
      'Retentionsparameter',
      'Elektrolyte',
      'Blutdruck',
      'Herzfrequenz',
    ];
    for (const word of safeWords) {
      expect(matchInnDrugSafe(word)).toBeNull();
    }
  });

  it('enforces hard AMK/ISMP LASA lock against silent auto-swaps while providing 1-click suggestions', () => {
    // Ambiguous LASA typo MUST NOT be silently auto-replaced
    expect(matchInnDrugSafe('Cifroxim')).toBeNull();
    expect(matchInnDrugSafe('Nurazepam')).toBeNull();
    // Instead, 1-click review candidates surface the safe clinical options
    expect(suggestDrugCandidates('Cifroxim', 3)).toContain('Cefuroxim');
    expect(suggestDrugCandidates('Nurazepam', 3)).toContain('Lorazepam');
  });
});
