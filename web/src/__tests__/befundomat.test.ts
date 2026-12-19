import { describe, expect, it } from 'vitest';
import {
  composeBefundomatText,
  composeVitalsText,
  computeGcsTotal,
  createInitialBefundomatState,
} from '../letter/befundomatData';

describe('Mini-Befundomat', () => {
  it('generates clean German normal findings by default for internal medicine', () => {
    const state = createInitialBefundomatState();
    const text = composeBefundomatText(state);
    expect(text).toContain('Cor: Herztöne rein, rhythmisch, normofrequent');
    expect(text).toContain('Pulmo: Seitengleich belüftet, vesikuläres Atemgeräusch beidseits');
    expect(text).toContain('Abdomen: Bauchdecke weich, keine Abwehrspannung');
  });

  it('resolves contradictions when pathology chips are toggled', () => {
    const state = createInitialBefundomatState();
    state.selectedPathologies = {
      cor: ['cor-systolic'],
      pulmo: ['pulmo-rgs-wet'],
      extremities: ['ext-edema-pos'],
    };
    const text = composeBefundomatText(state);

    // Selected pathologies appear
    expect(text).toContain('Systolikum mit Punctum maximum');
    expect(text).toContain('feuchte Rasselgeräusche basal beidseits');
    expect(text).toContain('eindrückbare Unterschenkelödeme beidseits');

    // Contradictory normal clauses are suppressed automatically!
    expect(text).not.toContain('keine pathologischen Herzgeräusche');
    expect(text).not.toContain('keine pathologischen Nebengeräusche');
    expect(text).not.toContain('keine peripheren Ödeme');
  });

  it('computes Glasgow Coma Scale and formats vitals cleanly', () => {
    const state = createInitialBefundomatState();
    state.gcs = { enabled: true, eyes: 3, verbal: 4, motor: 6 };
    expect(computeGcsTotal(state.gcs)).toBe(13);
    expect(composeBefundomatText(state)).toContain('GCS 13/15 (Augen 3, Verbal 4, Motorik 6)');

    const vitals = composeVitalsText({
      rrSys: '135',
      rrDia: '85',
      hf: '72',
      spo2: '98',
      temp: '36.8',
      af: '14',
    });
    expect(vitals).toBe('RR 135/85 mmHg, HF 72/min, SpO2 98 %, Temperatur 36,8 °C, AF 14/min.');
  });
});
