import { describe, expect, it } from 'vitest';
import {
  extractTemplateSlots,
  parseDictationToSlotValues,
  renderTemplateLetter,
  STARTER_LETTER_TEMPLATES,
} from '../letter/templateSlotParser';

describe('templateSlotParser', () => {
  it('extracts both [Slot] and {{Slot}} placeholders while preserving unique keys and kinds', () => {
    const custom = `Klinikbrief\n\nDiagnosen:\n[Diagnosen]\n\nAnamnese:\n{{Anamnese}}\n\nBefund:\n[Befund]\n\nEigener Block:\n[OP-Besonderheiten]`;
    const slots = extractTemplateSlots(custom);
    expect(slots.map((s) => s.key)).toEqual(['Diagnosen', 'Anamnese', 'Befund', 'OP-Besonderheiten']);
    expect(slots[0].kind).toBe('diagnosen');
    expect(slots[1].kind).toBe('anamnese');
    expect(slots[2].kind).toBe('befund');
    expect(slots[2].preferDeterministic).toBe(true);
    expect(slots[3].kind).toBe('custom');
  });

  it('renders template preserving 100 % of fixed house-style framing', () => {
    const tpl = 'Sehr geehrte Kolleginnen,\n\nDiagnose: [Diagnosen]\nTherapie: [Procedere]\n\nViele Grüße';
    const out = renderTemplateLetter(tpl, {
      Diagnosen: 'NSTEMI bei bekannter KHK',
      Procedere: 'Koronarangiografie ambulant kontrollieren',
    });
    expect(out).toBe(
      'Sehr geehrte Kolleginnen,\n\nDiagnose: NSTEMI bei bekannter KHK\nTherapie: Koronarangiografie ambulant kontrollieren\n\nViele Grüße'
    );
  });

  it('distributes structured dictated notes across matching template slots', () => {
    const slots = extractTemplateSlots(STARTER_LETTER_TEMPLATES[0].body);
    const dictated = `Diagnosen:
NSTEMI bei 2-Gefäß-KHK

Anamnese:
Seit gestern Abend retrosternaler Druckschmerz.

Medikation:
Metoprolol 47,5 mg 1-0-1

Procedere:
Hausärztliche Kontrolle in 7 Tagen.`;

    const mapped = parseDictationToSlotValues(dictated, slots);
    expect(mapped['Diagnosen']).toBe('NSTEMI bei 2-Gefäß-KHK');
    expect(mapped['Anamnese']).toBe('Seit gestern Abend retrosternaler Druckschmerz.');
    expect(mapped['Medikation']).toBe('Metoprolol 47,5 mg 1-0-1');
    expect(mapped['Procedere']).toBe('Hausärztliche Kontrolle in 7 Tagen.');
  });

  it('routes unstructured notes safely into the primary narrative slot without dropping text', () => {
    const slots = extractTemplateSlots(STARTER_LETTER_TEMPLATES[0].body);
    const mapped = parseDictationToSlotValues('Pat. 66 J., Dyspnoe seit 3 Tagen, kein Fieber.', slots);
    expect(mapped['Anamnese']).toBe('Pat. 66 J., Dyspnoe seit 3 Tagen, kein Fieber.');
  });
});
