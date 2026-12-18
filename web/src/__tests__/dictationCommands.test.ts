import { describe, expect, it } from 'vitest';
import commandCases from '../../../eval/dictation_command_cases.json';
import { applyDictationCommands } from '../postprocess/dictationCommands';

describe('applyDictationCommands', () => {
  for (const tc of commandCases.cases) {
    it(tc.name, () => {
      const res = applyDictationCommands(tc.input);
      expect(res.text).toBe(tc.expected);
    });
  }

  it('does not corrupt German compound words containing Punkt or Komma', () => {
    const res = applyDictationCommands(
      'Der Standpunkt und der Mittelpunkt des Schmerzpunkts sowie der Anhaltspunkt bleiben bestehen Punkt'
    );
    expect(res.text).toBe(
      'Der Standpunkt und der Mittelpunkt des Schmerzpunkts sowie der Anhaltspunkt bleiben bestehen.'
    );
  });

  it('preserves spoken decimals like 38 Komma 4 without turning them into comma-space', () => {
    const res = applyDictationCommands('Temperatur 38 Komma 4 Grad Punkt');
    expect(res.text).toBe('Temperatur 38 Komma 4 Grad.');
  });

  it('supports editing commands (Lösch das, Letzten Satz löschen, Zeile löschen, Alles löschen)', () => {
    expect(applyDictationCommands('Patient hat Fieber Lösch das Schüttelfrost Punkt').text).toBe(
      'Patient hat Schüttelfrost.'
    );
    expect(applyDictationCommands('Erster Satz. Zweiter falscher Satz. Letzten Satz löschen Dritter Satz.').text).toBe(
      'Erster Satz. Dritter Satz.'
    );
    expect(applyDictationCommands('Zeile eins Neue Zeile Falsche Zeile Zeile löschen Neue Zeile Zeile zwei').text).toBe(
      'Zeile eins\nZeile zwei'
    );
    expect(applyDictationCommands('Alter Befund mit Fehlern Alles löschen Neuer Befund unauffällig Punkt').text).toBe(
      'Neuer Befund unauffällig.'
    );
  });

  it('supports bullet points (Aufzählung / Spiegelstrich)', () => {
    expect(
      applyDictationCommands('Überschrift Diagnosen Aufzählung Hypertonie Aufzählung Diabetes Punkt').text
    ).toBe('Diagnosen:\n- Hypertonie\n- Diabetes.');
  });
});
