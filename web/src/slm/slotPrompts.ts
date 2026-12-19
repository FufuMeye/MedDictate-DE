import type { FactGuardReport } from '../letter/clinicalFactGuard';
import type { ParsedSlot } from '../letter/templateSlotParser';
import type { SlmGenerationMode, SlmModelSpec } from './slmRegistry';

export interface ChatMessage {
  role: 'system' | 'user' | 'assistant';
  content: string;
}

const SLOT_STYLE_HINTS: Record<ParsedSlot['kind'], string> = {
  anamnese:
    'Formuliere 1 bis 3 fließende, sachliche deutsche Sätze im neutralen klinischen Berichtsstil. Nenne KEIN Patientenalter und KEINEN Einweiser, wenn sie nicht explizit in der Eingabe stehen. Erwähne KEINE Allergien oder Vorerkrankungen, die nicht in der Eingabe stehen.',
  verlauf:
    'Formuliere 1 bis 3 fließende, sachliche Sätze im deutschen Arztbrief-Nominalstil (Präteritum) ausschließlich aus den genannten Stichpunkten. Übernimm alle Untersuchungen, Therapien, Zahlen und Dosierungen unverändert.',
  procedere:
    'Formuliere klare, knappe Weiterbehandlungsempfehlungen in 1 bis 3 sachlichen Sätzen oder kurzen Spiegelstrichen für die weiterbehandelnde Praxis.',
  diagnosen:
    'Strukturiere die genannten Diagnosen sauber als knappe Zeilen ohne zusätzliche Diagnosen zu erfinden.',
  diagnostik:
    'Fasse die genannten Untersuchungs- und Laborbefunde präzise im deutschen Klinikstil zusammen. Verändere keine Messwerte oder Einheiten.',
  befund:
    'Formuliere AUSSCHLIESSLICH die in der Eingabe genannten Organsysteme präzise und widerspruchsfrei in klinischer Kopf-bis-Fuß-Reihenfolge (AZ/EZ, Vitalparameter, Kopf/Hals, Cor, Pulmo, Abdomen, Extremitäten, Neurologie). Ergänze KEINE ungenannten Normalbefunde und vertausche niemals rechts/links.',
  vitalwerte:
    'Gib die Vitalparameter knapp und standardisiert wieder (z. B. RR, HF, SpO2, Temperatur).',
  medikation:
    'Gib die genannten Medikamente mit exakt unveränderten Wirkstoffen und Dosierungen übersichtlich wieder.',
  custom:
    'Formuliere den Abschnitt sachlich, knapp und präzise im deutschen medizinischen Arztbriefstil.',
};

/**
 * Deterministically expands ambiguous German ward shorthand before passing raw slot
 * notes to a small browser SLM (e.g., "66 J. m" -> "66-jähriger männlicher Patient",
 * "AG rechts" -> "Atemgeräusch rechts", "RL" -> "Raumluft"). Preserves every number
 * and clinical negation unchanged.
 */
export function normalizeClinicalShorthandForSlm(raw: string): string {
  let out = raw.trim();
  // Age + sex shorthand prevents gender flips in small models
  out = out.replace(/\b(\d{1,3})\s*(?:J\.?|j\.?)\s*,?\s*m\b(?![a-zäöüß])/g, '$1-jähriger männlicher Patient');
  out = out.replace(/\b(\d{1,3})\s*(?:J\.?|j\.?)\s*,?\s*w\b(?![a-zäöüß])/g, '$1-jährige weibliche Patientin');
  // Unambiguous German physical-exam / ward abbreviations
  out = out.replace(/\b(\d{1,3})\s*py\b/gi, 'Nikotinabusus ($1 Packungsjahre)');
  out = out.replace(/\bKoro\b/g, 'Koronarangiographie');
  out = out.replace(/\bAG\s+(rechts|links|beidseits|bds\.?|re\.|li\.|abgeschwächt|aufgehoben|vesikulär)/gi, 'Atemgeräusch $1');
  out = out.replace(/\b(\d{2,3}\s*%)\s+RL\b/g, '$1 unter Raumluft');
  out = out.replace(/\bVHF\b/g, 'Vorhofflimmern');
  out = out.replace(/\bbds\./gi, 'beidseits');
  out = out.replace(/\bRG\b/g, 'Rasselgeräusche');
  return out;
}

export function buildSlotMessages(
  slot: ParsedSlot,
  rawSlotText: string,
  mode: SlmGenerationMode,
  model: SlmModelSpec
): ChatMessage[] {
  const noThinkPrefix = model.disableThinkingStrategy === 'smollm3_system' ? '/no_think\n' : '';
  const preparedInput =
    mode === 'draft' ? normalizeClinicalShorthandForSlm(rawSlotText) : rawSlotText.trim();

  const baseRules =
    mode === 'polish'
      ? [
          'Du bist ein medizinischer Redaktionsassistent für deutsche Arztbriefe.',
          'Aufgabe: Korrigiere ausschließlich Grammatik, Artikel/Kasus, Zeichensetzung und offensichtliche Spracherkennungsfehler im gegebenen Abschnitt.',
          'STRENGE REGELN:',
          '- Erfinde KEINE neuen Befunde, Zahlen, Dosierungen, Diagnosen oder Medikamente.',
          '- Lasse KEINE Zahlen, Dosierungen, Wirkstoffe oder Verneinungen (kein, keine, ohne, Ausschluss, unauffällig) weg.',
          '- Gib NUR den fertigen Abschnittstext ohne Überschrift, ohne Einleitung und ohne Kommentar aus.',
        ].join('\n')
      : [
          'Du bist ein erfahrener deutscher Klinikarzt beim Schreiben eines Arztbriefs.',
          `Aufgabe: Formuliere aus den Stichpunkten den Abschnitt "${slot.key}".`,
          SLOT_STYLE_HINTS[slot.kind],
          'STRENGE REGELN:',
          '- Verwende AUSSCHLIESSLICH die Fakten aus der Eingabe. Erfinde KEINE neuen Zahlen, Vitalwerte, Laborwerte, Diagnosen oder Medikamente.',
          '- Behalte JEDE Zahl, JEDE Dosierung, JEDEN Wirkstoff und JEDE Verneinung (kein, keine, ohne, Ausschluss) exakt bei.',
          '- Gib NUR den reinen Abschnittstext aus – keine Überschrift, keine Anrede, keine Grußformel, keine Floskeln.',
        ].join('\n');

  return [
    { role: 'system', content: `${noThinkPrefix}${baseRules}` },
    {
      role: 'user',
      content: `Abschnitt: ${slot.key}\nEingabe:\n${preparedInput}\n\nAusgabe (${slot.key}):`,
    },
  ];
}

export function buildFactRepairMessages(
  slot: ParsedSlot,
  rawSlotText: string,
  previousOutput: string,
  report: FactGuardReport,
  model: SlmModelSpec
): ChatMessage[] {
  const noThinkPrefix = model.disableThinkingStrategy === 'smollm3_system' ? '/no_think\n' : '';
  const issues: string[] = [];

  if (report.unsupportedNumbers.length > 0) {
    issues.push(`Entferne unbelegte Zahlen/Werte: ${report.unsupportedNumbers.join(', ')}`);
  }
  if (report.droppedNumbers.length > 0) {
    issues.push(`Übernimm diese fehlenden Zahlen exakt aus der Eingabe: ${report.droppedNumbers.join(', ')}`);
  }
  if (report.droppedNegations.length > 0) {
    issues.push(`Stelle unbedingt alle Verneinungen aus der Eingabe wieder her (${report.droppedNegations.join(', ')})`);
  }
  if (report.unsupportedDrugs.length > 0) {
    issues.push(`Entferne nicht belegte Wirkstoffe: ${report.unsupportedDrugs.join(', ')}`);
  }
  if (report.droppedDrugs.length > 0) {
    issues.push(`Übernimm diese fehlenden Wirkstoffe exakt: ${report.droppedDrugs.join(', ')}`);
  }
  if (report.lateralizationFlips.length > 0) {
    issues.push(`Korrigiere die Seitenangabe exakt wie in der Eingabe (${report.lateralizationFlips.join(', ')})`);
  }
  if (report.unsupportedOrgans.length > 0) {
    issues.push(`Entferne nicht untersuchte/nicht genannte Organbefunde: ${report.unsupportedOrgans.join(', ')}`);
  }
  if (report.inventedEntities.length > 0) {
    issues.push(`Entferne vollständig erfundene Diagnosen/Therapien: ${report.inventedEntities.join(', ')}`);
  }
  if (report.expansionOverflow) {
    issues.push('Fasse dich deutlich knapper (maximal 1 bis 2 kurze Sätze) und füge keine zusätzlichen Listenpunkte oder Fakten hinzu');
  }

  return [
    {
      role: 'system',
      content:
        `${noThinkPrefix}Du korrigierst einen einzelnen Arztbrief-Abschnitt strikt nach klinischer Faktentreue. ` +
        'Gib ausschließlich den korrigierten deutschen Abschnittstext ohne Überschrift und ohne Erklärung aus.',
    },
    {
      role: 'user',
      content: [
        `Abschnitt: ${slot.key}`,
        `Original-Eingabe:\n${rawSlotText.trim()}`,
        `Vorheriger Entwurf:\n${previousOutput.trim()}`,
        `Erforderliche Korrekturen:\n- ${issues.join('\n- ')}`,
        `\nKorrigierte Ausgabe (${slot.key}):`,
      ].join('\n\n'),
    },
  ];
}

/**
 * Cleans any residual reasoning tags, chatbot preambles, markdown fences,
 * duplicated section headings, or ungrounded boilerplate patient age prefixes
 * (e.g. "Die 55-jährige Patientin" when no age was present in the input).
 */
export function sanitizeSlmSlotOutput(raw: string, slotKey: string, rawInput?: string): string {
  let out = raw;

  // 1. Strip any <think>...</think> blocks (closed or unclosed)
  out = out.replace(/<think>[\s\S]*?<\/think>/gi, '');
  out = out.replace(/<think>[\s\S]*$/gi, '').trim();

  // 2. Strip markdown code fences
  out = out.replace(/^```(?:text|markdown|md)?\s*/i, '').replace(/\s*```$/i, '').trim();

  // 3. Strip common conversational preambles
  out = out
    .replace(
      /^(?:hier\s+ist\s+der\s+(?:überarbeitete|korrigierte|formulierte)?\s*(?:text|abschnitt|entwurf)\s*:?\s*|gerne[,!.]?\s*[^\n]*:\s*)/i,
      ''
    )
    .trim();

  // 4. Strip duplicated section heading at the start (e.g. "Anamnese:" or "**Anamnese:**")
  const escapedKey = slotKey.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
  out = out.replace(new RegExp(`^(?:\\*{1,2}\\s*)?${escapedKey}\\s*:?(?:\\s*\\*{1,2})?\\s*:?\\s*`, 'i'), '');

  // 5. Strip accidental stray markdown bold markers, outer quotes & normalize excess whitespace
  out = out.replace(/^\*+\s*/, '').replace(/^["„]+|["“]+$/g, '').replace(/\n{3,}/g, '\n\n').trim();

  // 6. Strip hallucinated boilerplate age ("Die 55-jährige Patientin") if that exact age wasn't in rawInput
  if (rawInput) {
    out = out.replace(
      /^(Die|Der)\s+(\d{2,3})-jährige[rn]?\s+(Patientin|Patient)\b/,
      (full, art: string, age: string, noun: string) => {
        const hasExactAge = new RegExp(`\\b${age}\\b`).test(rawInput);
        return hasExactAge ? full : `${art} ${noun}`;
      }
    );
  }

  return out;
}
