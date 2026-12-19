/**
 * Custom Arztbrief Template & Slot Engine (100 % client-side, deterministic).
 *
 * Allows clinicians to paste ANY clinic letter template using `[Platzhalter]` or
 * `{{Platzhalter}}` markers. Fixed framing (letterhead, salutation, headings,
 * house style, sign-off) is preserved byte-for-byte while only dynamic slots
 * are filled — either deterministically (Befundomat / Diktat) or via the
 * section-by-section Browser SLM loop in Phase 2.
 */

export type SlotKind =
  | 'diagnosen'
  | 'anamnese'
  | 'vitalwerte'
  | 'befund'
  | 'diagnostik'
  | 'verlauf'
  | 'medikation'
  | 'procedere'
  | 'custom';

export interface ParsedSlot {
  /** Normalized unique slot key (e.g. "Anamnese") */
  key: string;
  /** Exact placeholder token in the template (e.g. "[Anamnese]") */
  token: string;
  /** Semantic clinical section type */
  kind: SlotKind;
  /** Whether deterministic assembly is recommended over free SLM generation */
  preferDeterministic: boolean;
}

export interface LetterTemplate {
  id: string;
  name: string;
  specialty: string;
  isCustom?: boolean;
  body: string;
}

export const CUSTOM_TEMPLATES_STORAGE_KEY = 'meddictate-custom-letter-templates-v1';

const SLOT_TOKEN_RE = /(?:\[\s*([A-Za-zÄÖÜäöüß0-9_/\-&,. ]{2,48})\s*\]|\{\{\s*([A-Za-zÄÖÜäöüß0-9_/\-&,. ]{2,48})\s*\}\})/g;

export function inferSlotKind(label: string): SlotKind {
  const n = label.trim().toLowerCase();
  if (/diagnos|nebendiagnos|arbeitsdiagnos/.test(n)) return 'diagnosen';
  if (/anamnese|vorgeschichte|leitsymptom|fragestellung|indikation/.test(n)) return 'anamnese';
  if (/vital|parameter/.test(n)) return 'vitalwerte';
  if (/befund|status|wund|untersuchung/.test(n)) return 'befund';
  if (/diagnostik|labor|ekg|bildgebung|sonografie|röntgen|ct|mrt/.test(n)) return 'diagnostik';
  if (/verlauf|epikrise|therapie|eingriff|operation|op-bericht|beurteilung|zusammenfassung/.test(n)) {
    return 'verlauf';
  }
  if (/medikation|medikament|arznei/.test(n)) return 'medikation';
  if (/procedere|empfehlung|nachsorge|wiedervorstellung|weiterbehandlung/.test(n)) return 'procedere';
  return 'custom';
}

export function extractTemplateSlots(templateBody: string): ParsedSlot[] {
  const seen = new Set<string>();
  const slots: ParsedSlot[] = [];

  SLOT_TOKEN_RE.lastIndex = 0;
  let match: RegExpExecArray | null;
  while ((match = SLOT_TOKEN_RE.exec(templateBody)) !== null) {
    const rawLabel = (match[1] ?? match[2] ?? '').trim();
    if (!rawLabel) continue;
    const dedupeKey = rawLabel.toLowerCase();
    if (seen.has(dedupeKey)) continue;
    seen.add(dedupeKey);

    const kind = inferSlotKind(rawLabel);
    const preferDeterministic =
      kind === 'diagnosen' || kind === 'befund' || kind === 'vitalwerte' || kind === 'medikation';

    slots.push({
      key: rawLabel,
      token: match[0],
      kind,
      preferDeterministic,
    });
  }
  return slots;
}

export const STARTER_LETTER_TEMPLATES: LetterTemplate[] = [
  {
    id: 'innere-entlassung',
    name: 'Entlassungsbrief (Innere / Kardiologie)',
    specialty: 'Innere Medizin',
    body: `Sehr geehrte Kolleginnen und Kollegen,

wir berichten über die stationäre Behandlung Ihres oben genannten Patienten.

Diagnosen:
[Diagnosen]

Anamnese:
[Anamnese]

Vitalparameter bei Aufnahme:
[Vitalparameter]

Körperlicher Aufnahmebefund:
[Befund]

Diagnostik und Labor:
[Diagnostik]

Therapie und Verlauf:
[Verlauf]

Entlassungsmedikation:
[Medikation]

Procedere und Empfehlungen:
[Procedere]

Mit freundlichen kollegialen Grüßen`,
  },
  {
    id: 'zna-kurzbrief',
    name: 'Notaufnahme-Kurzbrief (ZNA)',
    specialty: 'Notaufnahme',
    body: `Sehr geehrte Kolleginnen und Kollegen,

wir berichten über die notfallmäßige Vorstellung in unserer Zentralen Notaufnahme.

Leitsymptom und Anamnese:
[Anamnese]

Vitalparameter:
[Vitalparameter]

Körperlicher Befund:
[Befund]

Akutdiagnostik:
[Diagnostik]

Arbeitsdiagnose:
[Diagnosen]

Akuttherapie und weiteres Procedere:
[Procedere]

Mit freundlichen kollegialen Grüßen`,
  },
  {
    id: 'chirurgie-bericht',
    name: 'Chirurgischer / Postoperativer Kurzbericht',
    specialty: 'Chirurgie',
    body: `Sehr geehrte Kolleginnen und Kollegen,

wir berichten über die stationäre chirurgische Behandlung Ihres Patienten.

Diagnosen:
[Diagnosen]

Durchgeführter Eingriff:
[Eingriff]

Anamnese:
[Anamnese]

Befund und Wundstatus:
[Befund]

Postoperativer Verlauf:
[Verlauf]

Entlassungsmedikation:
[Medikation]

Nachsorge und Empfehlungen:
[Procedere]

Mit freundlichen kollegialen Grüßen`,
  },
  {
    id: 'ambulanz-konsil',
    name: 'Ambulanz- / Konsilbericht',
    specialty: 'Ambulanz',
    body: `Sehr geehrte Kolleginnen und Kollegen,

vielen Dank für die Mitbeurteilung Ihres Patienten.

Fragestellung und Anamnese:
[Anamnese]

Untersuchungsbefund:
[Befund]

Beurteilung:
[Beurteilung]

Therapieempfehlung:
[Procedere]

Mit freundlichen kollegialen Grüßen`,
  },
];

export interface RenderTemplateOptions {
  /** If true, keeps placeholders visible when empty; otherwise omits empty line/shows "—" */
  keepEmptyPlaceholders?: boolean;
}

/**
 * Replaces every slot token in `templateBody` with the user's or SLM's slot text,
 * keeping all fixed framing (salutation, headings, sign-off) 100 % intact.
 */
export function renderTemplateLetter(
  templateBody: string,
  slotValues: Record<string, string>,
  options: RenderTemplateOptions = {}
): string {
  const lowerLookup = new Map<string, string>();
  for (const [k, v] of Object.entries(slotValues)) {
    lowerLookup.set(k.trim().toLowerCase(), v.trim());
  }

  const rendered = templateBody.replace(SLOT_TOKEN_RE, (fullMatch, g1?: string, g2?: string) => {
    const label = (g1 ?? g2 ?? '').trim();
    const val = lowerLookup.get(label.toLowerCase()) ?? '';
    if (val) return val;
    return options.keepEmptyPlaceholders ? fullMatch : '—';
  });

  return rendered.replace(/\n{3,}/g, '\n\n').trim();
}

const HEADING_LINE_RE =
  /^\s*(Diagnosen?|Nebendiagnosen?|Arbeitsdiagnose|Anamnese|Vorgeschichte|Leitsymptom|Fragestellung|Vitalparameter|Vitalwerte|Aufnahmebefund|Untersuchungsbefund|Körperlicher Befund|Klinischer Befund|Befund|Wundstatus|Diagnostik|Labor|Eingriff|Operation|Therapie(?:\s+und\s+Verlauf)?|Verlauf|Epikrise|Beurteilung|Zusammenfassung|Entlassungsmedikation|Medikation|Procedere|Empfehlungen?|Nachsorge)\s*:\s*(.*)$/i;

/**
 * Distributes a dictated or pasted clinical note into the matching slots of a template.
 * Recognizes German clinical section headings ("Diagnosen:", "Anamnese:", "Medikation:", ...)
 * as produced by our dictation command processor, and routes unstructured text safely into
 * the primary narrative slot so nothing is lost.
 */
export function parseDictationToSlotValues(
  inputText: string,
  slots: ParsedSlot[]
): Record<string, string> {
  const result: Record<string, string> = {};
  if (!inputText.trim() || slots.length === 0) return result;

  const findSlotForKind = (kind: SlotKind, rawHeading?: string): ParsedSlot | undefined => {
    if (rawHeading) {
      const exact = slots.find((s) => s.key.toLowerCase() === rawHeading.toLowerCase());
      if (exact) return exact;
    }
    return slots.find((s) => s.kind === kind);
  };

  const lines = inputText.replace(/\r\n/g, '\n').split('\n');
  let currentSlotKey: string | null = null;
  let matchedAnyHeading = false;
  const buckets = new Map<string, string[]>();

  const pushToBucket = (key: string, text: string) => {
    const trimmed = text.trim();
    if (!trimmed) return;
    const arr = buckets.get(key) ?? [];
    arr.push(trimmed);
    buckets.set(key, arr);
  };

  for (const line of lines) {
    const headingMatch = line.match(HEADING_LINE_RE);
    if (headingMatch) {
      const heading = headingMatch[1].trim();
      const rest = headingMatch[2].trim();
      const kind = inferSlotKind(heading);
      const target = findSlotForKind(kind, heading);
      if (target) {
        matchedAnyHeading = true;
        currentSlotKey = target.key;
        if (rest) pushToBucket(target.key, rest);
        continue;
      }
    }

    if (currentSlotKey) {
      pushToBucket(currentSlotKey, line);
    }
  }

  if (!matchedAnyHeading) {
    const fallback =
      slots.find((s) => s.kind === 'anamnese') ??
      slots.find((s) => s.kind === 'verlauf') ??
      slots[0];
    if (fallback) {
      result[fallback.key] = inputText.trim();
    }
    return result;
  }

  for (const [key, parts] of buckets.entries()) {
    result[key] = parts.join('\n').trim();
  }
  return result;
}

export function loadCustomTemplates(): LetterTemplate[] {
  if (typeof window === 'undefined') return [];
  try {
    const raw = window.localStorage.getItem(CUSTOM_TEMPLATES_STORAGE_KEY);
    if (!raw) return [];
    const parsed = JSON.parse(raw);
    if (!Array.isArray(parsed)) return [];
    return parsed
      .filter(
        (item): item is LetterTemplate =>
          Boolean(item) &&
          typeof item.id === 'string' &&
          typeof item.name === 'string' &&
          typeof item.body === 'string'
      )
      .map((item) => ({
        ...item,
        specialty: typeof item.specialty === 'string' ? item.specialty : 'Eigene Vorlage',
        isCustom: true,
      }));
  } catch {
    return [];
  }
}

export function saveCustomTemplates(templates: LetterTemplate[]): void {
  if (typeof window === 'undefined') return;
  try {
    const onlyCustom = templates.filter((t) => t.isCustom);
    window.localStorage.setItem(CUSTOM_TEMPLATES_STORAGE_KEY, JSON.stringify(onlyCustom));
  } catch {
    // Ignore storage quota errors
  }
}
