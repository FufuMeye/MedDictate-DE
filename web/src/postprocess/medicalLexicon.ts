import defaultLexiconData from './defaultLexicon.json';

export interface LexiconEntry {
  wrong: string;
  correct: string;
  category?: string;
}

const STORAGE_KEY = 'meddictate_de_custom_lexicon_v1';
const LETTER_CLASS = 'A-Za-zÄÖÜäöüß0-9';

export function getDefaultLexicon(): LexiconEntry[] {
  return defaultLexiconData.entries.map((entry) => ({ ...entry }));
}

export function loadCustomLexicon(): LexiconEntry[] {
  if (typeof localStorage === 'undefined') return [];
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    if (!raw) return [];
    const parsed = JSON.parse(raw);
    if (!Array.isArray(parsed)) return [];
    return parsed.filter(
      (item): item is LexiconEntry =>
        typeof item === 'object' &&
        item !== null &&
        typeof item.wrong === 'string' &&
        typeof item.correct === 'string' &&
        item.wrong.trim().length > 0 &&
        item.correct.trim().length > 0
    );
  } catch {
    return [];
  }
}

export function saveCustomLexicon(entries: LexiconEntry[]): void {
  if (typeof localStorage === 'undefined') return;
  localStorage.setItem(STORAGE_KEY, JSON.stringify(entries));
}

export function mergeLexicons(customEntries: LexiconEntry[]): LexiconEntry[] {
  const byWrong = new Map<string, LexiconEntry>();
  for (const entry of getDefaultLexicon()) {
    byWrong.set(entry.wrong.toLowerCase(), entry);
  }
  for (const entry of customEntries) {
    byWrong.set(entry.wrong.toLowerCase(), entry);
  }
  // Longer multi-word phrases first so specific matches win over partial matches
  return Array.from(byWrong.values()).sort((a, b) => b.wrong.length - a.wrong.length);
}

function escapeRegExp(str: string): string {
  return str.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
}

export function applyMedicalLexicon(
  input: string,
  entries: LexiconEntry[]
): { text: string; replacements: number } {
  if (!input.trim() || entries.length === 0) {
    return { text: input, replacements: 0 };
  }

  let text = input;
  let replacements = 0;

  for (const entry of entries) {
    const wrong = entry.wrong.trim();
    const correct = entry.correct.trim();
    if (!wrong || !correct || wrong === correct) continue;

    const pattern = new RegExp(
      `(?<![${LETTER_CLASS}])${escapeRegExp(wrong)}(?![${LETTER_CLASS}])`,
      'gi'
    );
    text = text.replace(pattern, () => {
      replacements += 1;
      return correct;
    });
  }

  return { text, replacements };
}
