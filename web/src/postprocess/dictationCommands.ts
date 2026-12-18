/**
 * Deterministic German clinical dictation & editing command processor.
 * Uses strict Unicode word boundaries so compound words like
 * "Schmerzpunkt", "Zeitpunkt", "Anhaltspunkt", "Mittelpunkt", "Standpunkt"
 * are NEVER corrupted into punctuation.
 *
 * Supports formatting, structure, headings, and sequential editing commands
 * ("Lösch das", "Letzten Satz löschen", "Zeile löschen", "Alles löschen")
 * across multi-segment dictations.
 */

const SECTION_HEADINGS = [
  'Anamnese',
  'Befund',
  'Aufnahmebefund',
  'Untersuchungsbefund',
  'Klinischer Befund',
  'Körperlicher Befund',
  'Diagnose',
  'Diagnosen',
  'Nebendiagnosen',
  'Vorerkrankungen',
  'Allergien',
  'Therapie',
  'Medikation',
  'Entlassungsmedikation',
  'Verlauf',
  'Procedere',
  'Epikrise',
  'Zusammenfassung',
  'Beurteilung',
  'Empfehlung',
  'Empfehlungen',
  'Fragestellung',
  'Indikation',
  'Labor',
];

const LETTER_CLASS = 'A-Za-zÄÖÜäöüß0-9';

function standaloneWordPattern(phrase: string): RegExp {
  // Match phrase only when NOT immediately preceded or followed by a German letter/digit
  return new RegExp(`(?<![${LETTER_CLASS}])${phrase}(?![${LETTER_CLASS}])`, 'gi');
}

export interface DictationCommandGuideGroup {
  title: string;
  items: { spoken: string; effect: string }[];
}

export const DICTATION_COMMAND_GROUPS: DictationCommandGuideGroup[] = [
  {
    title: 'Formatierung & Zeilen',
    items: [
      { spoken: 'Neue Zeile / Zeilenumbruch', effect: 'Zeilenumbruch' },
      { spoken: 'Neuer Absatz / Absatz', effect: 'Leerzeile' },
      { spoken: 'Aufzählung / Spiegelstrich', effect: 'Neuer Listenpunkt (- )' },
      { spoken: 'Punkt · Komma · Doppelpunkt', effect: '. , :' },
      { spoken: 'Fragezeichen · Ausrufezeichen', effect: '? !' },
      { spoken: 'Klammer auf / Klammer zu', effect: '( )' },
    ],
  },
  {
    title: 'Korrektur & Löschen',
    items: [
      { spoken: 'Lösch das / Streich das / Rückgängig', effect: 'Löscht letztes Wort' },
      { spoken: 'Letzten Satz löschen / Satz löschen', effect: 'Löscht letzten Satz' },
      { spoken: 'Zeile löschen / Letzte Zeile löschen', effect: 'Löscht aktuelle Zeile' },
      { spoken: 'Alles löschen / Dokument leeren', effect: 'Leert bisherigen Text' },
    ],
  },
  {
    title: 'Arztbrief-Überschriften',
    items: [
      { spoken: 'Überschrift Anamnese', effect: 'Anamnese:' },
      { spoken: 'Überschrift Befund', effect: 'Befund:' },
      { spoken: 'Überschrift Diagnose / Diagnosen', effect: 'Diagnose:' },
      { spoken: 'Überschrift Medikation / Therapie', effect: 'Medikation:' },
      { spoken: 'Überschrift Beurteilung / Procedere', effect: 'Procedere:' },
      { spoken: 'Überschrift Verlauf / Empfehlung', effect: 'Empfehlung:' },
    ],
  },
];

export interface DictationCommandResult {
  text: string;
  commandsApplied: number;
}

const EDIT_COMMAND_RE = new RegExp(
  `(?<![${LETTER_CLASS}])(` +
    `alles\\s+l[öo]schen|text\\s+l[öo]schen|dokument\\s+leeren|` +
    `(?:letzten|diesen)?\\s*satz\\s+l[öo]schen|` +
    `(?:letzte|diese)?\\s*zeile\\s+l[öo]schen|` +
    `letztes\\s+wort\\s+l[öo]schen|wort\\s+l[öo]schen|` +
    `l[öo]sche?\\s+das|streiche?\\s+das|r[üu]ckg[äa]ngig` +
    `)(?![${LETTER_CLASS}])[ \\t]*[.!?]*`,
  'gi'
);

function removeLastWord(prefix: string): string {
  const trimmed = prefix.replace(/[ \t.,;:!?]+$/, '');
  if (!trimmed) return '';
  // If we hit a newline directly, remove the newline
  if (trimmed.endsWith('\n')) {
    return trimmed.slice(0, -1);
  }
  // Remove last token (word or hyphenated token) on the current line
  return trimmed.replace(/[^\s\n]+$/, '').replace(/[ \t]+$/, '');
}

function removeLastSentence(prefix: string): string {
  const trimmed = prefix.replace(/[ \t]+$/, '');
  if (!trimmed) return '';
  // Ignore a single trailing sentence terminator belonging to the sentence being deleted
  const withoutOwnEnd = trimmed.replace(/[.!?]+$/, '').replace(/[ \t]+$/, '');
  if (!withoutOwnEnd) return '';
  const match = withoutOwnEnd.match(/^([\s\S]*?(?:[.!?]\s+|\n+))[^\n.!?]+$/);
  if (match) {
    return match[1].replace(/[ \t]+$/, '');
  }
  return '';
}

function removeLastLine(prefix: string): string {
  const trimmed = prefix.replace(/\n+$/, '');
  if (!trimmed) return '';
  const idx = trimmed.lastIndexOf('\n');
  if (idx === -1) return '';
  return trimmed.slice(0, idx);
}

function applySequentialEditCommands(input: string): { text: string; editsApplied: number } {
  let result = '';
  let lastIndex = 0;
  let editsApplied = 0;

  EDIT_COMMAND_RE.lastIndex = 0;
  let match: RegExpExecArray | null;
  while ((match = EDIT_COMMAND_RE.exec(input)) !== null) {
    result += input.slice(lastIndex, match.index);
    const cmd = match[1].toLowerCase().replace(/\s+/g, ' ').trim();
    editsApplied += 1;

    if (cmd.includes('alles') || cmd.includes('text löschen') || cmd.includes('text loschen') || cmd.includes('dokument leeren')) {
      result = '';
    } else if (cmd.includes('satz')) {
      result = removeLastSentence(result);
    } else if (cmd.includes('zeile')) {
      result = removeLastLine(result);
    } else {
      result = removeLastWord(result);
    }

    lastIndex = EDIT_COMMAND_RE.lastIndex;
    const upcoming = input.slice(lastIndex);
    if (result && !/[\s\n]$/.test(result) && upcoming && !/^[\s\n.,:;!?]/.test(upcoming)) {
      result += ' ';
    }
  }

  result += input.slice(lastIndex);
  return { text: result, editsApplied };
}

export function applyDictationCommands(input: string): DictationCommandResult {
  if (!input.trim()) {
    return { text: '', commandsApplied: 0 };
  }

  let text = input;
  let commandsApplied = 0;

  const replaceCounted = (pattern: RegExp, replacer: string | ((...args: string[]) => string)) => {
    text = text.replace(pattern, (...args: string[]) => {
      commandsApplied += 1;
      return typeof replacer === 'function' ? replacer(...args) : replacer;
    });
  };

  // 1. Arztbrief section headings: "Überschrift Anamnese" -> "\n\nAnamnese:\n"
  const headingUnion = SECTION_HEADINGS.map((h) => h.replace(/\s+/g, '\\s+')).join('|');
  replaceCounted(
    new RegExp(`(?<![${LETTER_CLASS}])(?:Überschrift|Abschnitt)\\s+(${headingUnion})\\s*:?(?![${LETTER_CLASS}])`, 'gi'),
    (_full, heading: string) => {
      const normalized = heading.replace(/\s+/g, ' ').toLowerCase();
      const canonical =
        SECTION_HEADINGS.find((h) => h.toLowerCase() === normalized) ?? heading;
      return `\n\n${canonical}:\n`;
    }
  );

  // 2. Structural commands (multi-word first so "neuer Absatz" beats "Absatz")
  replaceCounted(standaloneWordPattern('neuer\\s+Absatz'), '\n\n');
  replaceCounted(standaloneWordPattern('neuen\\s+Absatz'), '\n\n');
  replaceCounted(standaloneWordPattern('Absatz'), '\n\n');
  replaceCounted(standaloneWordPattern('neue\\s+Zeile'), '\n');
  replaceCounted(standaloneWordPattern('Zeilenumbruch'), '\n');
  replaceCounted(standaloneWordPattern('Aufz[äa]hlung|Spiegelstrich|Listenpunkt|neuer\\s+Punkt'), '\n- ');

  // 3. Brackets & Quotes
  replaceCounted(standaloneWordPattern('Klammer\\s+auf'), ' (');
  replaceCounted(standaloneWordPattern('Klammer\\s+zu'), ') ');
  replaceCounted(standaloneWordPattern('Anf[üu]hrungszeichen\\s+auf'), ' „');
  replaceCounted(standaloneWordPattern('Anf[üu]hrungszeichen\\s+zu'), '“ ');

  // 4. Punctuation commands (strictly standalone, protecting Komposita!)
  // Special guard: do NOT replace "Komma" when sandwiched between digits like "38 Komma 4"
  replaceCounted(
    new RegExp(`(?<!\\d\\s+)(?<![${LETTER_CLASS}])Komma(?![${LETTER_CLASS}])(?!\\s+\\d)`, 'gi'),
    ','
  );
  replaceCounted(standaloneWordPattern('Doppelpunkt'), ':');
  replaceCounted(standaloneWordPattern('Semikolon'), ';');
  replaceCounted(standaloneWordPattern('Strichpunkt'), ';');
  replaceCounted(standaloneWordPattern('Fragezeichen'), '?');
  replaceCounted(standaloneWordPattern('Ausrufezeichen'), '!');
  replaceCounted(standaloneWordPattern('Bindestrich'), '-');
  replaceCounted(standaloneWordPattern('Schrägstrich'), '/');
  replaceCounted(standaloneWordPattern('Punkt'), '.');

  // 5. Sequential editing & deletion commands ("Lösch das", "Letzten Satz löschen", "Zeile löschen", "Alles löschen")
  const edited = applySequentialEditCommands(text);
  text = edited.text;
  commandsApplied += edited.editsApplied;

  // 6. Clean whitespace around punctuation and newlines
  text = text
    // Remove space before closing punctuation
    .replace(/[ \t]+([.,:;!?])/g, '$1')
    // Remove space immediately after '(' or '„', or before ')' or '“'
    .replace(/\([ \t]+/g, '(')
    .replace(/[ \t]+\)/g, ')')
    .replace(/„[ \t]+/g, '„')
    .replace(/[ \t]+“/g, '“')
    // Ensure a space after punctuation when followed by a word (but keep decimals like 38,4 or 1.2)
    .replace(/([.,:;!?])([A-Za-zÄÖÜäöüß])/g, '$1 $2')
    // Avoid duplicate punctuation from ASR + dictated command (e.g. ".." or ",.")
    .replace(/([.,:;!?])\s*\1+/g, '$1')
    .replace(/,\./g, '.')
    // Clean spaces around slashes
    .replace(/[ \t]*\/[ \t]*/g, '/')
    // Clean spaces around newlines while keeping bullet "- " intact
    .replace(/[ \t]*\n[ \t]*/g, '\n')
    .replace(/:\n{2,}-\s*/g, ':\n- ')
    .replace(/\n-\s*/g, '\n- ')
    .replace(/\n{3,}/g, '\n\n')
    .replace(/[ \t]{2,}/g, ' ')
    .trim();

  // 7. Capitalize first letter of text, after sentence endings (. ! ?) and after newlines / bullets
  text = capitalizeSentenceStarts(text);

  return { text, commandsApplied };
}

function capitalizeSentenceStarts(input: string): string {
  if (!input) return input;
  // Capitalize very first letter
  let out = input.replace(/^([a-zäöüß])/, (m) => m.toUpperCase());
  // Capitalize after '.', '!', '?' + whitespace or newline or bullet (skip common abbreviations like "Z. n." / "V. a.")
  out = out.replace(/([.!?]\s+|\n+(?:-\s+)?|^-\s+)([a-zäöüß])/g, (match, sep: string, ch: string, offset: number) => {
    const prefix = out.slice(Math.max(0, offset - 3), offset + 1);
    if (/(?:^|\s)[A-Za-zÄÖÜäöü]\.$/.test(prefix) && sep === '. ') {
      return match;
    }
    return `${sep}${ch.toUpperCase()}`;
  });
  return out;
}
