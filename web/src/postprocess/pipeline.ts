import {
  applyClinicalFormatting,
  ClinicalFormatOptions,
  DEFAULT_CLINICAL_FORMAT_OPTIONS,
  extractClinicalNumberHighlights,
} from './clinicalFormatting';
import { applyDictationCommands } from './dictationCommands';
import { applyLasaSafeDrugCorrection } from './fuzzyDrugMatcher';
import { applyMedicalAcronyms } from './medicalAcronyms';
import { applyMedicalLexicon, LexiconEntry, mergeLexicons } from './medicalLexicon';
import { applyMedicalOrthography } from './medicalOrthography';

export interface PostProcessOptions {
  enableDictationCommands: boolean;
  enableMedicalLexicon: boolean;
  clinical: ClinicalFormatOptions;
  customLexicon: LexiconEntry[];
}

export const DEFAULT_POSTPROCESS_OPTIONS: PostProcessOptions = {
  enableDictationCommands: true,
  enableMedicalLexicon: true,
  clinical: DEFAULT_CLINICAL_FORMAT_OPTIONS,
  customLexicon: [],
};

export interface PostProcessOutput {
  rawText: string;
  formattedText: string;
  commandsApplied: number;
  clinicalChanges: number;
  lexiconReplacements: number;
  highlightedNumbers: string[];
}

export function runMedicalPostProcess(
  rawText: string,
  options: PostProcessOptions = DEFAULT_POSTPROCESS_OPTIONS
): PostProcessOutput {
  let current = rawText.trim();
  let commandsApplied = 0;
  let clinicalChanges = 0;
  let lexiconReplacements = 0;

  // Step 1: Clinical formatting first while spoken decimals ("38 Komma 4") and vitals are intact
  const clinicalResult = applyClinicalFormatting(current, options.clinical);
  current = clinicalResult.text;
  clinicalChanges = clinicalResult.changes;

  // Step 2: Dictation commands ("Punkt", "Komma", "Neuer Absatz", "Überschrift Befund")
  if (options.enableDictationCommands) {
    const cmdResult = applyDictationCommands(current);
    current = cmdResult.text;
    commandsApplied = cmdResult.commandsApplied;
  }

  // Step 3: Domain lexicon correction (exact rules + acronyms + LASA-safe INN drug spelling + BfArM ICD-10/OPS orthography)
  if (options.enableMedicalLexicon) {
    const merged = mergeLexicons(options.customLexicon);
    const lexResult = applyMedicalLexicon(current, merged);
    const acroResult = applyMedicalAcronyms(lexResult.text);
    const drugResult = applyLasaSafeDrugCorrection(acroResult.text);
    const orthoResult = applyMedicalOrthography(drugResult.text);
    current = orthoResult.text;
    lexiconReplacements =
      lexResult.replacements +
      acroResult.replacements +
      drugResult.corrections +
      orthoResult.corrections;
  }

  const highlightedNumbers = extractClinicalNumberHighlights(current);

  return {
    rawText,
    formattedText: current,
    commandsApplied,
    clinicalChanges,
    lexiconReplacements,
    highlightedNumbers,
  };
}
