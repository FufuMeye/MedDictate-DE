/**
 * Deterministic German clinical acronym & spelled-letter normalizer.
 *
 * Speech-to-text models frequently split or phonetically spell clinical acronyms
 * such as "NSTEMI" ("Enstemi", "N-Stemi", "Endstemi", "N Stemi"), "STEMI"
 * ("Stemi", "Stemmi", "Stämi"), "HFrEF" ("Hefref"), "NT-proBNP" ("NT pro BNP"),
 * "HbA1c" ("Hb A eins c"), or spaced letters ("K H K", "C O P D", "L A E").
 *
 * Strictly protected by Unicode word boundaries and contextual guards so everyday
 * German words are never modified.
 */

export interface MedicalAcronymResult {
  text: string;
  replacements: number;
}

interface AcronymRule {
  pattern: RegExp;
  replacement: string;
}

const L = 'A-Za-zÄÖÜäöüß0-9';

function wb(expr: string, flags = 'gi'): RegExp {
  return new RegExp(`(?<![${L}])(?:${expr})(?![${L}])`, flags);
}

/**
 * Curated list of German clinical acronyms & phonetic ASR mishearings.
 * Ordered so longer / more specific forms (e.g. NSTEMI before STEMI, aPTT before PTT) match first.
 */
const ACRONYM_RULES: AcronymRule[] = [
  // Cardiology & Acute Coronary Syndrome
  {
    pattern: wb(
      'N[\\s.-]*S[\\s.-]*[TD][\\s.-]*E[\\s.-]*M[\\s.-]*I[Ee]?|' +
        'N[\\s.-]?S[td][äe]h?mm?i[ey]?|' +
        'En[\\s.-]?s[td][äe]h?mm?i[ey]?|' +
        'End[\\s.-]?s[td][äe]h?mm?i[ey]?|' +
        'An[\\s.-]?s[td][äe]h?mm?i[ey]?|' +
        'Nicht[\\s-]?S[td][äe]mm?i[ey]?'
    ),
    replacement: 'NSTEMI',
  },
  {
    pattern: wb(
      'S[\\s.-]*[TD][\\s.-]*E[\\s.-]*M[\\s.-]*I[Ee]?|' +
        'S[td][äe]h?mm?i[ey]?|' +
        'S[\\s.-]?[TD][äe]h?mm?i[ey]?'
    ),
    replacement: 'STEMI',
  },
  { pattern: wb('N[\\s.-]*T[\\s.-]*pro[\\s.-]*B[\\s.-]*N[\\s.-]*P|Ente[\\s-]+pro[\\s-]+BNP'), replacement: 'NT-proBNP' },
  { pattern: wb('H[\\s.-]*F[\\s.-]*r[\\s.-]*E[\\s.-]*F|Hef[\\s-]?ref|HF[\\s-]+ref'), replacement: 'HFrEF' },
  { pattern: wb('H[\\s.-]*F[\\s.-]*p[\\s.-]*E[\\s.-]*F|Hef[\\s-]?pef|HF[\\s-]+pef'), replacement: 'HFpEF' },
  { pattern: wb('H[\\s.-]*F[\\s.-]*mr[\\s.-]*E[\\s.-]*F'), replacement: 'HFmrEF' },
  { pattern: wb('K[\\s.-]+H[\\s.-]+K|Ka[\\s-]+Ha[\\s-]+Ka|khk'), replacement: 'KHK' },
  { pattern: wb('V[\\s.-]+H[\\s.-]+F|Vau[\\s-]+Ha[\\s-]+Eff|vhf'), replacement: 'VHF' },
  { pattern: wb('T[\\s.-]+A[\\s.-]+V[\\s.-]+I|Tawi|Tavi'), replacement: 'TAVI' },
  { pattern: wb('P[\\s.-]+T[\\s.-]+C[\\s.-]+A|ptca'), replacement: 'PTCA' },
  { pattern: wb('P[\\s.-]+C[\\s.-]+I|pci'), replacement: 'PCI' },
  { pattern: wb('A[\\s.-]*C[\\s.-]*V[\\s.-]*B|acvb'), replacement: 'ACVB' },
  { pattern: wb('A[\\s.-]*V[\\s-]+Block'), replacement: 'AV-Block' },
  { pattern: wb('L[\\s.-]+S[\\s.-]+B|lsb'), replacement: 'LSB' },
  { pattern: wb('R[\\s.-]+S[\\s.-]+B|rsb'), replacement: 'RSB' },
  { pattern: wb('S[\\s.-]+V[\\s.-]+E[\\s.-]+S|sves'), replacement: 'SVES' },
  { pattern: wb('V[\\s.-]+E[\\s.-]+S'), replacement: 'VES' },
  { pattern: wb('N[\\s.-]+Y[\\s.-]+H[\\s.-]+A|Nyha'), replacement: 'NYHA' },
  { pattern: wb('C[\\s.-]+R[\\s.-]+T[\\s-]*D'), replacement: 'CRT-D' },
  { pattern: wb('I[\\s.-]+C[\\s.-]+D|icd'), replacement: 'ICD' },
  { pattern: wb('T[\\s.-]+T[\\s.-]+E|tte'), replacement: 'TTE' },
  { pattern: wb('T[\\s.-]+E[\\s.-]+E|tee(?=\\s+(?:Befund|Untersuchung|zeig|ohne|mit|erfolgt|wurde))'), replacement: 'TEE' },
  { pattern: wb('E[\\s.-]+K[\\s.-]+G|ekg'), replacement: 'EKG' },
  { pattern: wb('L[\\s.-]*Z[\\s.-]*E[\\s.-]*K[\\s.-]*G|Langzeit[\\s-]?EKG'), replacement: 'LZ-EKG' },

  // Vascular, Pulmonology, ICU & Emergency
  { pattern: wb('p[\\s.-]*A[\\s.-]*V[\\s.-]*K|P[\\s.-]+A[\\s.-]+V[\\s.-]+K|pavk'), replacement: 'pAVK' },
  { pattern: wb('L[\\s.-]+A[\\s.-]+E|lae'), replacement: 'LAE' },
  { pattern: wb('T[\\s.-]+V[\\s.-]+T|tvt'), replacement: 'TVT' },
  { pattern: wb('C[\\s.-]+O[\\s.-]+P[\\s.-]+D|Copd|Zeh[\\s-]+Oh[\\s-]+Peh[\\s-]+Deh'), replacement: 'COPD' },
  { pattern: wb('A[\\s.-]+R[\\s.-]+D[\\s.-]+S|ards'), replacement: 'ARDS' },
  { pattern: wb('O[\\s.-]+S[\\s.-]+A[\\s.-]+S|osas'), replacement: 'OSAS' },
  { pattern: wb('E[\\s.-]+C[\\s.-]+M[\\s.-]+O|Ecmo'), replacement: 'ECMO' },
  { pattern: wb('C[\\s.-]+P[\\s.-]+A[\\s.-]+P|Cpap|C-Pap|Zehpap'), replacement: 'CPAP' },
  { pattern: wb('N[\\s.-]+I[\\s.-]+V|niv'), replacement: 'NIV' },
  { pattern: wb('I[\\s.-]+T[\\s.-]+N|itn'), replacement: 'ITN' },
  { pattern: wb('Z[\\s.-]+V[\\s.-]+K|zvk'), replacement: 'ZVK' },
  { pattern: wb('P[\\s.-]+E[\\s.-]+G|peg'), replacement: 'PEG' },
  { pattern: wb('B[\\s.-]+G[\\s.-]+A|bga'), replacement: 'BGA' },
  { pattern: wb('G[\\s.-]+C[\\s.-]+S|gcs'), replacement: 'GCS' },
  { pattern: wb('q[\\s.-]*S[\\s.-]*O[\\s.-]*F[\\s.-]*A|q[\\s-]?Sofa'), replacement: 'qSOFA' },
  { pattern: wb('S[\\s.-]+O[\\s.-]+F[\\s.-]+A|Sofa(?=[\\s-]+(?:Score|Punkte|Index))'), replacement: 'SOFA' },
  { pattern: wb('S[\\s.-]+I[\\s.-]+R[\\s.-]+S|sirs'), replacement: 'SIRS' },
  { pattern: wb('D[\\s.-]+I[\\s.-]+C'), replacement: 'DIC' },

  // Lab, Nephrology, Endocrinology & Hemostasis
  { pattern: wb('H[\\s.-]*b[\\s.-]*A[\\s.-]*(?:1|eins)[\\s.-]*c|hba1c'), replacement: 'HbA1c' },
  { pattern: wb('e[\\s.-]*G[\\s.-]*F[\\s.-]*R|egfr'), replacement: 'eGFR' },
  { pattern: wb('G[\\s.-]+F[\\s.-]+R|gfr'), replacement: 'GFR' },
  { pattern: wb('C[\\s.-]+K[\\s.-]+M[\\s.-]+B|CK[\\s-]+MB|ck-mb'), replacement: 'CK-MB' },
  { pattern: wb('a[\\s.-]*P[\\s.-]*T[\\s.-]*T|aptt'), replacement: 'aPTT' },
  { pattern: wb('P[\\s.-]+T[\\s.-]+T|ptt'), replacement: 'PTT' },
  { pattern: wb('I[\\s.-]+N[\\s.-]+R|inr'), replacement: 'INR' },
  { pattern: wb('C[\\s.-]+R[\\s.-]+P|crp'), replacement: 'CRP' },
  { pattern: wb('P[\\s.-]+C[\\s.-]+T|pct'), replacement: 'PCT' },
  { pattern: wb('B[\\s.-]+N[\\s.-]+P|bnp'), replacement: 'BNP' },
  { pattern: wb('T[\\s.-]+S[\\s.-]+H|tsh'), replacement: 'TSH' },
  { pattern: wb('f[\\s.-]*T[\\s.-]*3|ft3'), replacement: 'fT3' },
  { pattern: wb('f[\\s.-]*T[\\s.-]*4|ft4'), replacement: 'fT4' },
  { pattern: wb('G[\\s.-]+O[\\s.-]+T|got(?=[\\s,.:;)]|$)'), replacement: 'GOT' },
  { pattern: wb('G[\\s.-]+P[\\s.-]+T|gpt'), replacement: 'GPT' },
  { pattern: wb('G[\\s.-]+G[\\s.-]+T|Gamma[\\s-]?GT|ggt'), replacement: 'GGT' },
  { pattern: wb('L[\\s.-]+D[\\s.-]+H|ldh'), replacement: 'LDH' },
  { pattern: wb('M[\\s.-]+C[\\s.-]+V|mcv'), replacement: 'MCV' },
  { pattern: wb('M[\\s.-]+C[\\s.-]+H|mch'), replacement: 'MCH' },
  { pattern: wb('B[\\s.-]+S[\\s.-]+G|bsg'), replacement: 'BSG' },
  { pattern: wb('C[\\s.-]+K[\\s.-]+D|ckd'), replacement: 'CKD' },
  { pattern: wb('A[\\s.-]+K[\\s.-]+I|aki'), replacement: 'AKI' },

  // Imaging, Gastroenterology, Neurology, Oncology, Infectious Disease & Drug Classes
  { pattern: wb('c[\\s.-]*M[\\s.-]*R[\\s.-]*T|cmrt'), replacement: 'cMRT' },
  { pattern: wb('C[\\s.-]+C[\\s.-]+T|cct'), replacement: 'CCT' },
  { pattern: wb('M[\\s.-]+R[\\s.-]+T|mrt'), replacement: 'MRT' },
  { pattern: wb('E[\\s.-]+R[\\s.-]+C[\\s.-]+P|ercp'), replacement: 'ERCP' },
  { pattern: wb('M[\\s.-]+R[\\s.-]+C[\\s.-]+P|mrcp'), replacement: 'MRCP' },
  { pattern: wb('Ö[\\s.-]+G[\\s.-]+D|ögd'), replacement: 'ÖGD' },
  { pattern: wb('G[\\s.-]+E[\\s.-]+R[\\s.-]+D|gerd'), replacement: 'GERD' },
  { pattern: wb('E[\\s.-]+E[\\s.-]+G|eeg'), replacement: 'EEG' },
  { pattern: wb('E[\\s.-]+M[\\s.-]+G|emg'), replacement: 'EMG' },
  { pattern: wb('E[\\s.-]+N[\\s.-]+G|eng'), replacement: 'ENG' },
  { pattern: wb('T[\\s.-]+I[\\s.-]+A|tia'), replacement: 'TIA' },
  { pattern: wb('I[\\s.-]+C[\\s.-]+B|icb'), replacement: 'ICB' },
  { pattern: wb('S[\\s.-]+A[\\s.-]+B|sab'), replacement: 'SAB' },
  { pattern: wb('N[\\s.-]+S[\\s.-]+C[\\s.-]+L[\\s.-]+C|nsclc'), replacement: 'NSCLC' },
  { pattern: wb('S[\\s.-]+C[\\s.-]+L[\\s.-]+C|sclc'), replacement: 'SCLC' },
  { pattern: wb('H[\\s.-]+C[\\s.-]+C|hcc'), replacement: 'HCC' },
  { pattern: wb('A[\\s.-]+M[\\s.-]+L|aml'), replacement: 'AML' },
  { pattern: wb('C[\\s.-]+L[\\s.-]+L|cll'), replacement: 'CLL' },
  { pattern: wb('M[\\s.-]+D[\\s.-]+S|mds'), replacement: 'MDS' },
  { pattern: wb('M[\\s.-]+G[\\s.-]+U[\\s.-]+S|mgus'), replacement: 'MGUS' },
  { pattern: wb('M[\\s.-]+R[\\s.-]+S[\\s.-]+A|Mrsa'), replacement: 'MRSA' },
  { pattern: wb('M[\\s.-]+R[\\s.-]+G[\\s.-]+N|mrgn'), replacement: 'MRGN' },
  { pattern: wb('E[\\s.-]+S[\\s.-]+B[\\s.-]+L|esbl'), replacement: 'ESBL' },
  { pattern: wb('V[\\s.-]+R[\\s.-]+E|vre'), replacement: 'VRE' },
  { pattern: wb('H[\\s.-]+I[\\s.-]+V|hiv'), replacement: 'HIV' },
  { pattern: wb('H[\\s.-]+B[\\s.-]+V|hbv'), replacement: 'HBV' },
  { pattern: wb('H[\\s.-]+C[\\s.-]+V|hcv'), replacement: 'HCV' },
  { pattern: wb('H[\\s.-]+W[\\s.-]+I|hwi'), replacement: 'HWI' },
  { pattern: wb('B[\\s.-]+P[\\s.-]+H|bph'), replacement: 'BPH' },
  { pattern: wb('C[\\s.-]+E[\\s.-]+D|ced'), replacement: 'CED' },
  { pattern: wb('S[\\s.-]+L[\\s.-]+E|sle'), replacement: 'SLE' },
  { pattern: wb('A[\\s.-]+N[\\s.-]+C[\\s.-]+A|Anca'), replacement: 'ANCA' },
  { pattern: wb('D[\\s.-]+O[\\s.-]+A[\\s.-]+K|Doak'), replacement: 'DOAK' },
  { pattern: wb('N[\\s.-]+O[\\s.-]+A[\\s.-]+K|Noak'), replacement: 'NOAK' },
  { pattern: wb('N[\\s.-]+S[\\s.-]+A[\\s.-]+R|nsar'), replacement: 'NSAR' },
  { pattern: wb('P[\\s.-]+P[\\s.-]+I|ppi'), replacement: 'PPI' },
  { pattern: wb('A[\\s.-]+C[\\s.-]+E[\\s-]+Hemmer'), replacement: 'ACE-Hemmer' },
  { pattern: wb('A[\\s.-]+T[\\s.-]*1[\\s-]+(?:Blocker|Antagonist)'), replacement: 'AT1-Blocker' },
  { pattern: wb('E[\\s.-]+C[\\s.-]+O[\\s.-]+G|Ecog'), replacement: 'ECOG' },
  { pattern: wb('T[\\s.-]+N[\\s.-]+M|tnm'), replacement: 'TNM' },
  { pattern: wb('C[\\s.-]+T(?=[\\s,.:;)]|$)'), replacement: 'CT' },
];

export const MEDICAL_ACRONYM_EXAMPLES = [
  'NSTEMI',
  'STEMI',
  'KHK',
  'VHF',
  'HFrEF',
  'HFpEF',
  'TAVI',
  'PCI',
  'COPD',
  'LAE',
  'TVT',
  'pAVK',
  'NT-proBNP',
  'HbA1c',
  'eGFR',
  'aPTT',
  'CK-MB',
  'ERCP',
  'MRCP',
  'cMRT',
  'CCT',
  'BGA',
  'CRP',
  'MRSA',
  'ESBL',
  'DOAK',
  'ECMO',
  'CPAP',
];

export function applyMedicalAcronyms(input: string): MedicalAcronymResult {
  if (!input.trim()) {
    return { text: input, replacements: 0 };
  }

  let text = input;
  let replacements = 0;

  for (const rule of ACRONYM_RULES) {
    text = text.replace(rule.pattern, (match) => {
      if (match === rule.replacement) return match;
      replacements += 1;
      return rule.replacement;
    });
  }

  return { text, replacements };
}
