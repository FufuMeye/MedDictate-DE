/**
 * Mini-Befundomat (100 % deterministic, 0 MB extra RAM, < 1 ms).
 *
 * Implements the German clinical "Normalbefund + gezielte Pathologie-Abweichungen"
 * workflow: clinicians can set an entire organ system to a medically sound normal
 * finding in one click and selectively toggle pathological findings without leaving
 * contradictory copy-paste clauses behind.
 */

export type BefundomatDomain = 'innere' | 'neuro' | 'chirurgie';

export interface BefundItemOption {
  id: string;
  label: string;
  text: string;
  /** Normal clause IDs suppressed when this pathology is active (prevents contradictions) */
  suppresses?: string[];
  isPathology: boolean;
}

export interface BefundSectionDef {
  id: string;
  domain: BefundomatDomain;
  label: string;
  prefix: string;
  /** Default normal clauses combined when the section is active */
  normalClauses: { id: string; text: string }[];
  pathologies: BefundItemOption[];
}

export interface VitalsInput {
  rrSys: string;
  rrDia: string;
  hf: string;
  spo2: string;
  temp: string;
  af: string;
}

export interface GcsInput {
  enabled: boolean;
  eyes: 1 | 2 | 3 | 4;
  verbal: 1 | 2 | 3 | 4 | 5;
  motor: 1 | 2 | 3 | 4 | 5 | 6;
}

export interface BefundomatState {
  activeSections: Record<string, boolean>;
  selectedPathologies: Record<string, string[]>;
  customNotes: Record<string, string>;
  vitals: VitalsInput;
  gcs: GcsInput;
}

export const BEFUNDOMAT_SECTIONS: BefundSectionDef[] = [
  // --- Innere Medizin ---
  {
    id: 'az',
    domain: 'innere',
    label: 'Allgemeinzustand',
    prefix: 'Allgemeinzustand',
    normalClauses: [
      { id: 'az-good', text: 'guter Allgemeinzustand und normaler Ernährungszustand' },
      { id: 'az-alert', text: 'wach, allseits orientiert, kein akuter Distress' },
    ],
    pathologies: [
      {
        id: 'az-reduced',
        label: 'Reduzierter AZ',
        text: 'reduzierter Allgemeinzustand',
        suppresses: ['az-good'],
        isPathology: true,
      },
      {
        id: 'az-cachectic',
        label: 'Kachektischer EZ',
        text: 'kachektischer Ernährungszustand',
        suppresses: ['az-good'],
        isPathology: true,
      },
      {
        id: 'az-obese',
        label: 'Adipöser EZ',
        text: 'adipöser Ernährungszustand',
        suppresses: ['az-good'],
        isPathology: true,
      },
      {
        id: 'az-distress',
        label: 'Schmerzgeplagt / Dyspnoisch',
        text: 'deutlich beeinträchtigt bei akutem Beschwerdebild',
        suppresses: ['az-alert'],
        isPathology: true,
      },
    ],
  },
  {
    id: 'cor',
    domain: 'innere',
    label: 'Cor / Kreislauf',
    prefix: 'Cor',
    normalClauses: [
      { id: 'cor-rhythm', text: 'Herztöne rein, rhythmisch, normofrequent' },
      { id: 'cor-murmur', text: 'keine pathologischen Herzgeräusche' },
      { id: 'cor-jvp', text: 'keine Halsvenenstauung' },
    ],
    pathologies: [
      {
        id: 'cor-arrhythmic',
        label: 'Arrhythmisch (V. a. VHF)',
        text: 'Herztöne arrhythmisch',
        suppresses: ['cor-rhythm'],
        isPathology: true,
      },
      {
        id: 'cor-tachy',
        label: 'Tachykard',
        text: 'Herztöne tachykard',
        suppresses: ['cor-rhythm'],
        isPathology: true,
      },
      {
        id: 'cor-systolic',
        label: 'Systolikum',
        text: 'Systolikum mit Punctum maximum über Erb/Aortenareal',
        suppresses: ['cor-murmur'],
        isPathology: true,
      },
      {
        id: 'cor-jvp-pos',
        label: 'Halsvenenstauung',
        text: 'sichtbare Halsvenenstauung bei 45°-Oberkörperhochlagerung',
        suppresses: ['cor-jvp'],
        isPathology: true,
      },
    ],
  },
  {
    id: 'pulmo',
    domain: 'innere',
    label: 'Pulmo',
    prefix: 'Pulmo',
    normalClauses: [
      { id: 'pulmo-vent', text: 'seitengleich belüftet, vesikuläres Atemgeräusch beidseits' },
      { id: 'pulmo-perc', text: 'sonorer Klopfschall' },
      { id: 'pulmo-rgs', text: 'keine pathologischen Nebengeräusche' },
    ],
    pathologies: [
      {
        id: 'pulmo-rgs-wet',
        label: 'Feuchte RGs basal bds.',
        text: 'feuchte Rasselgeräusche basal beidseits',
        suppresses: ['pulmo-rgs'],
        isPathology: true,
      },
      {
        id: 'pulmo-wheeze',
        label: 'Giemen / Brummen',
        text: 'exspiratorisches Giemen und Brummen beidseits',
        suppresses: ['pulmo-rgs'],
        isPathology: true,
      },
      {
        id: 'pulmo-attenuated-r',
        label: 'Abgeschwächtes AG rechts',
        text: 'abgeschwächtes Atemgeräusch rechts basal',
        suppresses: ['pulmo-vent'],
        isPathology: true,
      },
      {
        id: 'pulmo-attenuated-l',
        label: 'Abgeschwächtes AG links',
        text: 'abgeschwächtes Atemgeräusch links basal',
        suppresses: ['pulmo-vent'],
        isPathology: true,
      },
      {
        id: 'pulmo-dull',
        label: 'Klopfschalldämpfung',
        text: 'basale Klopfschalldämpfung',
        suppresses: ['pulmo-perc'],
        isPathology: true,
      },
    ],
  },
  {
    id: 'abdomen',
    domain: 'innere',
    label: 'Abdomen',
    prefix: 'Abdomen',
    normalClauses: [
      { id: 'abd-soft', text: 'Bauchdecke weich, keine Abwehrspannung' },
      { id: 'abd-pain', text: 'kein Druckschmerz in allen vier Quadranten' },
      { id: 'abd-bs', text: 'regelrechte Darmgeräusche über allen Quadranten' },
      { id: 'abd-nl', text: 'Nierenlager beidseits klopfschmerzfrei' },
    ],
    pathologies: [
      {
        id: 'abd-ruq',
        label: 'Druckschmerz rechter Oberbauch',
        text: 'Druckschmerz im rechten Oberbauch',
        suppresses: ['abd-pain'],
        isPathology: true,
      },
      {
        id: 'abd-rlq',
        label: 'Druckschmerz rechter Unterbauch',
        text: 'Druckschmerz im rechten Unterbauch',
        suppresses: ['abd-pain'],
        isPathology: true,
      },
      {
        id: 'abd-llq',
        label: 'Druckschmerz linker Unterbauch',
        text: 'Druckschmerz im linken Unterbauch',
        suppresses: ['abd-pain'],
        isPathology: true,
      },
      {
        id: 'abd-diffuse',
        label: 'Diffuser Druckschmerz',
        text: 'diffuser abdomineller Druckschmerz',
        suppresses: ['abd-pain'],
        isPathology: true,
      },
      {
        id: 'abd-guarding',
        label: 'Abwehrspannung',
        text: 'lokale Abwehrspannung',
        suppresses: ['abd-soft'],
        isPathology: true,
      },
      {
        id: 'abd-reduced-bs',
        label: 'Spärliche Darmgeräusche',
        text: 'spärliche Darmgeräusche',
        suppresses: ['abd-bs'],
        isPathology: true,
      },
      {
        id: 'abd-nl-pos',
        label: 'Nierenlager klopfschmerzhaft',
        text: 'Klopfschmerzhaftigkeit im Nierenlager',
        suppresses: ['abd-nl'],
        isPathology: true,
      },
    ],
  },
  {
    id: 'extremities',
    domain: 'innere',
    label: 'Extremitäten & Gefäße',
    prefix: 'Extremitäten/Gefäße',
    normalClauses: [
      { id: 'ext-edema', text: 'keine peripheren Ödeme' },
      { id: 'ext-pulses', text: 'periphere Pulse beidseits kräftig tastbar' },
      { id: 'ext-dvt', text: 'keine klinischen Thrombosezeichen' },
    ],
    pathologies: [
      {
        id: 'ext-edema-pos',
        label: 'Unterschenkelödeme bds.',
        text: 'eindrückbare Unterschenkelödeme beidseits',
        suppresses: ['ext-edema'],
        isPathology: true,
      },
      {
        id: 'ext-pulses-weak',
        label: 'Fußpulse abgeschwächt',
        text: 'Fußpulse beidseits abgeschwächt tastbar',
        suppresses: ['ext-pulses'],
        isPathology: true,
      },
      {
        id: 'ext-dvt-pos',
        label: 'Einseitige Wadenschwellung',
        text: 'einseitige Wadenschwellung und Druckschmerzhaftigkeit',
        suppresses: ['ext-dvt'],
        isPathology: true,
      },
    ],
  },
  // --- Neurologie ---
  {
    id: 'neuro-orient',
    domain: 'neuro',
    label: 'Vigilanz & Orientierung',
    prefix: 'Vigilanz/Orientierung',
    normalClauses: [
      { id: 'n-vig', text: 'wach, bewusstseinsklar' },
      { id: 'n-ori', text: 'zu Zeit, Ort, Person und Situation voll orientiert' },
      { id: 'n-men', text: 'kein Meningismus' },
    ],
    pathologies: [
      {
        id: 'n-somnolent',
        label: 'Somnolent',
        text: 'somnolent, auf Ansprache erweckbar',
        suppresses: ['n-vig'],
        isPathology: true,
      },
      {
        id: 'n-disoriented',
        label: 'Zeitlich/örtlich unscharf',
        text: 'zeitlich und örtlich unscharf orientiert',
        suppresses: ['n-ori'],
        isPathology: true,
      },
      {
        id: 'n-men-pos',
        label: 'Meningismus positiv',
        text: 'Nackensteifigkeit / Meningismus positiv',
        suppresses: ['n-men'],
        isPathology: true,
      },
    ],
  },
  {
    id: 'neuro-focal',
    domain: 'neuro',
    label: 'Hirnnerven, Motorik & Sensibilität',
    prefix: 'Neurostatus',
    normalClauses: [
      { id: 'n-cn', text: 'Hirnnerven orientierend intakt, Pupillen isokor und lichtreagibel' },
      { id: 'n-mot', text: 'keine fokal-neurologischen Paresen (Kraftgrad 5/5 allseits)' },
      { id: 'n-sens', text: 'Sensibilität seitengleich intakt' },
      { id: 'n-coord', text: 'Finger-Nase-Versuch zielsicher, keine Dysmetrie' },
    ],
    pathologies: [
      {
        id: 'n-aphasia',
        label: 'Aphasie / Dysarthrie',
        text: 'sprachliche Störung (Dysarthrie/Aphasie)',
        suppresses: ['n-cn'],
        isPathology: true,
      },
      {
        id: 'n-facial',
        label: 'Fazialisparese',
        text: 'zentrale Fazialisparese (Mundast betont)',
        suppresses: ['n-cn'],
        isPathology: true,
      },
      {
        id: 'n-hemi-r',
        label: 'Hemiparese rechts',
        text: 'rechtsseitige Hemiparese',
        suppresses: ['n-mot'],
        isPathology: true,
      },
      {
        id: 'n-hemi-l',
        label: 'Hemiparese links',
        text: 'linksseitige Hemiparese',
        suppresses: ['n-mot'],
        isPathology: true,
      },
      {
        id: 'n-hypo',
        label: 'Hypästhesie',
        text: 'umschriebene Hypästhesie',
        suppresses: ['n-sens'],
        isPathology: true,
      },
      {
        id: 'n-ataxia',
        label: 'Zerebelläre Dysmetrie',
        text: 'zerebelläre Dysmetrie im Finger-Nase-Versuch',
        suppresses: ['n-coord'],
        isPathology: true,
      },
    ],
  },
  // --- Chirurgie ---
  {
    id: 'wound',
    domain: 'chirurgie',
    label: 'Wund- & Lokalstatus',
    prefix: 'Lokal-/Wundbefund',
    normalClauses: [
      { id: 'w-calm', text: 'Wunde reizlos, trocken und adaptiert' },
      { id: 'w-inf', text: 'keine Rötung, Überwärmung oder Sekretion' },
      { id: 'w-pdms', text: 'periphere Durchblutung, Motorik und Sensibilität (pDMS) intakt' },
    ],
    pathologies: [
      {
        id: 'w-erythema',
        label: 'Wundrandrötung / Überwärmung',
        text: 'Wundrandrötung und lokale Überwärmung',
        suppresses: ['w-calm', 'w-inf'],
        isPathology: true,
      },
      {
        id: 'w-secretion',
        label: 'Seröse/purulente Sekretion',
        text: 'Sekretion aus dem Wundbereich',
        suppresses: ['w-calm', 'w-inf'],
        isPathology: true,
      },
      {
        id: 'w-hematoma',
        label: 'Hämatom / Schwellung',
        text: 'umschriebenes Hämatom mit Weichteilschwellung',
        suppresses: ['w-calm'],
        isPathology: true,
      },
    ],
  },
];

export function createInitialBefundomatState(): BefundomatState {
  return {
    activeSections: {
      az: true,
      cor: true,
      pulmo: true,
      abdomen: true,
      extremities: true,
      'neuro-orient': false,
      'neuro-focal': false,
      wound: false,
    },
    selectedPathologies: {},
    customNotes: {},
    vitals: {
      rrSys: '',
      rrDia: '',
      hf: '',
      spo2: '',
      temp: '',
      af: '',
    },
    gcs: {
      enabled: false,
      eyes: 4,
      verbal: 5,
      motor: 6,
    },
  };
}

export function computeGcsTotal(gcs: GcsInput): number {
  return gcs.eyes + gcs.verbal + gcs.motor;
}

export function composeVitalsText(vitals: VitalsInput): string {
  const parts: string[] = [];
  if (vitals.rrSys.trim() && vitals.rrDia.trim()) {
    parts.push(`RR ${vitals.rrSys.trim()}/${vitals.rrDia.trim()} mmHg`);
  }
  if (vitals.hf.trim()) {
    parts.push(`HF ${vitals.hf.trim()}/min`);
  }
  if (vitals.spo2.trim()) {
    parts.push(`SpO2 ${vitals.spo2.trim()} %`);
  }
  if (vitals.temp.trim()) {
    parts.push(`Temperatur ${vitals.temp.trim().replace('.', ',')} °C`);
  }
  if (vitals.af.trim()) {
    parts.push(`AF ${vitals.af.trim()}/min`);
  }
  return parts.length > 0 ? `${parts.join(', ')}.` : '';
}

export function composeBefundomatText(state: BefundomatState): string {
  const lines: string[] = [];

  for (const section of BEFUNDOMAT_SECTIONS) {
    if (!state.activeSections[section.id]) continue;

    const chosenIds = new Set(state.selectedPathologies[section.id] ?? []);
    const chosenOptions = section.pathologies.filter((p) => chosenIds.has(p.id));
    const suppressed = new Set<string>();
    for (const opt of chosenOptions) {
      for (const s of opt.suppresses ?? []) {
        suppressed.add(s);
      }
    }

    const clauses: string[] = [];
    for (const norm of section.normalClauses) {
      if (!suppressed.has(norm.id)) {
        clauses.push(norm.text);
      }
    }
    for (const patho of chosenOptions) {
      clauses.push(patho.text);
    }
    const extra = state.customNotes[section.id]?.trim();
    if (extra) {
      clauses.push(extra.replace(/[.]+$/, ''));
    }

    if (clauses.length > 0) {
      const sentence = clauses.join(', ');
      const capitalized = sentence.charAt(0).toUpperCase() + sentence.slice(1);
      lines.push(`${section.prefix}: ${capitalized}.`);
    }
  }

  if (state.gcs.enabled) {
    const total = computeGcsTotal(state.gcs);
    lines.push(
      `Glasgow Coma Scale: GCS ${total}/15 (Augen ${state.gcs.eyes}, Verbal ${state.gcs.verbal}, Motorik ${state.gcs.motor}).`
    );
  }

  return lines.join('\n');
}
