import { describe, expect, it } from 'vitest';
import {
  applyMedicalOrthography,
  getLoadedBfArmTerminologyCount,
} from '../postprocess/medicalOrthography';

describe('German Medical Orthography & BfArM Terminology Corrector', () => {
  it('loads over 4,500 official BfArM ICD-10-GM & OPS terms', () => {
    expect(getLoadedBfArmTerminologyCount()).toBeGreaterThan(4500);
  });

  it('fixes Greek Hemi- compounds without ever corrupting blood Häm- terms', () => {
    const res = applyMedicalOrthography(
      'Nach der Hämipelvektomie bei Hämiparese blieb das Hämoglobin stabil, kein Hämatom und keine Hämorrhagie.'
    );
    expect(res.text).toContain('Hemipelvektomie');
    expect(res.text).toContain('Hemiparese');
    expect(res.text).toContain('Hämoglobin');
    expect(res.text).toContain('Hämatom');
    expect(res.text).toContain('Hämorrhagie');
  });

  it('fixes real physician surgical, anatomical, neurological, and internal dictation slips', () => {
    const realSample = [
      'Nach der Hämipelvektomie erfolgte die Defekt. Deckung mittels myokutanem Lappen.',
      'Die kraniofarziale Resektion erforderte eine interdisziplinäre Navigation.',
      'Bei der Thyrektomie wurden beide Nervi laryngei currentis dargestellt.',
      'Eine tibiotalare Arthrodöse wurde bei fortgeschrittener Arthrose diskutiert.',
      'Die radikale Synovektomie am Kniegelenk erfolgte athroskopisch.',
      'Zur Entlastung des Compartment-Syndroms wurde eine Faziotomie durchgeführt.',
      'Die laparoskopische Scholestektomie verlief komplikationslos.',
      'Ein Sequester im foramen Intervertebrale komprimiert die Nervenwurzel.',
      'Ein elongierter Prozessus stiloideus kann Beschwerden auslösen.',
      'Der Ausriss des Tuberculum majus schränkt die Aussenrotation ein.',
      'Die Fasciatoroaco lumbalis zeigt im MRT eine deutliche Veränderung.',
      'Im Spatium retropharynale ließ sich kein Abszess abgrenzen.',
      'Eine Läsion des Plexus brachialis wurde elektrophyosologisch abgeklärt.',
      'Im Ligamentum hepato-duodenale verlaufen Pfortader, Arterie und Gallengang.',
      'Die Diadokinese war linksseitig leicht verlangsamt.',
      'Beim Fingernase-Versuch fiel eine zerebrelle Dysymmetrie auf.',
      'Bei V. a. Myostenia gravis erfolgte eine Repetitionsstimulation.',
      'Die Biopsie sicherte eine Systemameliodose vom AL-Typ.',
      'Die apikale Ballooningmorphologie passt zu einer Tacuzubokardiomyopathie.',
    ].join(' ');

    const res = applyMedicalOrthography(realSample);

    expect(res.text).toContain('Hemipelvektomie');
    expect(res.text).toContain('Defektdeckung');
    expect(res.text).toContain('kraniofaziale');
    expect(res.text).toContain('Thyreoidektomie');
    expect(res.text).toContain('Nervi laryngei recurrentes');
    expect(res.text).toContain('Arthrodese');
    expect(res.text).toContain('arthroskopisch');
    expect(res.text).toContain('Fasziotomie');
    expect(res.text).toContain('Cholezystektomie');
    expect(res.text).toContain('Foramen intervertebrale');
    expect(res.text).toContain('Processus styloideus');
    expect(res.text).toContain('Außenrotation');
    expect(res.text).toContain('Fascia thoracolumbalis');
    expect(res.text).toContain('Spatium retropharyngeale');
    expect(res.text).toContain('elektrophysiologisch');
    expect(res.text).toContain('Ligamentum hepatoduodenale');
    expect(res.text).toContain('Diadochokinese');
    expect(res.text).toContain('Finger-Nase-Versuch');
    expect(res.text).toContain('zerebelläre Dysmetrie');
    expect(res.text).toContain('Myasthenia gravis');
    expect(res.text).toContain('Systemamyloidose');
    expect(res.text).toContain('Takotsubo-Kardiomyopathie');
  });

  it('does not corrupt ordinary German prose or already-correct clinical terms', () => {
    const clean =
      'Die winkelstabile Osteosynthese des proximalen Humerus verlief komplikationslos. Unter der Medikation entwickelte sich eine febrile Agranulozytose. Die freie subphrenische Luft beweist ein Pneumoperitoneum.';
    const res = applyMedicalOrthography(clean);
    expect(res.text).toBe(clean);
    expect(res.corrections).toBe(0);
  });
});
