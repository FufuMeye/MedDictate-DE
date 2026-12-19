import { describe, expect, it } from 'vitest';
import { auditLetterFacts } from '../letter/clinicalFactGuard';

describe('clinicalFactGuard', () => {
  it('passes cleanly when all numbers, negations, and IMPP drugs match', () => {
    const source =
      'RR 135/85 mmHg, Metoprolol 47,5 mg 1-0-1, kein Hinweis auf Lungenarterienembolie, ohne Fieber.';
    const letter =
      'Vitalparameter: RR 135/85 mmHg.\nTherapie: Metoprolol 47,5 mg 1-0-1.\nVerlauf: Kein Hinweis auf Lungenarterienembolie, Patient ohne Fieber.';
    const report = auditLetterFacts(source, letter);
    expect(report.status).toBe('ok');
    expect(report.unsupportedNumbers).toEqual([]);
    expect(report.droppedNumbers).toEqual([]);
    expect(report.droppedNegations).toEqual([]);
    expect(report.unsupportedDrugs).toEqual([]);
    expect(report.droppedDrugs).toEqual([]);
  });

  it('flags hallucinated numbers and dropped negations as critical', () => {
    const source = 'Kein Perikarderguss. Metoprolol 47,5 mg 1-0-1.';
    const letter = 'Perikarderguss nachweisbar. Metoprolol 95 mg 1-0-1.';
    const report = auditLetterFacts(source, letter);
    expect(report.status).toBe('critical');
    expect(report.unsupportedNumbers).toContain('95 mg');
    expect(report.droppedNumbers).toContain('47,5 mg');
    expect(report.droppedNegations.length).toBeGreaterThan(0);
  });

  it('catches dangerous LASA drug swaps (Cefotaxim -> Cefuroxim)', () => {
    const source = 'Antibiotische Therapie mit Cefotaxim intravenös.';
    const letter = 'Antibiotische Therapie mit Cefuroxim intravenös.';
    const report = auditLetterFacts(source, letter);
    expect(report.status).toBe('critical');
    expect(report.unsupportedDrugs).toContain('Cefuroxim');
    expect(report.droppedDrugs).toContain('Cefotaxim');
  });

  it('catches unilateral lateralization flips (rechts -> links) and invented unexamined organs in Befund', () => {
    const source = 'Pulmo: AG rechts aufgehoben, hypersonorer Klopfschall rechts. RR 164/96 mmHg.';
    const flipped =
      'Pulmo: Atemgeräusch links aufgehoben. RR 164/96 mmHg. Neurologisch unauffällig. Abdomen weich.';
    const report = auditLetterFacts(source, flipped);
    expect(report.status).toBe('critical');
    expect(report.lateralizationFlips.length).toBeGreaterThan(0);
    expect(report.unsupportedOrgans).toContain('Neurologie');
    expect(report.unsupportedOrgans).toContain('Abdomen');
  });

  it('accepts valid German clinical negation paraphrases (keine -> verneint/ohne)', () => {
    const source = 'Thoraxschmerzen, 40 py, keine Alkohol.';
    const fluent =
      'Die Vorstellung erfolgte bei Thoraxschmerzen und einem Nikotinabusus (40 Packungsjahre). Alkoholkonsum wurde verneint.';
    const report = auditLetterFacts(source, fluent);
    expect(report.status).toBe('ok');
    expect(report.droppedNegations).toEqual([]);
  });

  it('catches invented chronic comorbidities, therapies, and numbered list expansion on short inputs', () => {
    const source = 'NSTEMI bei 3 Gefäß KHK';
    const halluc =
      '1. NSTEMI bei 3-Gefäß-KHK. 2. Morbus Parkinson. 3. Osteoporose. 4. Diabetes mellitus. Antibiotische Therapie eingeleitet.';
    const report = auditLetterFacts(source, halluc);
    expect(report.status).toBe('critical');
    expect(report.inventedEntities).toContain('Morbus Parkinson');
    expect(report.inventedEntities).toContain('Osteoporose');
    expect(report.inventedEntities).toContain('Diabetes mellitus');
    expect(report.inventedEntities).toContain('Antibiotische Therapie');
    expect(report.expansionOverflow).toBe(true);
  });
});
