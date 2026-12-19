import { describe, expect, it } from 'vitest';
import { auditLetterFacts } from '../letter/clinicalFactGuard';
import { extractTemplateSlots } from '../letter/templateSlotParser';
import { recommendSlmForHardware, SLM_MODELS } from '../slm/slmRegistry';
import {
  buildFactRepairMessages,
  buildSlotMessages,
  normalizeClinicalShorthandForSlm,
  sanitizeSlmSlotOutput,
} from '../slm/slotPrompts';

describe('SLM slotPrompts & registry', () => {
  it('builds strict single-slot prompts and adds /no_think for SmolLM3', () => {
    const slot = extractTemplateSlots('[Anamnese]')[0];
    const msgs = buildSlotMessages(
      slot,
      'Pat. 66 J., Dyspnoe seit 2 Tagen, kein Fieber.',
      'draft',
      SLM_MODELS['smollm3-3b']
    );
    expect(msgs).toHaveLength(2);
    expect(msgs[0].content.startsWith('/no_think')).toBe(true);
    expect(msgs[1].content).toContain('Abschnitt: Anamnese');
    expect(msgs[1].content).toContain('kein Fieber');
  });

  it('builds targeted Fact-Guard repair instructions naming exact violations', () => {
    const slot = extractTemplateSlots('[Verlauf]')[0];
    const raw = 'Therapie mit Metoprolol 47,5 mg 1-0-1, kein Perikarderguss.';
    const bad = 'Therapie mit Metoprolol 95 mg 1-0-1, Perikarderguss.';
    const report = auditLetterFacts(raw, bad);
    const msgs = buildFactRepairMessages(slot, raw, bad, report, SLM_MODELS['lfm2-350m']);
    expect(msgs[1].content).toContain('95 mg');
    expect(msgs[1].content).toContain('47,5 mg');
    expect(msgs[1].content).toContain('kein');
  });

  it('sanitizes residual think tags, preambles, markdown fences, and duplicated headings', () => {
    const dirty =
      '<think>Ich überlege kurz...</think>\n```markdown\nHier ist der formulierte Text:\nAnamnese: Der Patient berichtete über seit zwei Tagen bestehende Dyspnoe ohne Fieber.\n```';
    expect(sanitizeSlmSlotOutput(dirty, 'Anamnese')).toBe(
      'Der Patient berichtete über seit zwei Tagen bestehende Dyspnoe ohne Fieber.'
    );
    expect(sanitizeSlmSlotOutput('**Anamnese:**\n\nKein Fieber.', 'Anamnese')).toBe('Kein Fieber.');
    expect(
      sanitizeSlmSlotOutput(
        'Die 55-jährige Patientin stellte sich mit Thoraxschmerzen vor.',
        'Anamnese',
        'kam mit Thoraxschmerzen, 40 py'
      )
    ).toBe('Die Patientin stellte sich mit Thoraxschmerzen vor.');
  });

  it('recommends ultra-light LFM2-350M on 4 GB clinic PCs and fine-tuned Med-Arztbrief on >= 8 GB', () => {
    expect(
      recommendSlmForHardware({
        cpuCores: 4,
        deviceMemoryGb: 4,
        crossOriginIsolated: true,
        wasmSimdSupported: true,
        webGpuAvailable: false,
        recommendedWasmThreads: 3,
        recommendedEngine: 'nemo-fastconformer-de-115m',
        parakeetRamWarning: true,
        browserSummary: 'Edge',
      })
    ).toBe('lfm2-350m');

    expect(
      recommendSlmForHardware({
        cpuCores: 8,
        deviceMemoryGb: 8,
        crossOriginIsolated: true,
        wasmSimdSupported: true,
        webGpuAvailable: true,
        recommendedWasmThreads: 6,
        recommendedEngine: 'mediform-parakeet-medical-de',
        parakeetRamWarning: false,
        browserSummary: 'Edge',
      })
    ).toBe('med-arztbrief-lfm25-1.2b');
  });

  it('expands ambiguous German ward shorthand before SLM prompting without altering numbers', () => {
    const out = normalizeClinicalShorthandForSlm(
      '66 J. m, 40 py, SpO2 89 % RL, AG rechts aufgehoben, Koro, VHF bds.'
    );
    expect(out).toContain('66-jähriger männlicher Patient');
    expect(out).toContain('Nikotinabusus (40 Packungsjahre)');
    expect(out).toContain('89 % unter Raumluft');
    expect(out).toContain('Atemgeräusch rechts');
    expect(out).toContain('Koronarangiographie');
    expect(out).toContain('Vorhofflimmern');
    expect(out).toContain('beidseits');
  });
});
