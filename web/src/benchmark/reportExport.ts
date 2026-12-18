import type { EngineBenchmarkSummary } from './metrics';

export function formatBenchmarkMarkdown(
  summaries: EngineBenchmarkSummary[],
  hardwareInfo: string
): string {
  const lines: string[] = [
    '# MedDictate DE – Phase-2 Benchmark-Report (Echte ärztliche Sprache)',
    '',
    `- **Datum:** ${new Date().toISOString()}`,
    `- **Ziel-Hardware:** ${hardwareInfo}`,
    '',
    '## Vergleichstabelle',
    '',
    '| Engine | Modell | Ladezeit | WER | Med-Recall | Dosierung | Kurz (3–5 s) | Lang-RTF (12–20 s) | Stille-Halluz. | Peak-RAM | Gate-Empfehlung |',
    '| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |',
  ];

  for (const s of summaries) {
    const shortCol = s.avgShortLatencyMs !== null ? `${s.avgShortLatencyMs} ms (RTF ${s.avgShortRtf})` : '–';
    const longCol = s.avgLongRtf !== null ? `${s.avgLongRtf} (${s.avgLongLatencyMs} ms)` : '–';
    const ramCol = s.peakMemoryMb !== null ? `${s.peakMemoryMb} MB` : 'n/a';
    lines.push(
      `| ${s.engineLabel} | \`${s.resolvedModelId}\` | ${(s.loadTimeMs / 1000).toFixed(1)} s | **${s.overallWerPct} %** | **${s.medTermRecallPct} %** | **${s.dosageAccuracyPct} %** | ${shortCol} | ${longCol} | ${s.silenceHallucinationRatePct} % | ${ramCol} | \`${s.gateVerdict}\` |`
    );
  }

  lines.push('', '## Gate-Begründung & verfehlte Fachbegriffe (für Phase-3-Lückenfüllung)', '');
  for (const s of summaries) {
    lines.push(`### ${s.engineLabel}`);
    lines.push(`- **Urteil:** ${s.gateReason}`);
    if (s.topMissedMedTerms.length > 0) {
      lines.push(
        `- **Häufigste verfehlte Fachbegriffe:** ${s.topMissedMedTerms
          .map((t) => `${t.term} (${t.count}×)`)
          .join(', ')}`
      );
    } else {
      lines.push('- **Verfehlte Fachbegriffe:** Keine!');
    }
    lines.push('');
  }

  return lines.join('\n');
}
