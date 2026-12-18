import { useState } from 'react';
import { FlaskConical, Play, Download, CheckCircle2, AlertTriangle } from 'lucide-react';
import { ENGINE_ORDER, ENGINE_REGISTRY } from '../config/engines';
import {
  evaluateClip,
  summarizeEngineBenchmark,
  type ClipEvaluation,
  type EngineBenchmarkSummary,
} from '../benchmark/metrics';
import { ALL_EVAL_PROMPTS, type RecordedEvalClip } from '../benchmark/prompts';
import { formatBenchmarkMarkdown } from '../benchmark/reportExport';
import type { EdgeLocalAvailabilityStatus } from '../engines/edgeLocalSpeech';
import { SttEngineManager } from '../engines/engineManager';
import type { HardwareReport } from '../engines/hardware';
import type { ComputeDevice, EngineId, ModelSourceMode } from '../engines/types';
import { runMedicalPostProcess, type PostProcessOptions } from '../postprocess/pipeline';

interface BenchmarkLabViewProps {
  recordings: Record<string, RecordedEvalClip>;
  sourceMode: ModelSourceMode;
  device: ComputeDevice;
  customModelPaths: Partial<Record<EngineId, string>>;
  postProcessOptions: PostProcessOptions;
  hardware: HardwareReport | null;
  edgeStatus: EdgeLocalAvailabilityStatus | null;
  onJumpToRecorder: () => void;
}

const FILE_BENCHMARK_ENGINES: EngineId[] = ENGINE_ORDER.filter(
  (id) => ENGINE_REGISTRY[id].supportsFileBenchmark
);

export function BenchmarkLabView({
  recordings,
  sourceMode,
  device,
  customModelPaths,
  postProcessOptions,
  hardware,
  edgeStatus,
  onJumpToRecorder,
}: BenchmarkLabViewProps) {
  const [selectedEngines, setSelectedEngines] = useState<EngineId[]>([
    'mediform-parakeet-medical-de',
    'nemo-fastconformer-de-115m',
  ]);
  const [isRunning, setIsRunning] = useState(false);
  const [statusText, setStatusText] = useState('');
  const [progressPct, setProgressPct] = useState(0);
  const [summaries, setSummaries] = useState<EngineBenchmarkSummary[]>([]);
  const [errors, setErrors] = useState<Array<{ engineId: EngineId; message: string }>>([]);

  const availablePrompts = ALL_EVAL_PROMPTS.filter((p) => Boolean(recordings[p.id]));

  const toggleEngine = (id: EngineId) => {
    setSelectedEngines((prev) =>
      prev.includes(id) ? prev.filter((item) => item !== id) : [...prev, id]
    );
  };

  const runBenchmark = async () => {
    if (selectedEngines.length === 0 || availablePrompts.length === 0) return;
    setIsRunning(true);
    setSummaries([]);
    setErrors([]);
    setProgressPct(2);

    const manager = new SttEngineManager();
    const results: EngineBenchmarkSummary[] = [];
    const runErrors: Array<{ engineId: EngineId; message: string }> = [];

    try {
      const totalSteps = selectedEngines.length * availablePrompts.length;
      let doneSteps = 0;

      for (const engineId of selectedEngines) {
        const cap = ENGINE_REGISTRY[engineId];
        setStatusText(`Lade Engine: ${cap.label}...`);

        try {
          const meta = await manager.load(
            {
              engineId,
              sourceMode,
              device,
              customModelPath: customModelPaths[engineId],
              numThreads: hardware?.recommendedWasmThreads,
            },
            (p) => {
              setStatusText(`${cap.shortLabel}: ${p.message}`);
            }
          );

          const clipResults: ClipEvaluation[] = [];

          for (const prompt of availablePrompts) {
            const clip = recordings[prompt.id];
            setStatusText(`${cap.shortLabel}: Transkribiere ${prompt.id} (${(clip.durationMs / 1000).toFixed(1)} s)...`);
            const tx = await manager.transcribe(clip.samples, 16000);
            const post = runMedicalPostProcess(tx.rawText, postProcessOptions);

            clipResults.push(
              evaluateClip({
                prompt,
                rawHypothesis: tx.rawText,
                formattedHypothesis: post.formattedText,
                audioDurationMs: clip.durationMs,
                inferenceMs: tx.inferenceMs,
                peakMemoryMb: tx.peakMemoryMb ?? meta.memoryAfterLoadMb,
              })
            );

            doneSteps += 1;
            setProgressPct(Math.round((doneSteps / totalSteps) * 100));
          }

          results.push(
            summarizeEngineBenchmark({
              engineId,
              engineLabel: cap.label,
              resolvedModelId: meta.resolvedModelId,
              loadTimeMs: meta.loadTimeMs,
              threadsUsed: meta.threadsUsed,
              clips: clipResults,
            })
          );
          setSummaries([...results]);
        } catch (err) {
          runErrors.push({
            engineId,
            message: err instanceof Error ? err.message : String(err),
          });
          setErrors([...runErrors]);
          doneSteps += availablePrompts.length;
          setProgressPct(Math.round((doneSteps / totalSteps) * 100));
        } finally {
          // Free WASM/ONNX RAM cleanly before loading next candidate
          await manager.dispose();
        }
      }

      setStatusText('Benchmark abgeschlossen – Gate-Empfehlungen berechnet.');
    } finally {
      await manager.dispose();
      setIsRunning(false);
    }
  };

  const exportMarkdown = () => {
    const hwSummary = hardware
      ? `${hardware.browserSummary}, ${hardware.cpuCores} Kerne, RAM: ${hardware.deviceMemoryGb ?? 'n/a'} GB, COOP/COEP: ${hardware.crossOriginIsolated}`
      : 'Unbekannt';
    const md = formatBenchmarkMarkdown(summaries, hwSummary);
    const blob = new Blob([md], { type: 'text/markdown;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `meddictate-gate-report-${new Date().toISOString().slice(0, 10)}.md`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const exportJson = () => {
    const blob = new Blob([JSON.stringify({ hardware, summaries, errors }, null, 2)], {
      type: 'application/json',
    });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `meddictate-gate-report-${new Date().toISOString().slice(0, 10)}.json`;
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '1rem' }}>
      <div className="card">
        <div className="card-header">
          <h2 className="card-title">
            <FlaskConical size={16} /> Modellvergleich ({availablePrompts.length} Aufnahmen)
          </h2>
          {availablePrompts.length === 0 && (
            <button className="btn btn-soft" onClick={onJumpToRecorder}>
              Referenz-Clips aufnehmen
            </button>
          )}
        </div>

        <div className="grid-4" style={{ marginBottom: '0.85rem' }}>
          {FILE_BENCHMARK_ENGINES.map((id) => {
            const cap = ENGINE_REGISTRY[id];
            const checked = selectedEngines.includes(id);
            return (
              <label
                key={id}
                className={`engine-card ${checked ? 'selected' : ''}`}
                style={{ cursor: 'pointer' }}
              >
                <div style={{ display: 'flex', alignItems: 'center', gap: '0.45rem' }}>
                  <input
                    type="checkbox"
                    checked={checked}
                    disabled={isRunning}
                    onChange={() => toggleEngine(id)}
                  />
                  <span className="engine-card-title">{cap.shortLabel}</span>
                </div>
                <div className="engine-card-meta">
                  <span className="badge badge-neutral">~{cap.approxDownloadMb} MB</span>
                  <span className={`badge ${cap.has30sPadding ? 'badge-warning' : 'badge-success'}`}>
                    {cap.has30sPadding ? '30s-Padding' : 'Variable-Length'}
                  </span>
                </div>
                <p className="engine-card-desc">{cap.architecture}</p>
              </label>
            );
          })}

          <div className="engine-card" style={{ cursor: 'default', background: 'var(--surface-muted)' }}>
            <div className="engine-card-title">Edge On-Device API (Live-Vergleich)</div>
            <div className="engine-card-meta">
              <span className={`badge ${edgeStatus?.supported ? 'badge-success' : 'badge-neutral'}`}>
                {edgeStatus?.supported ? `Lokal bereit (${edgeStatus.status})` : 'Nicht lokal verfügbar'}
              </span>
            </div>
            <p className="engine-card-desc">
              Die W3C SpeechRecognition API akzeptiert keine WAV-Dateien direkt – bitte im Tab{' '}
              <strong>Diktat-Studio</strong> live mit demselben Mikrofon vergleichen (strikt{' '}
              <code className="mono">processLocally=true</code>).
            </p>
          </div>
        </div>

        <div style={{ display: 'flex', alignItems: 'center', gap: '0.75rem', flexWrap: 'wrap' }}>
          <button
            className="btn btn-primary"
            disabled={isRunning || selectedEngines.length === 0 || availablePrompts.length === 0}
            onClick={() => void runBenchmark()}
          >
            <Play size={15} /> {isRunning ? 'Benchmark läuft...' : 'Benchmark auf echten Aufnahmen starten'}
          </button>

          {summaries.length > 0 && (
            <>
              <button className="btn" onClick={exportMarkdown}>
                <Download size={15} /> Gate-Report (.md)
              </button>
              <button className="btn" onClick={exportJson}>
                <Download size={15} /> Rohdaten (.json)
              </button>
            </>
          )}
        </div>

        {(isRunning || statusText) && (
          <div style={{ marginTop: '0.85rem' }}>
            <div style={{ fontSize: '0.8rem', marginBottom: 4, color: 'var(--text-muted)' }}>
              {statusText} ({progressPct} %)
            </div>
            <div className="progress-track">
              <div className="progress-fill" style={{ width: `${progressPct}%` }} />
            </div>
          </div>
        )}
      </div>

      {errors.map((e) => (
        <div key={e.engineId} className="alert alert-danger">
          <AlertTriangle size={16} style={{ flexShrink: 0, marginTop: 2 }} />
          <div>
            <strong>{ENGINE_REGISTRY[e.engineId].shortLabel}:</strong> {e.message}
          </div>
        </div>
      ))}

      {summaries.length > 0 && (
        <div className="card" style={{ overflowX: 'auto' }}>
          <div className="card-header">
            <h2 className="card-title">Phase-2 Entscheidungs-Matrix</h2>
          </div>

          <table className="data-table">
            <thead>
              <tr>
                <th>Engine</th>
                <th>Ladezeit</th>
                <th>WER</th>
                <th>Med-Recall</th>
                <th>Dosierung</th>
                <th>Negations-Erhalt</th>
                <th>LASA-Fehler</th>
                <th>Kurz (3–5 s)</th>
                <th>Lang-RTF (12–20 s)</th>
                <th>Stille-Halluz.</th>
                <th>Peak-RAM</th>
                <th>Gate-Urteil</th>
              </tr>
            </thead>
            <tbody>
              {summaries.map((s) => (
                <tr key={s.engineId}>
                  <td>
                    <strong>{s.engineLabel}</strong>
                    <div className="mono" style={{ fontSize: '0.73rem', color: 'var(--text-muted)' }}>
                      {s.resolvedModelId}
                    </div>
                  </td>
                  <td className="mono">{(s.loadTimeMs / 1000).toFixed(1)} s</td>
                  <td className="mono" style={{ fontWeight: 700 }}>{s.overallWerPct} %</td>
                  <td className="mono" style={{ fontWeight: 700 }}>{s.medTermRecallPct} %</td>
                  <td className="mono" style={{ fontWeight: 700 }}>{s.dosageAccuracyPct} %</td>
                  <td className="mono" style={{ fontWeight: 700 }}>
                    {s.negationPreservationPct !== null ? `${s.negationPreservationPct} %` : '–'}
                  </td>
                  <td className="mono" style={{ fontWeight: 700 }}>
                    {s.lasaSwapRatePct !== null ? `${s.lasaSwapCount} (${s.lasaSwapRatePct} %)` : '–'}
                  </td>
                  <td className="mono">
                    {s.avgShortLatencyMs !== null ? `${s.avgShortLatencyMs} ms (RTF ${s.avgShortRtf})` : '–'}
                  </td>
                  <td className="mono">
                    {s.avgLongRtf !== null ? `${s.avgLongRtf} (${s.avgLongLatencyMs} ms)` : '–'}
                  </td>
                  <td className="mono">{s.silenceHallucinationRatePct} %</td>
                  <td className="mono">{s.peakMemoryMb !== null ? `${s.peakMemoryMb} MB` : 'n/a'}</td>
                  <td>
                    <span
                      className={`badge ${
                        s.gateVerdict === 'PATH_A_READY'
                          ? 'badge-success'
                          : s.gateVerdict === 'PATH_B_FINETUNE'
                            ? 'badge-warning'
                            : 'badge-danger'
                      }`}
                    >
                      {s.gateVerdict === 'PATH_A_READY' && <CheckCircle2 size={12} />}
                      {s.gateVerdict}
                    </span>
                    <div style={{ fontSize: '0.74rem', color: 'var(--text-muted)', marginTop: 4 }}>
                      {s.gateReason}
                    </div>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>

          {summaries.map((s) =>
            s.topMissedMedTerms.length > 0 ? (
              <div key={`${s.engineId}-missed`} style={{ marginTop: '0.85rem' }}>
                <strong style={{ fontSize: '0.82rem' }}>
                  Verfehlte Fachbegriffe ({s.engineLabel}) – direkter Input für Lexikon oder Phase 3:
                </strong>
                <div className="prompt-pill-list" style={{ marginTop: 6 }}>
                  {s.topMissedMedTerms.map((t) => (
                    <span key={t.term} className="badge badge-danger">
                      {t.term} ({t.count}×)
                    </span>
                  ))}
                </div>
              </div>
            ) : null
          )}
        </div>
      )}
    </div>
  );
}
