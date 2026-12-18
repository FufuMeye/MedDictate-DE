import { useEffect, useRef, useState } from 'react';
import { Mic, Square, Play, Download, Upload, CheckCircle2, Trash2 } from 'lucide-react';
import { decodeAudioFileTo16kMono, MicrophoneCapture } from '../audio/microphone';
import { concatFloat32Arrays, encodeWav16kMono, TARGET_SAMPLE_RATE } from '../audio/wav';
import {
  ALL_EVAL_PROMPTS,
  BENCH_CATEGORY_LABELS,
  MEDASR_BENCH_DE_PROMPTS,
  REAL_EVAL_PROMPTS,
  type RecordedEvalClip,
} from '../benchmark/prompts';
import type { BenchCategory } from '../benchmark/metrics';

interface EvalRecorderViewProps {
  recordings: Record<string, RecordedEvalClip>;
  onSaveRecording: (clip: RecordedEvalClip) => void;
  onDeleteRecording: (promptId: string) => void;
}

export function EvalRecorderView({
  recordings,
  onSaveRecording,
  onDeleteRecording,
}: EvalRecorderViewProps) {
  const [suite, setSuite] = useState<'medasr-bench-de' | 'quick-set'>('medasr-bench-de');
  const [categoryFilter, setCategoryFilter] = useState<'all' | BenchCategory>('all');
  const [selectedIdx, setSelectedIdx] = useState(0);
  const [isRecording, setIsRecording] = useState(false);
  const [rms, setRms] = useState(0);
  const [elapsedMs, setElapsedMs] = useState(0);
  const [error, setError] = useState<string | null>(null);

  const micRef = useRef<MicrophoneCapture | null>(null);
  const chunksRef = useRef<Float32Array[]>([]);
  const timerRef = useRef<number | null>(null);
  const startTimeRef = useRef<number>(0);

  const suitePrompts = suite === 'medasr-bench-de' ? MEDASR_BENCH_DE_PROMPTS : REAL_EVAL_PROMPTS;
  const visiblePrompts =
    suite === 'medasr-bench-de' && categoryFilter !== 'all'
      ? suitePrompts.filter((p) => p.benchCategory === categoryFilter)
      : suitePrompts;

  const safeIdx = Math.min(selectedIdx, Math.max(0, visiblePrompts.length - 1));
  const prompt = visiblePrompts[safeIdx] ?? suitePrompts[0];
  const currentClip = recordings[prompt.id];
  const recordedInSuite = suitePrompts.filter((p) => Boolean(recordings[p.id])).length;

  useEffect(() => {
    return () => {
      micRef.current?.stop();
      if (timerRef.current) window.clearInterval(timerRef.current);
    };
  }, []);

  const startRec = async () => {
    setError(null);
    chunksRef.current = [];
    setElapsedMs(0);
    try {
      const mic = new MicrophoneCapture();
      micRef.current = mic;
      startTimeRef.current = performance.now();
      await mic.start((samples, frameRms) => {
        chunksRef.current.push(samples);
        setRms(frameRms);
      });
      setIsRecording(true);
      timerRef.current = window.setInterval(() => {
        setElapsedMs(Math.round(performance.now() - startTimeRef.current));
      }, 100);
    } catch (err) {
      setError(`Mikrofon konnte nicht gestartet werden: ${err instanceof Error ? err.message : String(err)}`);
    }
  };

  const stopRec = () => {
    micRef.current?.stop();
    micRef.current = null;
    if (timerRef.current) {
      window.clearInterval(timerRef.current);
      timerRef.current = null;
    }
    setIsRecording(false);
    setRms(0);

    if (chunksRef.current.length > 0) {
      const merged = concatFloat32Arrays(chunksRef.current);
      const durationMs = Math.round((merged.length / TARGET_SAMPLE_RATE) * 1000);
      onSaveRecording({
        promptId: prompt.id,
        samples: merged,
        durationMs,
        recordedAt: new Date().toISOString(),
      });
    }
  };

  const playClip = (clip: RecordedEvalClip) => {
    const blob = encodeWav16kMono(clip.samples);
    const url = URL.createObjectURL(blob);
    const audio = new Audio(url);
    audio.onended = () => URL.revokeObjectURL(url);
    void audio.play();
  };

  const downloadClip = (clip: RecordedEvalClip) => {
    const blob = encodeWav16kMono(clip.samples);
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `${clip.promptId}.wav`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const handleImportWavs = async (files: FileList | null) => {
    if (!files) return;
    setError(null);
    let imported = 0;
    for (const file of Array.from(files)) {
      const base = file.name.replace(/\.[^.]+$/, '');
      const matched = ALL_EVAL_PROMPTS.find((p) => p.id.toLowerCase() === base.toLowerCase());
      if (!matched) continue;
      try {
        const decoded = await decodeAudioFileTo16kMono(file);
        onSaveRecording({
          promptId: matched.id,
          samples: decoded.samples,
          durationMs: Math.round(decoded.durationMs),
          recordedAt: new Date().toISOString(),
        });
        imported += 1;
      } catch (err) {
        setError(`Fehler bei ${file.name}: ${err instanceof Error ? err.message : String(err)}`);
      }
    }
    if (imported === 0 && !error) {
      setError('Keine passende Prompt-ID im Dateinamen gefunden (z. B. short-01.wav, long-01.wav).');
    }
  };

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '1rem' }}>
      <div className="card">
        <div className="card-header">
          <div style={{ display: 'flex', flexDirection: 'column', gap: '0.45rem' }}>
            <div style={{ display: 'flex', gap: '0.45rem', flexWrap: 'wrap' }}>
              <button
                className={`btn ${suite === 'medasr-bench-de' ? 'btn-primary' : ''}`}
                disabled={isRecording}
                onClick={() => {
                  setSuite('medasr-bench-de');
                  setCategoryFilter('all');
                  setSelectedIdx(0);
                }}
              >
                MedASR-Bench-DE Gold-Set (60 Sätze)
              </button>
              <button
                className={`btn ${suite === 'quick-set' ? 'btn-primary' : ''}`}
                disabled={isRecording}
                onClick={() => {
                  setSuite('quick-set');
                  setCategoryFilter('all');
                  setSelectedIdx(0);
                }}
              >
                Schnell-Set (35 Sätze)
              </button>
            </div>
            <h2 className="card-title">
              Fortschritt ({suite === 'medasr-bench-de' ? 'MedASR-Bench-DE' : 'Schnell-Set'}):{' '}
              {recordedInSuite} / {suitePrompts.length} Clips aufgenommen
            </h2>
          </div>
          <label className="btn" style={{ cursor: 'pointer' }}>
            <Upload size={15} /> Vorhandene WAV-Clips laden (z. B. bench-lasa-01.wav)
            <input
              type="file"
              accept="audio/*"
              multiple
              style={{ display: 'none' }}
              onChange={(e) => void handleImportWavs(e.target.files)}
            />
          </label>
        </div>

        <div className="progress-track" style={{ marginBottom: '0.85rem' }}>
          <div
            className="progress-fill"
            style={{ width: `${Math.round((recordedInSuite / suitePrompts.length) * 100)}%` }}
          />
        </div>

        {suite === 'medasr-bench-de' && (
          <div className="prompt-pill-list" style={{ marginBottom: '0.65rem' }}>
            <button
              className={`btn ${categoryFilter === 'all' ? 'btn-primary' : ''}`}
              style={{ padding: '0.25rem 0.55rem', fontSize: '0.75rem' }}
              disabled={isRecording}
              onClick={() => {
                setCategoryFilter('all');
                setSelectedIdx(0);
              }}
            >
              Alle (60)
            </button>
            {(Object.keys(BENCH_CATEGORY_LABELS) as BenchCategory[]).map((cat) => {
              const catItems = MEDASR_BENCH_DE_PROMPTS.filter((p) => p.benchCategory === cat);
              const catDone = catItems.filter((p) => Boolean(recordings[p.id])).length;
              return (
                <button
                  key={cat}
                  className={`btn ${categoryFilter === cat ? 'btn-primary' : ''}`}
                  style={{ padding: '0.25rem 0.55rem', fontSize: '0.75rem' }}
                  disabled={isRecording}
                  onClick={() => {
                    setCategoryFilter(cat);
                    setSelectedIdx(0);
                  }}
                >
                  {BENCH_CATEGORY_LABELS[cat]} ({catDone}/{catItems.length})
                </button>
              );
            })}
          </div>
        )}

        <div className="prompt-pill-list">
          {visiblePrompts.map((p, idx) => {
            const done = Boolean(recordings[p.id]);
            const active = idx === safeIdx;
            return (
              <button
                key={p.id}
                className={`btn ${active ? 'btn-primary' : done ? 'btn-soft' : ''}`}
                style={{ padding: '0.28rem 0.55rem', fontSize: '0.75rem' }}
                onClick={() => !isRecording && setSelectedIdx(idx)}
              >
                {done && <CheckCircle2 size={12} />} {p.id}
              </button>
            );
          })}
        </div>
      </div>

      <div className="card">
        <div className="card-header">
          <div>
            <span className="badge badge-info" style={{ marginRight: 6 }}>
              {prompt.id}
            </span>
            <span className="badge badge-neutral" style={{ marginRight: 6 }}>
              {prompt.specialty}
            </span>
            <span className="badge badge-warning">
              Ziel: {prompt.targetDurationSec} s ({prompt.category === 'short' ? 'Kurz-Satz' : prompt.category === 'long' ? 'Lang-Block' : 'Stille / Rauschen'})
            </span>
          </div>
          <div style={{ display: 'flex', gap: '0.4rem' }}>
            <button
              className="btn"
              disabled={isRecording || safeIdx === 0}
              onClick={() => setSelectedIdx((i) => Math.max(0, i - 1))}
            >
              Zurück
            </button>
            <button
              className="btn"
              disabled={isRecording || safeIdx === visiblePrompts.length - 1}
              onClick={() => setSelectedIdx((i) => Math.min(visiblePrompts.length - 1, i + 1))}
            >
              Weiter
            </button>
          </div>
        </div>

        {prompt.category === 'silence' ? (
          <div className="alert alert-warning" style={{ marginBottom: '0.9rem' }}>
            <strong>Nicht sprechen!</strong> Nimm {prompt.targetDurationSec} Sekunden normale Raumstille /
            Bürogeräusche ({prompt.specialty}) auf, um Whisper- &amp; ASR-Halluzinationen zu testen.
          </div>
        ) : (
          <div
            style={{
              background: 'var(--surface-muted)',
              border: '1px solid var(--border)',
              borderRadius: 8,
              padding: '1rem',
              fontSize: '1.08rem',
              lineHeight: 1.65,
              marginBottom: '0.85rem',
            }}
          >
            {prompt.text}
          </div>
        )}

        {(prompt.medTerms.length > 0 ||
          prompt.dosages.length > 0 ||
          (prompt.negations?.length ?? 0) > 0 ||
          (prompt.lasaConfusers?.length ?? 0) > 0) && (
          <div style={{ display: 'flex', flexWrap: 'wrap', gap: '0.4rem', marginBottom: '0.9rem' }}>
            {prompt.medTerms.map((t) => (
              <span key={t} className="badge badge-info">
                Fachbegriff: {t}
              </span>
            ))}
            {prompt.dosages.map((d) => (
              <span key={d} className="badge badge-warning">
                Dosierung/Wert: {d}
              </span>
            ))}
            {(prompt.negations ?? []).map((n) => (
              <span key={n} className="badge badge-danger">
                Negation: {n}
              </span>
            ))}
            {(prompt.lasaConfusers ?? []).slice(0, 3).map((l) => (
              <span key={l} className="badge badge-neutral">
                LASA-Verwechslungsgefahr: {l}
              </span>
            ))}
          </div>
        )}

        <div style={{ display: 'flex', alignItems: 'center', gap: '0.75rem', flexWrap: 'wrap' }}>
          {!isRecording ? (
            <button className="btn btn-primary" onClick={() => void startRec()}>
              <Mic size={16} /> {currentClip ? 'Neu aufnehmen' : 'Aufnahme starten'}
            </button>
          ) : (
            <button className="btn btn-danger" onClick={stopRec}>
              <Square size={15} /> Stoppen ({(elapsedMs / 1000).toFixed(1)} s)
            </button>
          )}

          {isRecording && (
            <div className="waveform-bar-track" style={{ maxWidth: 260 }}>
              <div
                className="waveform-bar-fill speaking"
                style={{ width: `${Math.min(100, Math.round(rms * 420))}%` }}
              />
            </div>
          )}

          {currentClip && !isRecording && (
            <>
              <span className="badge badge-success">
                Aufgenommen: {(currentClip.durationMs / 1000).toFixed(1)} s
              </span>
              <button className="btn" onClick={() => playClip(currentClip)}>
                <Play size={15} /> Anhören
              </button>
              <button className="btn" onClick={() => downloadClip(currentClip)}>
                <Download size={15} /> Als {prompt.id}.wav speichern
              </button>
              <button className="btn" onClick={() => onDeleteRecording(prompt.id)}>
                <Trash2 size={15} /> Verwerfen
              </button>
            </>
          )}
        </div>

        {error && (
          <div className="alert alert-danger" style={{ marginTop: '0.75rem' }}>
            {error}
          </div>
        )}
      </div>
    </div>
  );
}
