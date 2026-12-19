import { useEffect, useMemo, useRef, useState } from 'react';
import {
  Mic,
  Square,
  Upload,
  Copy,
  Check,
  Download,
  Trash2,
  Eye,
  Settings2,
  AlertCircle,
  ChevronDown,
  ChevronUp,
  FileText,
} from 'lucide-react';
import { decodeAudioFileTo16kMono, MicrophoneCapture } from '../audio/microphone';
import { AdaptiveAudioSegmenter, type EmittedSegment } from '../audio/segmentation';
import { concatFloat32Arrays, TARGET_SAMPLE_RATE } from '../audio/wav';
import { ENGINE_REGISTRY, PUBLIC_MODELS } from '../config/engines';
import { EdgeLocalSpeechAdapter, type EdgeLocalAvailabilityStatus } from '../engines/edgeLocalSpeech';
import { SttEngineManager, type LoadedEngineMeta } from '../engines/engineManager';
import type { HardwareReport } from '../engines/hardware';
import type {
  ComputeDevice,
  EngineId,
  EngineLoadProgress,
  ModelSourceMode,
  WordConfidence,
} from '../engines/types';
import { DICTATION_COMMAND_GROUPS } from '../postprocess/dictationCommands';
import { suggestDrugCandidates } from '../postprocess/fuzzyDrugMatcher';
import { MEDICAL_ACRONYM_EXAMPLES } from '../postprocess/medicalAcronyms';
import { suggestClinicalTermCandidates } from '../postprocess/medicalOrthography';
import { runMedicalPostProcess, type PostProcessOptions } from '../postprocess/pipeline';

interface DictationStudioProps {
  selectedEngine: EngineId;
  onSelectEngine: (id: EngineId) => void;
  sourceMode: ModelSourceMode;
  onChangeSourceMode: (mode: ModelSourceMode) => void;
  device: ComputeDevice;
  onChangeDevice: (dev: ComputeDevice) => void;
  customModelPaths: Partial<Record<EngineId, string>>;
  onChangeCustomModelPath: (engineId: EngineId, value: string) => void;
  postProcessOptions: PostProcessOptions;
  onChangePostProcessOptions: (opts: PostProcessOptions) => void;
  hardware: HardwareReport | null;
  edgeStatus: EdgeLocalAvailabilityStatus | null;
  onSendToLetter?: (text: string) => void;
}

interface ReviewItem {
  word: string;
  confidence: number;
  candidates: string[];
}

export function DictationStudio({
  selectedEngine,
  onSelectEngine,
  sourceMode,
  onChangeSourceMode,
  device,
  onChangeDevice,
  customModelPaths,
  onChangeCustomModelPath,
  postProcessOptions,
  onChangePostProcessOptions,
  hardware,
  edgeStatus,
  onSendToLetter,
}: DictationStudioProps) {
  const managerRef = useRef<SttEngineManager | null>(null);
  const micRef = useRef<MicrophoneCapture | null>(null);
  const segmenterRef = useRef<AdaptiveAudioSegmenter | null>(null);
  const edgeAdapterRef = useRef<EdgeLocalSpeechAdapter | null>(null);
  const pttChunksRef = useRef<Float32Array[]>([]);
  const queueRef = useRef<Array<{ samples: Float32Array; reason: string }>>([]);
  const processingQueueRef = useRef(false);

  const [loadProgress, setLoadProgress] = useState<EngineLoadProgress>({
    status: 'idle',
    progressPct: 0,
    message: 'Nicht geladen',
  });
  const [loadedMeta, setLoadedMeta] = useState<LoadedEngineMeta | null>(null);
  const [isListening, setIsListening] = useState(false);
  const [isPushToTalk, setIsPushToTalk] = useState(false);
  const [rms, setRms] = useState(0);
  const [isVoiceActive, setIsVoiceActive] = useState(false);
  const [bufferedMs, setBufferedMs] = useState(0);
  const [queueDepth, setQueueDepth] = useState(0);
  const [interimText, setInterimText] = useState('');
  const [lastRtf, setLastRtf] = useState<number | null>(null);

  const [rawTranscript, setRawTranscript] = useState('');
  const [editedText, setEditedText] = useState('');
  const [manualEdited, setManualEdited] = useState(false);
  const [showRawView, setShowRawView] = useState(false);
  const [showAdvanced, setShowAdvanced] = useState(false);
  const [showCommandGuide, setShowCommandGuide] = useState(false);
  const [enableHotwordBiasing, setEnableHotwordBiasing] = useState(false);
  const enableHotwordBiasingRef = useRef(false);
  const [wordConfidences, setWordConfidences] = useState<WordConfidence[]>([]);
  const [dismissedWords, setDismissedWords] = useState<Set<string>>(() => new Set());
  const [copied, setCopied] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const cap = ENGINE_REGISTRY[selectedEngine];
  const isLoadedForSelected = loadedMeta?.engineId === selectedEngine && loadProgress.status === 'ready';
  const isLoading = loadProgress.status === 'downloading' || loadProgress.status === 'initializing';

  const postOutput = useMemo(
    () => runMedicalPostProcess(rawTranscript, postProcessOptions),
    [rawTranscript, postProcessOptions]
  );
  const displayFormatted = manualEdited ? editedText : postOutput.formattedText;

  // Build 1-click uncertain-word & LASA candidate review list
  const reviewItems: ReviewItem[] = useMemo(() => {
    if (!displayFormatted.trim()) return [];
    const seen = new Set<string>();
    const items: ReviewItem[] = [];

    for (const wc of wordConfidences) {
      if (wc.confidence >= 0.78 || wc.word.length < 5) continue;
      const lower = wc.word.toLowerCase();
      if (seen.has(lower) || dismissedWords.has(lower)) continue;
      // Only show if this word is still present in the current document text
      if (!new RegExp(`\\b${wc.word.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')}\\b`).test(displayFormatted)) {
        continue;
      }
      seen.add(lower);
      const drugCands = suggestDrugCandidates(wc.word, 3);
      const termCands = suggestClinicalTermCandidates(wc.word, 3);
      const mergedCands = Array.from(new Set([...drugCands, ...termCands])).slice(0, 3);
      items.push({
        word: wc.word,
        confidence: wc.confidence,
        candidates: mergedCands,
      });
    }
    return items.slice(0, 8);
  }, [wordConfidences, displayFormatted, dismissedWords]);

  useEffect(() => {
    managerRef.current = new SttEngineManager();
    return () => {
      micRef.current?.stop();
      edgeAdapterRef.current?.stop();
      void managerRef.current?.dispose();
    };
  }, []);

  const handleLoadEngine = async (overrideEngine?: EngineId) => {
    if (!managerRef.current) return;
    const targetId = overrideEngine ?? selectedEngine;
    const targetCap = ENGINE_REGISTRY[targetId];
    setError(null);
    stopDictation();
    setLoadProgress({ status: 'downloading', progressPct: 5, message: `Lade ${targetCap.shortLabel} …` });

    try {
      const meta = await managerRef.current.load(
        {
          engineId: targetId,
          sourceMode,
          device,
          customModelPath: customModelPaths[targetId],
          numThreads: hardware?.recommendedWasmThreads,
        },
        (progress) => setLoadProgress(progress)
      );
      setLoadedMeta(meta);
      setLoadProgress({
        status: 'ready',
        progressPct: 100,
        message: 'Bereit',
      });
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      setError(msg);
      setLoadProgress({ status: 'error', progressPct: 0, message: 'Ladefehler' });
    }
  };

  const enqueueAudio = (samples: Float32Array, reason: string) => {
    queueRef.current.push({ samples, reason });
    setQueueDepth(queueRef.current.length);
    void drainQueue();
  };

  const drainQueue = async () => {
    if (processingQueueRef.current || !managerRef.current) return;
    processingQueueRef.current = true;
    try {
      while (queueRef.current.length > 0) {
        const next = queueRef.current.shift()!;
        setQueueDepth(queueRef.current.length + 1);
        const res = await managerRef.current.transcribe(
          next.samples,
          TARGET_SAMPLE_RATE,
          enableHotwordBiasingRef.current
        );

        if (res.rawText.trim()) {
          setRawTranscript((prev) => {
            const joined = prev ? `${prev} ${res.rawText.trim()}` : res.rawText.trim();
            setManualEdited(false);
            return joined;
          });
          setLastRtf(res.rtf);
          if (res.wordConfidences && res.wordConfidences.length > 0) {
            setWordConfidences((prev) => [...prev, ...res.wordConfidences!]);
          }
        }
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      processingQueueRef.current = false;
      setQueueDepth(0);
    }
  };

  const startVadDictation = async () => {
    setError(null);
    if (selectedEngine === 'edge-local-speech') {
      try {
        const adapter = new EdgeLocalSpeechAdapter();
        edgeAdapterRef.current = adapter;
        await adapter.start({
          onInterim: (text) => setInterimText(text),
          onFinal: (text) => {
            setInterimText('');
            if (!text) return;
            setRawTranscript((prev) => {
              setManualEdited(false);
              return prev ? `${prev} ${text}` : text;
            });
          },
          onError: (msg) => setError(msg),
          onEnd: () => {
            setIsListening(false);
            setInterimText('');
          },
        });
        setIsListening(true);
      } catch (err) {
        setError(err instanceof Error ? err.message : String(err));
      }
      return;
    }

    if (!isLoadedForSelected) {
      await handleLoadEngine();
      if (!managerRef.current || managerRef.current.getActiveEngineId() !== selectedEngine) {
        return;
      }
    }

    try {
      const strategy = cap.segmentation === 'whisper-batch-vad' ? 'whisper-batch-vad' : 'short-vad';
      const segmenter = new AdaptiveAudioSegmenter({ strategy });
      segmenterRef.current = segmenter;

      const mic = new MicrophoneCapture();
      micRef.current = mic;
      await mic.start((samples, frameRms) => {
        setRms(frameRms);
        const emitted: EmittedSegment | null = segmenter.pushFrame(samples, frameRms);
        const st = segmenter.getState();
        setIsVoiceActive(st.isSpeaking);
        setBufferedMs(Math.round(st.bufferedDurationMs));
        if (emitted) {
          enqueueAudio(emitted.samples, emitted.reason);
        }
      });
      setIsListening(true);
      setIsPushToTalk(false);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    }
  };

  const stopDictation = () => {
    if (selectedEngine === 'edge-local-speech') {
      edgeAdapterRef.current?.stop();
      edgeAdapterRef.current = null;
    }
    micRef.current?.stop();
    micRef.current = null;

    const remaining = segmenterRef.current?.flush();
    if (remaining) {
      enqueueAudio(remaining.samples, 'manual-flush');
    }
    segmenterRef.current = null;
    setIsListening(false);
    setIsPushToTalk(false);
    setIsVoiceActive(false);
    setBufferedMs(0);
    setRms(0);
    setInterimText('');
  };

  const startPushToTalk = async () => {
    if (selectedEngine === 'edge-local-speech') {
      await startVadDictation();
      return;
    }
    if (!isLoadedForSelected) {
      setError('Bitte zuerst das Modell laden.');
      return;
    }
    setError(null);
    pttChunksRef.current = [];
    try {
      const mic = new MicrophoneCapture();
      micRef.current = mic;
      await mic.start((samples, frameRms) => {
        pttChunksRef.current.push(samples);
        setRms(frameRms);
        setIsVoiceActive(true);
        const totalSamples = pttChunksRef.current.reduce((s, c) => s + c.length, 0);
        setBufferedMs(Math.round((totalSamples / TARGET_SAMPLE_RATE) * 1000));
      });
      setIsPushToTalk(true);
      setIsListening(true);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    }
  };

  const stopPushToTalk = () => {
    micRef.current?.stop();
    micRef.current = null;
    setIsListening(false);
    setIsPushToTalk(false);
    setIsVoiceActive(false);
    setRms(0);
    setBufferedMs(0);

    if (pttChunksRef.current.length > 0) {
      const merged = concatFloat32Arrays(pttChunksRef.current);
      pttChunksRef.current = [];
      if (merged.length >= TARGET_SAMPLE_RATE * 0.35) {
        enqueueAudio(merged, 'push-to-talk');
      }
    }
  };

  const handleUploadAudio = async (file: File | undefined) => {
    if (!file) return;
    if (selectedEngine === 'edge-local-speech') {
      setError('Dateiupload erfordert Parakeet 627M oder FastConformer 115M.');
      return;
    }
    if (!isLoadedForSelected) {
      await handleLoadEngine();
      if (!managerRef.current || managerRef.current.getActiveEngineId() !== selectedEngine) {
        return;
      }
    }
    setError(null);
    try {
      const decoded = await decodeAudioFileTo16kMono(file);
      enqueueAudio(decoded.samples, `upload:${file.name}`);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    }
  };

  const applyReviewReplacement = (wrongWord: string, replacement: string) => {
    const escaped = wrongWord.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
    const updated = displayFormatted.replace(new RegExp(`\\b${escaped}\\b`, 'g'), replacement);
    setEditedText(updated);
    setManualEdited(true);
    setDismissedWords((prev) => new Set(prev).add(wrongWord.toLowerCase()));
  };

  const copyForKis = async () => {
    await navigator.clipboard.writeText(displayFormatted);
    setCopied(true);
    setTimeout(() => setCopied(false), 1800);
  };

  const downloadText = (ext: 'txt' | 'md') => {
    const blob = new Blob([displayFormatted], { type: 'text/plain;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `befund-${new Date().toISOString().slice(0, 19).replace(/[:T]/g, '-')}.${ext}`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const clearAll = () => {
    setRawTranscript('');
    setEditedText('');
    setManualEdited(false);
    setWordConfidences([]);
    setDismissedWords(new Set());
    setLastRtf(null);
  };

  return (
    <div className="studio-shell">
      {/* Compact Model Control Strip */}
      <div className="control-strip">
        <div className="model-segmented" role="radiogroup" aria-label="Sprachmodell">
          {PUBLIC_MODELS.map((id) => {
            const item = ENGINE_REGISTRY[id];
            const active = selectedEngine === id;
            return (
              <button
                key={id}
                type="button"
                role="radio"
                aria-checked={active}
                className={`model-seg-btn ${active ? 'active' : ''}`}
                onClick={() => {
                  onSelectEngine(id);
                  setError(null);
                }}
              >
                <span>{item.shortLabel}</span>
                <span className="model-seg-meta">{item.approxDownloadMb} MB</span>
              </button>
            );
          })}
        </div>

        <div className="control-right">
          <div className="status-indicator">
            <span
              className={`status-dot ${
                isLoadedForSelected
                  ? 'ready'
                  : isLoading
                    ? 'loading'
                    : loadProgress.status === 'error'
                      ? 'error'
                      : ''
              }`}
            />
            <span>
              {isLoadedForSelected
                ? `Bereit (${loadedMeta?.threadsUsed ?? 1} Threads)`
                : isLoading
                  ? `${loadProgress.progressPct} %`
                  : 'Nicht geladen'}
            </span>
          </div>

          <button
            className={`btn ${isLoadedForSelected ? '' : 'btn-primary'}`}
            onClick={() => void handleLoadEngine()}
            disabled={isLoading}
          >
            {isLoading ? 'Lädt …' : isLoadedForSelected ? 'Neu laden' : 'Modell laden'}
          </button>

          <button
            className={`btn btn-ghost ${showAdvanced ? 'active' : ''}`}
            onClick={() => setShowAdvanced((v) => !v)}
            title="Erweiterte Modelloptionen"
            aria-label="Erweiterte Modelloptionen"
          >
            <Settings2 size={15} />
          </button>
        </div>
      </div>

      {isLoading && (
        <div className="progress-track">
          <div className="progress-fill" style={{ width: `${loadProgress.progressPct}%` }} />
        </div>
      )}

      {showAdvanced && (
        <div className="advanced-drawer">
          <label className="toggle-label">
            Quelle:
            <select
              className="select"
              value={sourceMode}
              onChange={(e) => onChangeSourceMode(e.target.value as ModelSourceMode)}
            >
              <option value="offline-local">Lokal (/models/)</option>
              <option value="huggingface-hub">Hugging Face Hub</option>
            </select>
          </label>

          <label className="toggle-label">
            Backend:
            <select
              className="select"
              value={device}
              onChange={(e) => onChangeDevice(e.target.value as ComputeDevice)}
            >
              <option value="wasm">CPU (WASM)</option>
              <option value="webgpu">WebGPU</option>
            </select>
          </label>

          <button
            className={`btn ${selectedEngine === 'edge-local-speech' ? 'btn-soft' : ''}`}
            onClick={() => onSelectEngine('edge-local-speech')}
            disabled={edgeStatus !== null && !edgeStatus.supported}
          >
            Edge Lokal API
          </button>

          <input
            className="input"
            style={{ flex: 1, minWidth: 180 }}
            value={customModelPaths[selectedEngine] ?? ''}
            onChange={(e) => onChangeCustomModelPath(selectedEngine, e.target.value)}
            placeholder="Optionaler Modellpfad"
          />
        </div>
      )}

      {error && (
        <div className="alert alert-danger">
          <AlertCircle size={15} style={{ flexShrink: 0, marginTop: 2 }} />
          <div>{error}</div>
        </div>
      )}

      {/* Primary Document Sheet */}
      <div className="doc-sheet">
        <div className="doc-toolbar">
          <div className="doc-toolbar-group">
            {!isListening ? (
              <>
                <button
                  className="btn btn-primary"
                  onClick={() => void startVadDictation()}
                  disabled={isLoading}
                >
                  <Mic size={15} /> Diktieren
                </button>
                {selectedEngine !== 'edge-local-speech' && (
                  <button
                    className="btn"
                    disabled={isLoading || !isLoadedForSelected}
                    onMouseDown={() => void startPushToTalk()}
                    onMouseUp={stopPushToTalk}
                    onMouseLeave={() => isPushToTalk && stopPushToTalk()}
                  >
                    Push-to-Talk
                  </button>
                )}
              </>
            ) : (
              <button className="btn btn-danger" onClick={stopDictation}>
                <span className="pulse-dot" /> <Square size={13} /> Stopp
              </button>
            )}

            {selectedEngine !== 'edge-local-speech' && (
              <label className="btn btn-ghost" style={{ cursor: 'pointer' }}>
                <Upload size={14} /> Audiodatei
                <input
                  type="file"
                  accept="audio/*"
                  style={{ display: 'none' }}
                  onChange={(e) => {
                    void handleUploadAudio(e.target.files?.[0]);
                    e.target.value = '';
                  }}
                />
              </label>
            )}

            {(isListening || queueDepth > 0) && (
              <>
                <div className="level-meter" aria-hidden="true">
                  <div
                    className={`level-meter-fill ${isVoiceActive ? 'speaking' : ''}`}
                    style={{ width: `${Math.min(100, Math.round(rms * 420))}%` }}
                  />
                </div>
                <span className="mono" style={{ fontSize: '0.75rem', color: 'var(--text-muted)' }}>
                  {queueDepth > 0 ? `Verarbeite (${queueDepth})` : `${(bufferedMs / 1000).toFixed(1)} s`}
                </span>
              </>
            )}
          </div>

          <div className="doc-toolbar-group">
            <button
              className={`btn btn-ghost ${showRawView ? 'btn-soft' : ''}`}
              onClick={() => setShowRawView((v) => !v)}
            >
              <Eye size={14} /> Rohtext
            </button>
            {onSendToLetter && (
              <button
                className="btn btn-ghost"
                onClick={() => onSendToLetter(displayFormatted)}
                disabled={!displayFormatted}
                title="Text in den Arztbrief-Tab übernehmen"
              >
                <FileText size={14} /> In Arztbrief
              </button>
            )}
            <button className="btn" onClick={() => void copyForKis()} disabled={!displayFormatted}>
              {copied ? <Check size={14} /> : <Copy size={14} />}
              {copied ? 'Kopiert' : 'Kopieren'}
            </button>
            <button className="btn btn-ghost" onClick={() => downloadText('txt')} disabled={!displayFormatted}>
              <Download size={14} /> .txt
            </button>
            <button className="btn btn-ghost" onClick={() => downloadText('md')} disabled={!displayFormatted}>
              .md
            </button>
            <button
              className="btn btn-ghost"
              onClick={clearAll}
              disabled={!rawTranscript && !editedText}
              aria-label="Text leeren"
              title="Text leeren"
            >
              <Trash2 size={14} />
            </button>
          </div>
        </div>

        <div className={`doc-body ${showRawView ? 'split' : ''}`}>
          <div className="doc-pane">
            {showRawView && <div className="doc-pane-label">Befundtext</div>}
            <textarea
              className="doc-textarea"
              value={displayFormatted}
              onChange={(e) => {
                setEditedText(e.target.value);
                setManualEdited(true);
              }}
              placeholder={interimText || 'Diktat starten oder Audiodatei laden …'}
              aria-label="Befundtext"
            />
          </div>

          {showRawView && (
            <div className="doc-pane">
              <div className="doc-pane-label">Rohtext</div>
              <textarea
                className="doc-textarea raw"
                value={rawTranscript}
                readOnly
                placeholder="Unbearbeitete Modellausgabe …"
                aria-label="Rohtext"
              />
            </div>
          )}
        </div>

        {/* 1-Click Uncertain-Word & LASA Review Strip (only visible when uncertain words exist) */}
        {reviewItems.length > 0 && (
          <div className="review-strip">
            <div className="review-strip-head">
              Prüfhinweise (niedrige akustische Sicherheit)
            </div>
            <div className="review-chips">
              {reviewItems.map((item) => (
                <span key={item.word} className="review-item">
                  <span className="review-word">{item.word}</span>
                  <span className="review-conf mono">{Math.round(item.confidence * 100)} %</span>
                  {item.candidates.map((cand) => (
                    <button
                      key={cand}
                      type="button"
                      className="review-cand-btn"
                      onClick={() => applyReviewReplacement(item.word, cand)}
                    >
                      {cand}
                    </button>
                  ))}
                </span>
              ))}
            </div>
          </div>
        )}

        <div className="doc-footer-bar">
          <div className="format-pills">
            <label className="toggle-label">
              <input
                type="checkbox"
                checked={postProcessOptions.enableDictationCommands}
                onChange={(e) => {
                  setManualEdited(false);
                  onChangePostProcessOptions({
                    ...postProcessOptions,
                    enableDictationCommands: e.target.checked,
                  });
                }}
              />
              Diktierbefehle
            </label>
            <label className="toggle-label">
              <input
                type="checkbox"
                checked={postProcessOptions.clinical.formatVitalsAndUnits}
                onChange={(e) => {
                  setManualEdited(false);
                  onChangePostProcessOptions({
                    ...postProcessOptions,
                    clinical: {
                      ...postProcessOptions.clinical,
                      formatVitalsAndUnits: e.target.checked,
                    },
                  });
                }}
              />
              Vitalwerte &amp; Einheiten
            </label>
            <label className="toggle-label">
              <input
                type="checkbox"
                checked={postProcessOptions.clinical.formatDosingSchedules}
                onChange={(e) => {
                  setManualEdited(false);
                  onChangePostProcessOptions({
                    ...postProcessOptions,
                    clinical: {
                      ...postProcessOptions.clinical,
                      formatDosingSchedules: e.target.checked,
                    },
                  });
                }}
              />
              Dosierungen
            </label>
            <label className="toggle-label">
              <input
                type="checkbox"
                checked={postProcessOptions.clinical.useClinicalAbbreviations}
                onChange={(e) => {
                  setManualEdited(false);
                  onChangePostProcessOptions({
                    ...postProcessOptions,
                    clinical: {
                      ...postProcessOptions.clinical,
                      useClinicalAbbreviations: e.target.checked,
                    },
                  });
                }}
              />
              Abkürzungen
            </label>
            <label className="toggle-label">
              <input
                type="checkbox"
                checked={enableHotwordBiasing}
                onChange={(e) => {
                  setEnableHotwordBiasing(e.target.checked);
                  enableHotwordBiasingRef.current = e.target.checked;
                }}
              />
              Arznei-Hotwords (Beam)
            </label>
          </div>

          <span className="mono" style={{ fontSize: '0.73rem', color: 'var(--text-muted)' }}>
            {lastRtf !== null ? `RTF ${lastRtf.toFixed(2)}` : cap.description}
          </span>
        </div>
      </div>

      {/* Subtle Visible Voice-Command & Acronym Reference Bar */}
      <div className="command-guide-card">
        <div className="command-guide-bar">
          <div className="command-quick-list">
            <span className="command-guide-label">Sprachbefehle</span>
            <span className="command-chip">Neue Zeile</span>
            <span className="command-chip">Neuer Absatz</span>
            <span className="command-chip">Aufzählung</span>
            <span className="command-chip">Lösch das</span>
            <span className="command-chip">Satz löschen</span>
            <span className="command-chip">Überschrift Befund</span>
          </div>
          <button
            type="button"
            className="btn btn-ghost"
            onClick={() => setShowCommandGuide((v) => !v)}
            aria-expanded={showCommandGuide}
          >
            {showCommandGuide ? 'Weniger' : 'Alle Befehle'}
            {showCommandGuide ? <ChevronUp size={13} /> : <ChevronDown size={13} />}
          </button>
        </div>

        {showCommandGuide && (
          <div className="command-guide-body">
            <div className="command-guide-grid">
              {DICTATION_COMMAND_GROUPS.map((group) => (
                <div key={group.title} className="command-group">
                  <div className="command-group-title">{group.title}</div>
                  <dl className="command-dl">
                    {group.items.map((item) => (
                      <div key={item.spoken} className="command-dl-row">
                        <dt>{item.spoken}</dt>
                        <dd>{item.effect}</dd>
                      </div>
                    ))}
                  </dl>
                </div>
              ))}
            </div>
            <div className="command-acronyms-row">
              <span className="command-group-title">Erkannte Kürzel (Auszug)</span>
              <div className="command-acronym-pills">
                {MEDICAL_ACRONYM_EXAMPLES.map((ac) => (
                  <span key={ac} className="command-chip mono">
                    {ac}
                  </span>
                ))}
              </div>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
