/// <reference lib="webworker" />
import { env, pipeline } from '@huggingface/transformers';
import { computeRms } from '../audio/wav';
import { ENGINE_REGISTRY } from '../config/engines';
import type { ComputeDevice, WorkerInboundMessage, WorkerOutboundMessage } from './types';

type AsrPipeline = (
  audio: Float32Array,
  options?: Record<string, unknown>
) => Promise<{ text: string } | Array<{ text: string }>>;

let transcriber: AsrPipeline | null = null;
let loadedModelKey = '';

const KNOWN_WHISPER_HALLUCINATIONS = [
  /^untertitel(?:\s+der|\s+von)?\s+.*$/i,
  /^vielen\s+dank\s+fürs?\s+(?:zuschauen|zuhören)[.!]?$/i,
  /^danke\s+fürs?\s+(?:zuschauen|zuhören)[.!]?$/i,
  /^bis\s+zum\s+nächsten\s+mal[.!]?$/i,
  /^copyright\s+.*$/i,
];

function post(msg: WorkerOutboundMessage): void {
  self.postMessage(msg);
}

function resolveThreads(requested?: number): number {
  const isolated = Boolean((self as unknown as { crossOriginIsolated?: boolean }).crossOriginIsolated);
  if (!isolated) return 1;
  const cores = typeof navigator !== 'undefined' ? navigator.hardwareConcurrency || 4 : 4;
  return Math.max(1, Math.min(requested ?? cores - 1, 4));
}

self.onmessage = async (event: MessageEvent<WorkerInboundMessage>) => {
  const msg = event.data;

  if (msg.type === 'dispose') {
    transcriber = null;
    loadedModelKey = '';
    post({ type: 'disposed', requestId: msg.requestId });
    return;
  }

  if (msg.type === 'load') {
    const startMs = performance.now();
    try {
      const cap = ENGINE_REGISTRY['primeline-whisper-tiny-de'];
      const { sourceMode, device, customModelPath, numThreads } = msg.options;
      const threadsUsed = resolveThreads(numThreads);

      // Always serve ONNX Runtime WASM binaries from our own self-hosted /wasm/ folder
      if (env.backends?.onnx?.wasm) {
        env.backends.onnx.wasm.wasmPaths = '/wasm/';
        env.backends.onnx.wasm.numThreads = threadsUsed;
      }

      if (sourceMode === 'offline-local') {
        env.allowRemoteModels = false;
        env.allowLocalModels = true;
        env.localModelPath = '/models/';
      } else {
        env.allowRemoteModels = true;
        env.allowLocalModels = true;
        env.localModelPath = '/models/';
      }

      const resolvedModelId =
        customModelPath?.trim() ||
        (sourceMode === 'offline-local' ? cap.localModelDir : cap.defaultRemoteRepo);

      const cacheKey = `${sourceMode}:${device}:${resolvedModelId}`;
      if (transcriber && loadedModelKey === cacheKey) {
        post({
          type: 'loaded',
          requestId: msg.requestId,
          loadTimeMs: 0,
          resolvedModelId,
          actualDevice: device,
          threadsUsed,
        });
        return;
      }

      post({
        type: 'progress',
        requestId: msg.requestId,
        progress: {
          status: 'downloading',
          progressPct: 5,
          message: `Lade Whisper-Modell (${resolvedModelId})...`,
        },
      });

      const actualDevice: ComputeDevice = device;
      const loaded = await pipeline('automatic-speech-recognition', resolvedModelId, {
        device: actualDevice,
        dtype: {
          encoder_model: 'q8',
          decoder_model_merged: 'q8',
        },
        progress_callback: (info: { status?: string; progress?: number; file?: string }) => {
          const pct = typeof info.progress === 'number' ? Math.round(info.progress) : 25;
          post({
            type: 'progress',
            requestId: msg.requestId,
            progress: {
              status: info.status === 'ready' ? 'initializing' : 'downloading',
              progressPct: Math.min(99, Math.max(5, pct)),
              file: info.file,
              message: info.file
                ? `Lade ${info.file} (${Math.round(pct)} %)...`
                : 'Initialisiere ONNX WASM Runtime...',
            },
          });
        },
      });

      transcriber = loaded as unknown as AsrPipeline;
      loadedModelKey = cacheKey;

      post({
        type: 'progress',
        requestId: msg.requestId,
        progress: {
          status: 'ready',
          progressPct: 100,
          message: `Bereit (${resolvedModelId}, ${threadsUsed} Thread${threadsUsed > 1 ? 's' : ''})`,
        },
      });

      post({
        type: 'loaded',
        requestId: msg.requestId,
        loadTimeMs: Math.round(performance.now() - startMs),
        resolvedModelId,
        actualDevice,
        threadsUsed,
      });
    } catch (err) {
      post({
        type: 'error',
        requestId: msg.requestId,
        error: `Whisper-Ladefehler: ${err instanceof Error ? err.message : String(err)}`,
      });
    }
    return;
  }

  if (msg.type === 'transcribe') {
    try {
      if (!transcriber) {
        throw new Error('Whisper-Modell ist nicht geladen.');
      }

      const audioDurationMs = Math.max(1, (msg.samples.length / msg.sampleRate) * 1000);
      const rms = computeRms(msg.samples);

      // Silence / low-noise hallucination guard: skip decoder entirely on silence
      if (rms < 0.0045) {
        post({
          type: 'result',
          requestId: msg.requestId,
          result: {
            engineId: 'primeline-whisper-tiny-de',
            rawText: '',
            audioDurationMs,
            inferenceMs: 1,
            rtf: 0.001,
            skippedSilence: true,
          },
        });
        return;
      }

      const startMs = performance.now();
      const isLongFile = audioDurationMs > 28000;

      const output = await transcriber(msg.samples, {
        language: 'german',
        task: 'transcribe',
        return_timestamps: false,
        ...(isLongFile ? { chunk_length_s: 28, stride_length_s: 4 } : {}),
      });

      const inferenceMs = Math.max(1, performance.now() - startMs);
      let rawText = Array.isArray(output)
        ? output.map((item) => item.text).join(' ').trim()
        : (output.text ?? '').trim();

      // Suppress classic Whisper silence hallucinations when input energy was borderline quiet
      if (rms < 0.012 && KNOWN_WHISPER_HALLUCINATIONS.some((re) => re.test(rawText))) {
        rawText = '';
      }

      post({
        type: 'result',
        requestId: msg.requestId,
        result: {
          engineId: 'primeline-whisper-tiny-de',
          rawText,
          audioDurationMs: Math.round(audioDurationMs),
          inferenceMs: Math.round(inferenceMs),
          rtf: Number((inferenceMs / audioDurationMs).toFixed(3)),
        },
      });
    } catch (err) {
      post({
        type: 'error',
        requestId: msg.requestId,
        error: `Whisper-Transkriptionsfehler: ${err instanceof Error ? err.message : String(err)}`,
      });
    }
  }
};
