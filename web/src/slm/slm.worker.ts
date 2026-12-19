/// <reference lib="webworker" />
import {
  AutoModelForCausalLM,
  AutoTokenizer,
  env,
  InterruptableStoppingCriteria,
  TextStreamer,
} from '@huggingface/transformers';
import { SLM_MODELS, type SlmDevicePreference, type SlmModelId } from './slmRegistry';
import type { ChatMessage } from './slotPrompts';

export interface SlmLoadRequest {
  type: 'load';
  requestId: string;
  modelId: SlmModelId;
  devicePreference: SlmDevicePreference;
  isLocalHost: boolean;
  numThreads?: number;
}

export interface SlmGenerateRequest {
  type: 'generate';
  requestId: string;
  messages: ChatMessage[];
  maxNewTokens?: number;
}

export interface SlmInterruptRequest {
  type: 'interrupt';
}

export interface SlmDisposeRequest {
  type: 'dispose';
  requestId: string;
}

export type SlmWorkerInbound =
  | SlmLoadRequest
  | SlmGenerateRequest
  | SlmInterruptRequest
  | SlmDisposeRequest;

export type SlmWorkerOutbound =
  | {
      type: 'progress';
      requestId: string;
      progressPct: number;
      file?: string;
      message: string;
    }
  | {
      type: 'loaded';
      requestId: string;
      modelId: SlmModelId;
      actualDevice: 'webgpu' | 'wasm';
      dtype: string;
      loadTimeMs: number;
    }
  | {
      type: 'token';
      requestId: string;
      text: string;
      tokensPerSec: number;
    }
  | {
      type: 'generated';
      requestId: string;
      text: string;
      tokenCount: number;
      tokensPerSec: number;
      elapsedMs: number;
    }
  | { type: 'disposed'; requestId: string }
  | { type: 'error'; requestId: string; message: string };

// eslint-disable-next-line @typescript-eslint/no-explicit-any
let tokenizer: any = null;
// eslint-disable-next-line @typescript-eslint/no-explicit-any
let model: any = null;
let loadedKey = '';
let loadedModelId: SlmModelId | null = null;
let loadedDevice: 'webgpu' | 'wasm' = 'wasm';
let loadedDtype = 'q4';
let activeStoppingCriteria: InterruptableStoppingCriteria | null = null;

function post(msg: SlmWorkerOutbound): void {
  self.postMessage(msg);
}

async function detectWebGpuInWorker(): Promise<boolean> {
  try {
    const nav = self.navigator as Navigator & { gpu?: { requestAdapter: () => Promise<unknown> } };
    if (!nav?.gpu) return false;
    const adapter = await nav.gpu.requestAdapter();
    return Boolean(adapter);
  } catch {
    return false;
  }
}

function resolveThreads(requested?: number): number {
  const isolated = Boolean((self as unknown as { crossOriginIsolated?: boolean }).crossOriginIsolated);
  if (!isolated) return 1;
  const cores = typeof navigator !== 'undefined' ? navigator.hardwareConcurrency || 4 : 4;
  return Math.max(1, Math.min(requested ?? cores - 1, 4));
}

async function disposeLoaded(): Promise<void> {
  try {
    if (model && typeof model.dispose === 'function') {
      await model.dispose();
    }
  } catch {
    // Ignore disposal errors
  }
  model = null;
  tokenizer = null;
  loadedKey = '';
  loadedModelId = null;
}

self.onmessage = async (event: MessageEvent<SlmWorkerInbound>) => {
  const msg = event.data;

  if (msg.type === 'interrupt') {
    activeStoppingCriteria?.interrupt();
    return;
  }

  if (msg.type === 'dispose') {
    activeStoppingCriteria?.interrupt();
    await disposeLoaded();
    post({ type: 'disposed', requestId: msg.requestId });
    return;
  }

  if (msg.type === 'load') {
    const startMs = performance.now();
    try {
      const spec = SLM_MODELS[msg.modelId];
      const webGpuOk = await detectWebGpuInWorker();
      const actualDevice: 'webgpu' | 'wasm' =
        msg.devicePreference === 'wasm'
          ? 'wasm'
          : msg.devicePreference === 'webgpu'
            ? webGpuOk
              ? 'webgpu'
              : 'wasm'
            : webGpuOk
              ? 'webgpu'
              : 'wasm';

      const dtype = actualDevice === 'webgpu' ? spec.dtypeWebGpu : spec.dtypeWasm;
      const cacheKey = `${spec.id}:${actualDevice}:${dtype}`;

      if (model && tokenizer && loadedKey === cacheKey) {
        post({
          type: 'loaded',
          requestId: msg.requestId,
          modelId: spec.id,
          actualDevice: loadedDevice,
          dtype: loadedDtype,
          loadTimeMs: 0,
        });
        return;
      }

      await disposeLoaded();

      if (env.backends?.onnx?.wasm) {
        env.backends.onnx.wasm.wasmPaths = msg.isLocalHost
          ? '/wasm/'
          : 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/';
        env.backends.onnx.wasm.numThreads = resolveThreads(msg.numThreads);
      }
      env.allowRemoteModels = true;
      env.allowLocalModels = false;
      env.useBrowserCache = true;

      // One-time cache refresh for the tiny 177 KB .onnx graph header (keeps the 800 MB .onnx_data cached!)
      if (spec.id === 'med-arztbrief-lfm25-1.2b' && typeof caches !== 'undefined') {
        try {
          const cache = await caches.open('transformers-cache');
          const markerKey = 'https://meddictate.local/cache-marker/lfm25-v2-stdconv-opset21';
          const hasMarker = await cache.match(markerKey);
          if (!hasMarker) {
            const keys = await cache.keys();
            for (const req of keys) {
              if (
                req.url.includes('med-arztbrief-lfm25-1.2b-de-onnx') &&
                req.url.endsWith('.onnx') &&
                !req.url.endsWith('.onnx_data')
              ) {
                await cache.delete(req);
              }
            }
            await cache.put(markerKey, new Response('ok'));
          }
        } catch {
          // Ignore CacheStorage restrictions
        }
      }

      const fileProgress = new Map<string, { loaded: number; total: number }>();

      const onProgress = (ev: {
        status?: string;
        file?: string;
        progress?: number;
        loaded?: number;
        total?: number;
      }) => {
        if (ev.file && typeof ev.loaded === 'number' && typeof ev.total === 'number' && ev.total > 0) {
          fileProgress.set(ev.file, { loaded: ev.loaded, total: ev.total });
          let sumLoaded = 0;
          let sumTotal = 0;
          for (const entry of fileProgress.values()) {
            sumLoaded += entry.loaded;
            sumTotal += entry.total;
          }
          const pct = sumTotal > 0 ? Math.min(95, Math.round((sumLoaded / sumTotal) * 95)) : 10;
          const mb = Math.round(sumLoaded / 1048576);
          const totalMb = Math.max(1, Math.round(sumTotal / 1048576));
          post({
            type: 'progress',
            requestId: msg.requestId,
            progressPct: pct,
            file: ev.file,
            message: `Lade ${spec.shortLabel} (${mb} / ${totalMb} MB) …`,
          });
        } else if (ev.status === 'initiate' && ev.file) {
          post({
            type: 'progress',
            requestId: msg.requestId,
            progressPct: 4,
            file: ev.file,
            message: `Initialisiere ${spec.shortLabel} …`,
          });
        }
      };

      post({
        type: 'progress',
        requestId: msg.requestId,
        progressPct: 3,
        message: `Lade Tokenizer für ${spec.shortLabel} …`,
      });

      tokenizer = await AutoTokenizer.from_pretrained(spec.repoId, {
        progress_callback: onProgress,
      });

      post({
        type: 'progress',
        requestId: msg.requestId,
        progressPct: 12,
        message: `Lade ${spec.shortLabel} (${actualDevice === 'webgpu' ? 'WebGPU' : 'CPU-WASM'}, ${dtype}) …`,
      });

      model = await AutoModelForCausalLM.from_pretrained(spec.repoId, {
        dtype,
        device: actualDevice,
        progress_callback: onProgress,
      });

      loadedKey = cacheKey;
      loadedModelId = spec.id;
      loadedDevice = actualDevice;
      loadedDtype = dtype;

      post({
        type: 'loaded',
        requestId: msg.requestId,
        modelId: spec.id,
        actualDevice,
        dtype,
        loadTimeMs: Math.round(performance.now() - startMs),
      });
    } catch (err) {
      await disposeLoaded();
      const message = err instanceof Error ? err.message : String(err);
      post({ type: 'error', requestId: msg.requestId, message });
    }
    return;
  }

  if (msg.type === 'generate') {
    if (!model || !tokenizer || !loadedModelId) {
      post({ type: 'error', requestId: msg.requestId, message: 'Kein Sprachmodell geladen.' });
      return;
    }

    const startMs = performance.now();
    const spec = SLM_MODELS[loadedModelId];

    try {
      const templateOpts: Record<string, unknown> = {
        add_generation_prompt: true,
        return_dict: true,
      };
      if (spec.disableThinkingStrategy === 'qwen3_flag') {
        templateOpts.enable_thinking = false;
      }

      const inputs = tokenizer.apply_chat_template(msg.messages, templateOpts);

      let generatedText = '';
      let tokenCount = 0;
      let firstTokenMs: number | null = null;

      const streamer = new TextStreamer(tokenizer, {
        skip_prompt: true,
        skip_special_tokens: true,
        callback_function: (chunk: string) => {
          if (!chunk) return;
          if (firstTokenMs === null) firstTokenMs = performance.now();
          tokenCount += 1;
          generatedText += chunk;
          const genSec = Math.max(0.05, (performance.now() - firstTokenMs) / 1000);
          post({
            type: 'token',
            requestId: msg.requestId,
            text: generatedText,
            tokensPerSec: Number((tokenCount / genSec).toFixed(1)),
          });
        },
      });

      const stoppingCriteria = new InterruptableStoppingCriteria();
      activeStoppingCriteria = stoppingCriteria;

      // Fresh generate() call = completely fresh KV-cache for this single slot!
      // repetition_penalty: 1.0 avoids penalizing exact clinical numbers/terms already in the input prompt
      await model.generate({
        ...inputs,
        max_new_tokens: msg.maxNewTokens ?? 220,
        do_sample: false,
        repetition_penalty: 1.0,
        streamer,
        stopping_criteria: [stoppingCriteria],
      });

      activeStoppingCriteria = null;
      const elapsedMs = Math.round(performance.now() - startMs);
      const genSec = firstTokenMs
        ? Math.max(0.05, (performance.now() - firstTokenMs) / 1000)
        : Math.max(0.05, elapsedMs / 1000);

      post({
        type: 'generated',
        requestId: msg.requestId,
        text: generatedText,
        tokenCount,
        tokensPerSec: Number((tokenCount / genSec).toFixed(1)),
        elapsedMs,
      });
    } catch (err) {
      activeStoppingCriteria = null;
      const message = err instanceof Error ? err.message : String(err);
      post({ type: 'error', requestId: msg.requestId, message });
    }
  }
};
