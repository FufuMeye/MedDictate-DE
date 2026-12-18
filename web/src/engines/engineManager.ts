import { sampleBrowserMemoryMb } from './hardware';
import type {
  ComputeDevice,
  EngineId,
  EngineLoadOptions,
  EngineLoadProgress,
  TranscribeResult,
  WorkerInboundMessage,
  WorkerOutboundMessage,
} from './types';

export interface LoadedEngineMeta {
  engineId: EngineId;
  resolvedModelId: string;
  loadTimeMs: number;
  actualDevice: ComputeDevice;
  threadsUsed: number;
  memoryAfterLoadMb?: number;
}

interface PendingRequest {
  resolve: (value: unknown) => void;
  reject: (err: Error) => void;
  onProgress?: (progress: EngineLoadProgress) => void;
}

/**
 * Manages the active STT Web Worker lifecycle, serializes inference calls,
 * and frees WASM/ONNX memory cleanly whenever switching between engines.
 */
export class SttEngineManager {
  private worker: Worker | null = null;
  private activeEngineId: EngineId | null = null;
  private pending = new Map<string, PendingRequest>();
  private reqCounter = 0;

  public getActiveEngineId(): EngineId | null {
    return this.activeEngineId;
  }

  public async load(
    options: EngineLoadOptions,
    onProgress?: (progress: EngineLoadProgress) => void
  ): Promise<LoadedEngineMeta> {
    if (options.engineId === 'edge-local-speech') {
      await this.dispose();
      this.activeEngineId = 'edge-local-speech';
      onProgress?.({
        status: 'ready',
        progressPct: 100,
        message: 'Edge On-Device Speech API ausgewählt (Start prüft lokales de-DE-Paket).',
      });
      return {
        engineId: 'edge-local-speech',
        resolvedModelId: 'edge-processLocally-de-DE',
        loadTimeMs: 0,
        actualDevice: 'wasm',
        threadsUsed: 1,
        memoryAfterLoadMb: await sampleBrowserMemoryMb(),
      };
    }

    // Release previous worker cleanly when switching engines to keep 8 GB clinic PC RAM low
    if (this.activeEngineId !== options.engineId) {
      await this.dispose();
      this.worker = this.createWorker(options.engineId);
      this.activeEngineId = options.engineId;
    }

    const requestId = this.nextId();
    const loaded = (await this.send(
      { type: 'load', requestId, options },
      requestId,
      onProgress
    )) as {
      loadTimeMs: number;
      resolvedModelId: string;
      actualDevice: ComputeDevice;
      threadsUsed: number;
    };

    const memoryAfterLoadMb = await sampleBrowserMemoryMb();
    return {
      engineId: options.engineId,
      ...loaded,
      memoryAfterLoadMb,
    };
  }

  public async transcribe(
    samples: Float32Array,
    sampleRate = 16000,
    enableHotwordBiasing = false
  ): Promise<TranscribeResult> {
    if (!this.worker || !this.activeEngineId || this.activeEngineId === 'edge-local-speech') {
      throw new Error('Keine ONNX/WASM-Engine geladen.');
    }

    const requestId = this.nextId();
    // Clone so transfer to worker doesn't detach caller's buffer (needed for Benchmark multi-engine reuse)
    const copy = new Float32Array(samples);
    const result = (await this.send(
      { type: 'transcribe', requestId, samples: copy, sampleRate, enableHotwordBiasing },
      requestId,
      undefined,
      [copy.buffer]
    )) as TranscribeResult;

    const peakMemoryMb = await sampleBrowserMemoryMb();
    return { ...result, peakMemoryMb };
  }

  public async dispose(): Promise<void> {
    if (this.worker) {
      const w = this.worker;
      this.worker = null;
      try {
        const requestId = this.nextId();
        w.postMessage({ type: 'dispose', requestId } satisfies WorkerInboundMessage);
      } catch {
        // ignore
      }
      w.terminate();
    }

    for (const [, req] of this.pending) {
      req.reject(new Error('Engine wurde zurückgesetzt.'));
    }
    this.pending.clear();
    this.activeEngineId = null;
  }

  private createWorker(engineId: Exclude<EngineId, 'edge-local-speech'>): Worker {
    let worker: Worker;
    switch (engineId) {
      case 'primeline-whisper-tiny-de':
        worker = new Worker(new URL('./whisperTransformers.worker.ts', import.meta.url), {
          type: 'module',
        });
        break;
      case 'nemo-fastconformer-de-115m':
        worker = new Worker(new URL('./fastConformerSherpa.worker.ts', import.meta.url), {
          type: 'module',
        });
        break;
      case 'mediform-parakeet-medical-de':
        worker = new Worker(new URL('./parakeetOnnx.worker.ts', import.meta.url), {
          type: 'module',
        });
        break;
    }

    worker.onmessage = (event: MessageEvent<WorkerOutboundMessage>) => {
      const msg = event.data;
      const req = this.pending.get(msg.requestId);
      if (!req) return;

      if (msg.type === 'progress') {
        req.onProgress?.(msg.progress);
        return;
      }

      this.pending.delete(msg.requestId);
      if (msg.type === 'error') {
        req.reject(new Error(msg.error));
      } else if (msg.type === 'loaded') {
        req.resolve({
          loadTimeMs: msg.loadTimeMs,
          resolvedModelId: msg.resolvedModelId,
          actualDevice: msg.actualDevice,
          threadsUsed: msg.threadsUsed,
        });
      } else if (msg.type === 'result') {
        req.resolve(msg.result);
      } else if (msg.type === 'disposed') {
        req.resolve(undefined);
      }
    };

    worker.onerror = (err) => {
      const message = err.message || 'Unbekannter Web-Worker-Fehler';
      for (const [id, req] of this.pending) {
        req.reject(new Error(message));
        this.pending.delete(id);
      }
    };

    return worker;
  }

  private send(
    msg: WorkerInboundMessage,
    requestId: string,
    onProgress?: (progress: EngineLoadProgress) => void,
    transfer: Transferable[] = []
  ): Promise<unknown> {
    if (!this.worker) {
      return Promise.reject(new Error('Web Worker ist nicht initialisiert.'));
    }
    return new Promise((resolve, reject) => {
      this.pending.set(requestId, { resolve, reject, onProgress });
      this.worker!.postMessage(msg, transfer);
    });
  }

  private nextId(): string {
    this.reqCounter += 1;
    return `req-${this.reqCounter}-${Date.now()}`;
  }
}
