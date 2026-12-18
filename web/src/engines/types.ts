import type { SegmentationStrategy } from '../audio/segmentation';

export type EngineId =
  | 'primeline-whisper-tiny-de'
  | 'nemo-fastconformer-de-115m'
  | 'mediform-parakeet-medical-de'
  | 'edge-local-speech';

export type ModelSourceMode = 'offline-local' | 'huggingface-hub';
export type ComputeDevice = 'wasm' | 'webgpu';

export interface EngineCapabilities {
  id: EngineId;
  label: string;
  shortLabel: string;
  architecture: string;
  license: string;
  parameters: string;
  approxDownloadMb: number;
  minRecommendedRamGb: number;
  has30sPadding: boolean;
  segmentation: SegmentationStrategy;
  supportsOfflineLocal: boolean;
  supportsFileBenchmark: boolean;
  description: string;
  localModelDir: string;
  defaultRemoteRepo: string;
}

export interface EngineLoadOptions {
  engineId: EngineId;
  sourceMode: ModelSourceMode;
  device: ComputeDevice;
  /** Optional override for Hugging Face repo ID or local folder name */
  customModelPath?: string;
  /** Maximum WASM threads when crossOriginIsolated is true */
  numThreads?: number;
}

export interface EngineLoadProgress {
  status: 'idle' | 'downloading' | 'initializing' | 'ready' | 'error';
  progressPct: number;
  file?: string;
  message: string;
}

export interface WordConfidence {
  word: string;
  confidence: number;
}

export interface TranscribeResult {
  engineId: EngineId;
  rawText: string;
  audioDurationMs: number;
  inferenceMs: number;
  rtf: number;
  peakMemoryMb?: number;
  skippedSilence?: boolean;
  wordConfidences?: WordConfidence[];
}

export type WorkerInboundMessage =
  | {
      type: 'load';
      requestId: string;
      options: EngineLoadOptions;
    }
  | {
      type: 'transcribe';
      requestId: string;
      samples: Float32Array;
      sampleRate: number;
      enableHotwordBiasing?: boolean;
    }
  | {
      type: 'dispose';
      requestId: string;
    };

export type WorkerOutboundMessage =
  | {
      type: 'progress';
      requestId: string;
      progress: EngineLoadProgress;
    }
  | {
      type: 'loaded';
      requestId: string;
      loadTimeMs: number;
      resolvedModelId: string;
      actualDevice: ComputeDevice;
      threadsUsed: number;
    }
  | {
      type: 'result';
      requestId: string;
      result: TranscribeResult;
    }
  | {
      type: 'disposed';
      requestId: string;
    }
  | {
      type: 'error';
      requestId: string;
      error: string;
    };
