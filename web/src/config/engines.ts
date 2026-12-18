import type { EngineCapabilities, EngineId } from '../engines/types';

export const ENGINE_REGISTRY: Record<EngineId, EngineCapabilities> = {
  'mediform-parakeet-medical-de': {
    id: 'mediform-parakeet-medical-de',
    label: 'Med-Parakeet 627M (Präzision)',
    shortLabel: 'Parakeet 627M',
    architecture: 'FastConformer-TDT INT8',
    license: 'CC-BY-NC-4.0',
    parameters: '627M',
    approxDownloadMb: 707,
    minRecommendedRamGb: 8,
    has30sPadding: false,
    segmentation: 'short-vad',
    supportsOfflineLocal: true,
    supportsFileBenchmark: true,
    description: 'Präzision · 707 MB · ab 8 GB RAM',
    localModelDir: 'mediform-parakeet-medical-de',
    defaultRemoteRepo:
      'https://huggingface.co/YayaMe13/med-parakeet-627m-de-onnx/resolve/main',
  },
  'nemo-fastconformer-de-115m': {
    id: 'nemo-fastconformer-de-115m',
    label: 'Med-FastConformer 115M (Leichtgewicht)',
    shortLabel: 'FastConformer 115M',
    architecture: 'FastConformer-RNNT INT8',
    license: 'CC-BY-NC-4.0',
    parameters: '115M',
    approxDownloadMb: 149,
    minRecommendedRamGb: 4,
    has30sPadding: false,
    segmentation: 'short-vad',
    supportsOfflineLocal: true,
    supportsFileBenchmark: true,
    description: 'Leichtgewicht · 149 MB · ab 4 GB RAM',
    localModelDir: 'nemo-fastconformer-de-115m',
    defaultRemoteRepo:
      'https://huggingface.co/YayaMe13/med-fastconformer-115m-de-onnx/resolve/main',
  },
  'edge-local-speech': {
    id: 'edge-local-speech',
    label: 'Edge Lokal (Browser-API)',
    shortLabel: 'Edge Lokal',
    architecture: 'On-Device Web Speech API',
    license: 'Browser-integriert',
    parameters: 'System',
    approxDownloadMb: 0,
    minRecommendedRamGb: 4,
    has30sPadding: false,
    segmentation: 'browser-native',
    supportsOfflineLocal: true,
    supportsFileBenchmark: false,
    description: 'Lokal ohne Download (Edge de-DE)',
    localModelDir: '',
    defaultRemoteRepo: '',
  },
  'primeline-whisper-tiny-de': {
    id: 'primeline-whisper-tiny-de',
    label: 'Whisper-Tiny DE (38M)',
    shortLabel: 'Whisper-Tiny 38M',
    architecture: 'Whisper INT8',
    license: 'Apache-2.0',
    parameters: '38M',
    approxDownloadMb: 61,
    minRecommendedRamGb: 4,
    has30sPadding: true,
    segmentation: 'whisper-batch-vad',
    supportsOfflineLocal: true,
    supportsFileBenchmark: true,
    description: 'Referenzmodell · 61 MB',
    localModelDir: 'primeline-whisper-tiny-de',
    defaultRemoteRepo: 'onnx-community/whisper-tiny',
  },
};

/** Primary production models hosted directly on the site */
export const PUBLIC_MODELS: EngineId[] = [
  'mediform-parakeet-medical-de',
  'nemo-fastconformer-de-115m',
];

export const ENGINE_ORDER: EngineId[] = [
  'mediform-parakeet-medical-de',
  'nemo-fastconformer-de-115m',
  'edge-local-speech',
  'primeline-whisper-tiny-de',
];
