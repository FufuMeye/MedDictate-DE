import type { HardwareReport } from '../engines/hardware';

export type SlmModelId =
  | 'med-arztbrief-lfm25-1.2b'
  | 'lfm2-350m'
  | 'lfm25-1.2b'
  | 'qwen3-0.6b'
  | 'smollm3-3b';
export type SlmDevicePreference = 'auto' | 'webgpu' | 'wasm';
export type SlmGenerationMode = 'draft' | 'polish';

export interface SlmModelSpec {
  id: SlmModelId;
  label: string;
  shortLabel: string;
  repoId: string;
  parameters: string;
  architecture: string;
  license: string;
  sizeWebGpuMb: number;
  sizeWasmMb: number;
  minRamGb: number;
  dtypeWebGpu: 'q4f16' | 'q4';
  dtypeWasm: 'q4' | 'q4f16';
  /** Some models (Qwen3, SmolLM3) support disabling chain-of-thought reasoning */
  disableThinkingStrategy: 'none' | 'qwen3_flag' | 'smollm3_system';
  summary: string;
}

export const SLM_MODELS: Record<SlmModelId, SlmModelSpec> = {
  'med-arztbrief-lfm25-1.2b': {
    id: 'med-arztbrief-lfm25-1.2b',
    label: 'Med-Arztbrief LFM2.5 1.2B DE (Feingetunt · 799 MB)',
    shortLabel: 'Med-Arztbrief 1.2B',
    repoId: 'YayaMe13/med-arztbrief-lfm25-1.2b-de-onnx',
    parameters: '1.2B',
    architecture: 'Hybrid Conv+Attention (LoRA DE-Med)',
    license: 'CC-BY-NC-4.0',
    sizeWebGpuMb: 799,
    sizeWasmMb: 885,
    minRamGb: 4,
    dtypeWebGpu: 'q4f16',
    dtypeWasm: 'q4',
    disableThinkingStrategy: 'none',
    summary: 'Empfohlen · 799 MB · 0 % Halluz. / 95,5 % Zahlen-Erhalt (Arztbrief-Finetuning)',
  },
  'lfm2-350m': {
    id: 'lfm2-350m',
    label: 'LFM2 350M (Ultra-Leicht · 243 MB)',
    shortLabel: 'LFM2 350M',
    repoId: 'onnx-community/LFM2-350M-ONNX',
    parameters: '350M',
    architecture: 'Hybrid Conv+Attention',
    license: 'LFM-1.0',
    sizeWebGpuMb: 243,
    sizeWasmMb: 280,
    minRamGb: 4,
    dtypeWebGpu: 'q4f16',
    dtypeWasm: 'q4',
    disableThinkingStrategy: 'none',
    summary: 'Ultra-Leicht · 243 MB · ab 4 GB RAM (CPU-optimiert)',
  },
  'lfm25-1.2b': {
    id: 'lfm25-1.2b',
    label: 'LFM2.5 1.2B Basis (Ungetunt · 725 MB)',
    shortLabel: 'LFM2.5 Basis',
    repoId: 'LiquidAI/LFM2.5-1.2B-Instruct-ONNX',
    parameters: '1.2B',
    architecture: 'Hybrid Conv+Attention',
    license: 'LFM-1.0',
    sizeWebGpuMb: 725,
    sizeWasmMb: 811,
    minRamGb: 4,
    dtypeWebGpu: 'q4f16',
    dtypeWasm: 'q4',
    disableThinkingStrategy: 'none',
    summary: 'Basismodell · 725 MB · ab 4–8 GB RAM (CPU & WebGPU)',
  },
  'qwen3-0.6b': {
    id: 'qwen3-0.6b',
    label: 'Qwen3 0.6B (Kompakt · 543 MB)',
    shortLabel: 'Qwen3 0.6B',
    repoId: 'onnx-community/Qwen3-0.6B-ONNX',
    parameters: '600M',
    architecture: 'Dense Transformer',
    license: 'Apache-2.0',
    sizeWebGpuMb: 543,
    sizeWasmMb: 877,
    minRamGb: 4,
    dtypeWebGpu: 'q4f16',
    dtypeWasm: 'q4',
    disableThinkingStrategy: 'qwen3_flag',
    summary: 'Kompakt · 543 MB · Apache-2.0 · ab 4–8 GB RAM',
  },
  'smollm3-3b': {
    id: 'smollm3-3b',
    label: 'SmolLM3 3B (Präzision · 2,03 GB)',
    shortLabel: 'SmolLM3 3B',
    repoId: 'HuggingFaceTB/SmolLM3-3B-ONNX',
    parameters: '3B',
    architecture: 'Dense Transformer (DE)',
    license: 'Apache-2.0',
    sizeWebGpuMb: 2026,
    sizeWasmMb: 2711,
    minRamGb: 8,
    dtypeWebGpu: 'q4f16',
    dtypeWasm: 'q4f16',
    disableThinkingStrategy: 'smollm3_system',
    summary: 'Präzision · 2,03 GB · WebGPU empfohlen (ab 8 GB RAM)',
  },
};

export const SLM_MODEL_ORDER: SlmModelId[] = [
  'med-arztbrief-lfm25-1.2b',
  'lfm2-350m',
  'lfm25-1.2b',
  'qwen3-0.6b',
  'smollm3-3b',
];

export function recommendSlmForHardware(hardware: HardwareReport | null): SlmModelId {
  if (!hardware) return 'med-arztbrief-lfm25-1.2b';
  if (hardware.deviceMemoryGb !== null && hardware.deviceMemoryGb <= 4) {
    return 'lfm2-350m';
  }
  return 'med-arztbrief-lfm25-1.2b';
}
