import type { EngineId } from './types';

export interface HardwareReport {
  cpuCores: number;
  deviceMemoryGb: number | null;
  crossOriginIsolated: boolean;
  wasmSimdSupported: boolean;
  webGpuAvailable: boolean;
  recommendedWasmThreads: number;
  recommendedEngine: EngineId;
  parakeetRamWarning: boolean;
  browserSummary: string;
}

/**
 * Validates minimal WASM SIMD bytecode support in the current browser engine.
 */
export function detectWasmSimd(): boolean {
  try {
    if (typeof WebAssembly === 'undefined') return false;
    // Minimal valid WASM module with v128.const SIMD opcode
    const simdBytes = new Uint8Array([
      0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
      0x01, 0x05, 0x01, 0x60, 0x00, 0x01, 0x7b,
      0x03, 0x02, 0x01, 0x00,
      0x0a, 0x0a, 0x01, 0x08, 0x00, 0x41, 0x00, 0xfd, 0x0f, 0xfd, 0x62, 0x0b,
    ]);
    return WebAssembly.validate(simdBytes);
  } catch {
    return false;
  }
}

export function computeRecommendedThreads(cpuCores: number, crossOriginIsolated: boolean): number {
  if (!crossOriginIsolated) return 1;
  // Leave at least 1 core free for UI & AudioWorklet; cap at 4 to prevent clinic PC fan/CPU spikes
  return Math.max(1, Math.min(cpuCores - 1, 4));
}

export function recommendEngineForHardware(deviceMemoryGb: number | null, cpuCores: number): EngineId {
  if (deviceMemoryGb !== null && deviceMemoryGb <= 4) {
    return 'primeline-whisper-tiny-de';
  }
  if (deviceMemoryGb !== null && deviceMemoryGb >= 16 && cpuCores >= 6) {
    return 'mediform-parakeet-medical-de';
  }
  // Sweet spot for typical 8 GB clinic PCs: 115M variable-length FastConformer (~137 MB INT8)
  return 'nemo-fastconformer-de-115m';
}

export async function inspectHardware(): Promise<HardwareReport> {
  const nav = typeof navigator !== 'undefined' ? navigator : undefined;
  const cpuCores = nav?.hardwareConcurrency ?? 4;
  const deviceMemoryGb =
    nav && 'deviceMemory' in nav && typeof (nav as Navigator & { deviceMemory?: number }).deviceMemory === 'number'
      ? (nav as Navigator & { deviceMemory: number }).deviceMemory
      : null;

  const crossOriginIsolated =
    typeof globalThis !== 'undefined' && Boolean((globalThis as { crossOriginIsolated?: boolean }).crossOriginIsolated);

  const wasmSimdSupported = detectWasmSimd();

  let webGpuAvailable = false;
  if (nav && 'gpu' in nav) {
    try {
      const gpu = (nav as Navigator & { gpu?: { requestAdapter: () => Promise<unknown> } }).gpu;
      if (gpu) {
        const adapter = await gpu.requestAdapter();
        webGpuAvailable = Boolean(adapter);
      }
    } catch {
      webGpuAvailable = false;
    }
  }

  const recommendedWasmThreads = computeRecommendedThreads(cpuCores, crossOriginIsolated);
  const recommendedEngine = recommendEngineForHardware(deviceMemoryGb, cpuCores);
  const parakeetRamWarning = deviceMemoryGb !== null && deviceMemoryGb <= 8;

  const ua = nav?.userAgent ?? 'Unbekannter Browser';
  const browserSummary = ua.includes('Edg/')
    ? 'Microsoft Edge'
    : ua.includes('Chrome/')
      ? 'Google Chrome / Chromium'
      : ua.includes('Firefox/')
        ? 'Mozilla Firefox'
        : 'Browser';

  return {
    cpuCores,
    deviceMemoryGb,
    crossOriginIsolated,
    wasmSimdSupported,
    webGpuAvailable,
    recommendedWasmThreads,
    recommendedEngine,
    parakeetRamWarning,
    browserSummary,
  };
}

export async function sampleBrowserMemoryMb(): Promise<number | undefined> {
  if (typeof performance === 'undefined') return undefined;

  const perf = performance as Performance & {
    measureUserAgentSpecificMemory?: () => Promise<{ bytes: number }>;
    memory?: { usedJSHeapSize: number };
  };

  if (typeof perf.measureUserAgentSpecificMemory === 'function') {
    try {
      const mem = await perf.measureUserAgentSpecificMemory();
      return Math.round((mem.bytes / (1024 * 1024)) * 10) / 10;
    } catch {
      // Fallback below
    }
  }

  if (perf.memory?.usedJSHeapSize) {
    return Math.round((perf.memory.usedJSHeapSize / (1024 * 1024)) * 10) / 10;
  }

  return undefined;
}
