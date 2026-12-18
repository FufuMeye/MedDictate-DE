/**
 * Pure TypeScript NeMo-compatible Log-Mel Spectrogram extractor (16 kHz audio -> [1, nMels, T]).
 * Matches NeMo AudioToMelSpectrogramPreprocessor defaults:
 * - sampleRate = 16000, nFft = 512, winLength = 400 (25 ms), hopLength = 160 (10 ms)
 * - preemphasis = 0.97, Slaney mel scale (0..8000 Hz), log(E + 2^-24), per-feature mean/std norm.
 * Used for FastConformer (80 mels) and as JS fallback for Parakeet (128 mels) when nemo128.onnx isn't loaded.
 */

export interface MelSpecConfig {
  sampleRate: number;
  nFft: number;
  winLength: number;
  hopLength: number;
  nMels: number;
  preemphasis: number;
}

export const NEMO_80_MEL_CONFIG: MelSpecConfig = {
  sampleRate: 16000,
  nFft: 512,
  winLength: 400,
  hopLength: 160,
  nMels: 80,
  preemphasis: 0.97,
};

export const NEMO_128_MEL_CONFIG: MelSpecConfig = {
  sampleRate: 16000,
  nFft: 512,
  winLength: 400,
  hopLength: 160,
  nMels: 128,
  preemphasis: 0.97,
};

const filterbankCache = new Map<string, Float32Array>();

function hzToMelSlaney(hz: number): number {
  const fSp = 200.0 / 3.0;
  const minLogHz = 1000.0;
  const minLogMel = minLogHz / fSp;
  const logStep = Math.log(6.4) / 27.0;
  return hz < minLogHz ? hz / fSp : minLogMel + Math.log(hz / minLogHz) / logStep;
}

function melToHzSlaney(mel: number): number {
  const fSp = 200.0 / 3.0;
  const minLogHz = 1000.0;
  const minLogMel = minLogHz / fSp;
  const logStep = Math.log(6.4) / 27.0;
  return mel < minLogMel ? mel * fSp : minLogHz * Math.exp(logStep * (mel - minLogMel));
}

function getMelFilterbank(nFft: number, nMels: number, sampleRate: number): Float32Array {
  const key = `${nFft}_${nMels}_${sampleRate}`;
  const cached = filterbankCache.get(key);
  if (cached) return cached;

  const nFreqs = (nFft >> 1) + 1;
  const fb = new Float32Array(nMels * nFreqs);
  const fMax = sampleRate / 2;
  const melMin = hzToMelSlaney(0);
  const melMax = hzToMelSlaney(fMax);

  const melPoints = new Float64Array(nMels + 2);
  const hzPoints = new Float64Array(nMels + 2);
  for (let i = 0; i < nMels + 2; i++) {
    melPoints[i] = melMin + ((melMax - melMin) * i) / (nMels + 1);
    hzPoints[i] = melToHzSlaney(melPoints[i]);
  }

  const fftFreqs = new Float64Array(nFreqs);
  for (let k = 0; k < nFreqs; k++) {
    fftFreqs[k] = (k * fMax) / (nFreqs - 1);
  }

  for (let m = 0; m < nMels; m++) {
    const fLeft = hzPoints[m];
    const fCenter = hzPoints[m + 1];
    const fRight = hzPoints[m + 2];
    const enorm = 2.0 / (fRight - fLeft);

    for (let k = 0; k < nFreqs; k++) {
      const f = fftFreqs[k];
      let weight = 0;
      if (f >= fLeft && f <= fCenter && fCenter > fLeft) {
        weight = (f - fLeft) / (fCenter - fLeft);
      } else if (f > fCenter && f <= fRight && fRight > fCenter) {
        weight = (fRight - f) / (fRight - fCenter);
      }
      fb[m * nFreqs + k] = weight * enorm;
    }
  }

  filterbankCache.set(key, fb);
  return fb;
}

function fftInPlace(re: Float32Array, im: Float32Array): void {
  const n = re.length;
  for (let i = 1, j = 0; i < n; i++) {
    let bit = n >> 1;
    for (; j & bit; bit >>= 1) {
      j ^= bit;
    }
    j ^= bit;
    if (i < j) {
      const tr = re[i];
      re[i] = re[j];
      re[j] = tr;
      const ti = im[i];
      im[i] = im[j];
      im[j] = ti;
    }
  }

  for (let len = 2; len <= n; len <<= 1) {
    const ang = (-2 * Math.PI) / len;
    const wlenRe = Math.cos(ang);
    const wlenIm = Math.sin(ang);
    for (let i = 0; i < n; i += len) {
      let wRe = 1;
      let wIm = 0;
      const half = len >> 1;
      for (let j = 0; j < half; j++) {
        const uRe = re[i + j];
        const uIm = im[i + j];
        const vRe = re[i + j + half] * wRe - im[i + j + half] * wIm;
        const vIm = re[i + j + half] * wIm + im[i + j + half] * wRe;
        re[i + j] = uRe + vRe;
        im[i + j] = uIm + vIm;
        re[i + j + half] = uRe - vRe;
        im[i + j + half] = uIm - vIm;
        const nextWRe = wRe * wlenRe - wIm * wlenIm;
        wIm = wRe * wlenIm + wIm * wlenRe;
        wRe = nextWRe;
      }
    }
  }
}

export function computeNemoLogMel(
  samples: Float32Array,
  config: MelSpecConfig
): { features: Float32Array; numFrames: number; nMels: number } {
  const { nFft, winLength, hopLength, nMels, preemphasis, sampleRate } = config;
  const nFreqs = (nFft >> 1) + 1;

  // Apply pre-emphasis
  const emphasized = new Float32Array(samples.length);
  if (samples.length > 0) {
    emphasized[0] = samples[0];
    for (let i = 1; i < samples.length; i++) {
      emphasized[i] = samples[i] - preemphasis * samples[i - 1];
    }
  }

  // Center-pad by nFft / 2 (matching torch.stft center=True)
  const pad = nFft >> 1;
  const padded = new Float32Array(emphasized.length + 2 * pad);
  padded.set(emphasized, pad);

  const numFrames = Math.max(1, Math.floor((padded.length - nFft) / hopLength) + 1);

  // Hann window centered in nFft buffer
  const window = new Float32Array(winLength);
  for (let i = 0; i < winLength; i++) {
    window[i] = 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / (winLength - 1));
  }
  const winOffset = (nFft - winLength) >> 1;

  const fb = getMelFilterbank(nFft, nMels, sampleRate);
  const features = new Float32Array(nMels * numFrames);
  const re = new Float32Array(nFft);
  const im = new Float32Array(nFft);
  const power = new Float32Array(nFreqs);
  const logGuard = Math.pow(2, -24);

  for (let t = 0; t < numFrames; t++) {
    const start = t * hopLength;
    re.fill(0);
    im.fill(0);
    for (let i = 0; i < winLength; i++) {
      re[winOffset + i] = (padded[start + winOffset + i] ?? 0) * window[i];
    }
    fftInPlace(re, im);

    for (let k = 0; k < nFreqs; k++) {
      power[k] = re[k] * re[k] + im[k] * im[k];
    }

    for (let m = 0; m < nMels; m++) {
      let energy = 0;
      const rowOffset = m * nFreqs;
      for (let k = 0; k < nFreqs; k++) {
        energy += fb[rowOffset + k] * power[k];
      }
      features[m * numFrames + t] = Math.log(energy + logGuard);
    }
  }

  // Per-feature mean/std normalization (NeMo normalize="per_feature")
  if (numFrames > 1) {
    for (let m = 0; m < nMels; m++) {
      const rowOffset = m * numFrames;
      let mean = 0;
      for (let t = 0; t < numFrames; t++) {
        mean += features[rowOffset + t];
      }
      mean /= numFrames;

      let variance = 0;
      for (let t = 0; t < numFrames; t++) {
        const diff = features[rowOffset + t] - mean;
        variance += diff * diff;
      }
      const std = Math.sqrt(variance / (numFrames - 1)) + 1e-5;
      for (let t = 0; t < numFrames; t++) {
        features[rowOffset + t] = (features[rowOffset + t] - mean) / std;
      }
    }
  }

  return { features, numFrames, nMels };
}
