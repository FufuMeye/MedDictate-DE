import { concatFloat32Arrays, TARGET_SAMPLE_RATE } from './wav';

export type SegmentationStrategy = 'short-vad' | 'whisper-batch-vad' | 'browser-native';

export interface SegmenterConfig {
  strategy: Exclude<SegmentationStrategy, 'browser-native'>;
  sampleRate?: number;
  /** Minimum speech duration before emitting a segment (ms) */
  minSpeechMs?: number;
  /** Hangover silence after speech ends before flushing (ms) */
  hangoverMs?: number;
  /** Soft target duration for Whisper batching before flushing on a pause (ms) */
  whisperBatchTargetMs?: number;
  /** Hard maximum segment length (ms) – stays safely below Whisper's 30 s window */
  maxSegmentMs?: number;
  /** Pre-roll buffer kept before voice onset so first consonants are never clipped (ms) */
  preRollMs?: number;
  /** Minimum RMS threshold above adaptive noise floor */
  minRmsThreshold?: number;
  /** Multiplier over adaptive noise floor */
  noiseMultiplier?: number;
}

export interface EmittedSegment {
  samples: Float32Array;
  durationMs: number;
  reason: 'silence-end' | 'batch-pause' | 'max-length' | 'manual-flush';
  peakRms: number;
}

const DEFAULTS_BY_STRATEGY = {
  'short-vad': {
    minSpeechMs: 400,
    hangoverMs: 850,
    whisperBatchTargetMs: 0,
    maxSegmentMs: 14000,
    preRollMs: 300,
    minRmsThreshold: 0.015,
    noiseMultiplier: 2.6,
  },
  'whisper-batch-vad': {
    // Protects Whisper from 30s encoder zero-padding overhead:
    // accumulates natural short phrases into 10-24s blocks instead of firing every 3s.
    minSpeechMs: 500,
    hangoverMs: 1100,
    whisperBatchTargetMs: 10000,
    maxSegmentMs: 24000,
    preRollMs: 300,
    minRmsThreshold: 0.015,
    noiseMultiplier: 2.6,
  },
} as const;

/**
 * Dual-strategy adaptive client-side Voice Activity Detector & Segmenter.
 * - `short-vad`: emits immediately after natural pauses (ideal for linear-time FastConformer / Parakeet).
 * - `whisper-batch-vad`: accumulates utterances to 10-24s blocks before flushing on pause,
 *   avoiding Whisper's fixed 30s encoder zero-padding penalty on 2-4s utterances.
 */
export class AdaptiveAudioSegmenter {
  private readonly sampleRate: number;
  private readonly strategy: Exclude<SegmentationStrategy, 'browser-native'>;
  private readonly minSpeechMs: number;
  private readonly hangoverMs: number;
  private readonly whisperBatchTargetMs: number;
  private readonly maxSegmentMs: number;
  private readonly preRollSamples: number;
  private readonly minRmsThreshold: number;
  private readonly noiseMultiplier: number;

  private noiseFloor = 0.005;
  private calibrationFrames = 0;
  private preRollChunks: Float32Array[] = [];
  private preRollLength = 0;

  private activeChunks: Float32Array[] = [];
  private activeSamples = 0;
  private speechSamples = 0;
  private trailingSilenceMs = 0;
  private isSpeaking = false;
  private peakRms = 0;

  constructor(config: SegmenterConfig) {
    const defaults = DEFAULTS_BY_STRATEGY[config.strategy];
    this.strategy = config.strategy;
    this.sampleRate = config.sampleRate ?? TARGET_SAMPLE_RATE;
    this.minSpeechMs = config.minSpeechMs ?? defaults.minSpeechMs;
    this.hangoverMs = config.hangoverMs ?? defaults.hangoverMs;
    this.whisperBatchTargetMs = config.whisperBatchTargetMs ?? defaults.whisperBatchTargetMs;
    this.maxSegmentMs = config.maxSegmentMs ?? defaults.maxSegmentMs;
    this.preRollSamples = Math.round(((config.preRollMs ?? defaults.preRollMs) / 1000) * this.sampleRate);
    this.minRmsThreshold = config.minRmsThreshold ?? defaults.minRmsThreshold;
    this.noiseMultiplier = config.noiseMultiplier ?? defaults.noiseMultiplier;
  }

  public getState(): {
    isSpeaking: boolean;
    bufferedDurationMs: number;
    noiseFloor: number;
    threshold: number;
  } {
    return {
      isSpeaking: this.isSpeaking,
      bufferedDurationMs: (this.activeSamples / this.sampleRate) * 1000,
      noiseFloor: this.noiseFloor,
      threshold: this.getThreshold(),
    };
  }

  public getThreshold(): number {
    return Math.max(this.minRmsThreshold, this.noiseFloor * this.noiseMultiplier);
  }

  public pushFrame(samples: Float32Array, rms: number): EmittedSegment | null {
    const frameMs = (samples.length / this.sampleRate) * 1000;

    // Initial noise calibration on first ~500 ms if quiet
    if (this.calibrationFrames < 5 && !this.isSpeaking) {
      this.noiseFloor = this.calibrationFrames === 0 ? Math.min(rms, 0.02) : this.noiseFloor * 0.7 + Math.min(rms, 0.02) * 0.3;
      this.calibrationFrames += 1;
    }

    const threshold = this.getThreshold();
    const voiceDetected = rms >= threshold;

    if (!this.isSpeaking) {
      if (voiceDetected) {
        this.isSpeaking = true;
        this.trailingSilenceMs = 0;
        this.peakRms = rms;
        this.activeChunks = [...this.preRollChunks, samples];
        this.activeSamples = this.preRollLength + samples.length;
        this.speechSamples = samples.length;
        this.preRollChunks = [];
        this.preRollLength = 0;
      } else {
        // Slowly adapt noise floor downward/upward during silence
        this.noiseFloor = this.noiseFloor * 0.95 + Math.min(rms, 0.03) * 0.05;
        this.appendPreRoll(samples);
      }
      return null;
    }

    // Currently accumulating an active segment
    this.activeChunks.push(samples);
    this.activeSamples += samples.length;
    if (rms > this.peakRms) this.peakRms = rms;

    if (voiceDetected) {
      this.speechSamples += samples.length;
      this.trailingSilenceMs = 0;
    } else {
      this.trailingSilenceMs += frameMs;
    }

    const activeDurationMs = (this.activeSamples / this.sampleRate) * 1000;
    const speechDurationMs = (this.speechSamples / this.sampleRate) * 1000;

    // Hard cap to stay safely within model window (e.g. < 30 s for Whisper)
    if (activeDurationMs >= this.maxSegmentMs) {
      return this.finalizeSegment('max-length', speechDurationMs);
    }

    if (this.strategy === 'short-vad') {
      if (this.trailingSilenceMs >= this.hangoverMs) {
        return this.finalizeSegment('silence-end', speechDurationMs);
      }
    } else {
      // whisper-batch-vad:
      // Wait until accumulated audio reaches whisperBatchTargetMs (e.g. 10s) and a natural pause occurs,
      // OR until an extended dictation pause (3x hangover, e.g. 3.3s) signals the doctor finished speaking.
      const extendedPauseMs = Math.max(this.hangoverMs * 3, 3000);
      if (activeDurationMs >= this.whisperBatchTargetMs && this.trailingSilenceMs >= this.hangoverMs) {
        return this.finalizeSegment('batch-pause', speechDurationMs);
      }
      if (this.trailingSilenceMs >= extendedPauseMs) {
        return this.finalizeSegment('silence-end', speechDurationMs);
      }
    }

    return null;
  }

  public flush(): EmittedSegment | null {
    if (!this.isSpeaking || this.activeSamples === 0) {
      this.resetActive();
      return null;
    }
    const speechDurationMs = (this.speechSamples / this.sampleRate) * 1000;
    return this.finalizeSegment('manual-flush', speechDurationMs);
  }

  public reset(): void {
    this.resetActive();
    this.preRollChunks = [];
    this.preRollLength = 0;
    this.calibrationFrames = 0;
  }

  private finalizeSegment(
    reason: EmittedSegment['reason'],
    speechDurationMs: number
  ): EmittedSegment | null {
    // Drop micro-clicks/keyboard taps shorter than minSpeechMs to prevent hallucinations
    if (speechDurationMs < this.minSpeechMs) {
      this.resetActive();
      return null;
    }

    const samples = concatFloat32Arrays(this.activeChunks);
    const durationMs = (samples.length / this.sampleRate) * 1000;
    const peakRms = this.peakRms;
    this.resetActive();

    return { samples, durationMs, reason, peakRms };
  }

  private resetActive(): void {
    this.activeChunks = [];
    this.activeSamples = 0;
    this.speechSamples = 0;
    this.trailingSilenceMs = 0;
    this.isSpeaking = false;
    this.peakRms = 0;
  }

  private appendPreRoll(samples: Float32Array): void {
    this.preRollChunks.push(samples);
    this.preRollLength += samples.length;
    while (this.preRollLength > this.preRollSamples && this.preRollChunks.length > 1) {
      const removed = this.preRollChunks.shift();
      if (removed) this.preRollLength -= removed.length;
    }
  }
}
