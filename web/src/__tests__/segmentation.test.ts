import { describe, expect, it } from 'vitest';
import { AdaptiveAudioSegmenter } from '../audio/segmentation';

function makeFrame(durationMs: number, amplitude: number, sampleRate = 16000): { samples: Float32Array; rms: number } {
  const len = Math.round((durationMs / 1000) * sampleRate);
  const samples = new Float32Array(len).fill(amplitude);
  return { samples, rms: Math.abs(amplitude) };
}

describe('AdaptiveAudioSegmenter (short-vad vs whisper-batch-vad)', () => {
  it('short-vad emits cleanly after an 850ms pause on a 3s utterance (FastConformer/Parakeet)', () => {
    const seg = new AdaptiveAudioSegmenter({ strategy: 'short-vad' });
    const silent = makeFrame(100, 0.002);
    const speech = makeFrame(100, 0.08);

    // 500ms noise calibration
    for (let i = 0; i < 5; i++) expect(seg.pushFrame(silent.samples, silent.rms)).toBeNull();
    // 3000ms speech
    for (let i = 0; i < 30; i++) expect(seg.pushFrame(speech.samples, speech.rms)).toBeNull();

    // 850ms silence triggers emission
    let emitted = null;
    for (let i = 0; i < 10; i++) {
      const res = seg.pushFrame(silent.samples, silent.rms);
      if (res) {
        emitted = res;
        break;
      }
    }
    expect(emitted).not.toBeNull();
    expect(emitted!.reason).toBe('silence-end');
    expect(emitted!.durationMs).toBeGreaterThanOrEqual(3500);
  });

  it('whisper-batch-vad does NOT prematurely flush a 3s sentence after 1.1s pause, batching until >= 10s', () => {
    const seg = new AdaptiveAudioSegmenter({ strategy: 'whisper-batch-vad' });
    const silent = makeFrame(100, 0.002);
    const speech = makeFrame(100, 0.08);

    for (let i = 0; i < 5; i++) seg.pushFrame(silent.samples, silent.rms);
    // 3s sentence #1
    for (let i = 0; i < 30; i++) expect(seg.pushFrame(speech.samples, speech.rms)).toBeNull();
    // 1.1s pause between sentences -> MUST NOT flush yet (avoids 30s encoder zero-padding penalty!)
    for (let i = 0; i < 11; i++) expect(seg.pushFrame(silent.samples, silent.rms)).toBeNull();

    // 7s more speech (total > 10s)
    for (let i = 0; i < 70; i++) expect(seg.pushFrame(speech.samples, speech.rms)).toBeNull();

    // Now a 1.1s pause DOES emit the batched block cleanly
    let emitted = null;
    for (let i = 0; i < 12; i++) {
      const res = seg.pushFrame(silent.samples, silent.rms);
      if (res) {
        emitted = res;
        break;
      }
    }
    expect(emitted).not.toBeNull();
    expect(emitted!.reason).toBe('batch-pause');
    expect(emitted!.durationMs).toBeGreaterThanOrEqual(10000);
  });

  it('ignores short keyboard clicks below minSpeechMs to avoid hallucinations', () => {
    const seg = new AdaptiveAudioSegmenter({ strategy: 'short-vad', minSpeechMs: 400 });
    const silent = makeFrame(100, 0.002);
    const click = makeFrame(100, 0.08);

    for (let i = 0; i < 5; i++) seg.pushFrame(silent.samples, silent.rms);
    seg.pushFrame(click.samples, click.rms); // only 100ms
    for (let i = 0; i < 10; i++) {
      expect(seg.pushFrame(silent.samples, silent.rms)).toBeNull();
    }
  });
});
