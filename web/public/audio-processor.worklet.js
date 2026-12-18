// AudioWorkletProcessor: 80 Hz high-pass filter + anti-aliased 16 kHz Mono Float32 PCM
// downsampler emitting 100 ms chunks + RMS energy without blocking the UI thread.

class Pcm16kProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.targetSampleRate = 16000;
    this.buffer = [];
    this.chunkSamples = 1600; // 100 ms at 16 kHz
    this.resampleCarry = 0;

    // First-order 80 Hz high-pass filter (removes clinic PC fan hum, desk thumps, DC offset)
    const rc = 1.0 / (2.0 * Math.PI * 80.0);
    const dt = 1.0 / sampleRate;
    this.hpAlpha = rc / (rc + dt);
    this.hpPrevIn = 0;
    this.hpPrevOut = 0;
  }

  process(inputs) {
    const input = inputs[0];
    if (!input || input.length === 0) {
      return true;
    }

    const channel0 = input[0];
    if (!channel0 || channel0.length === 0) {
      return true;
    }

    // Mix to mono and apply 80 Hz high-pass filter
    const filtered = new Float32Array(channel0.length);
    const hasSecond = input.length > 1 && input[1];
    const ch1 = hasSecond ? input[1] : null;
    const alpha = this.hpAlpha;
    let prevIn = this.hpPrevIn;
    let prevOut = this.hpPrevOut;

    for (let i = 0; i < channel0.length; i++) {
      const x = ch1 ? 0.5 * (channel0[i] + ch1[i]) : channel0[i];
      const y = alpha * (prevOut + x - prevIn);
      prevIn = x;
      prevOut = y;
      filtered[i] = y;
    }
    this.hpPrevIn = prevIn;
    this.hpPrevOut = prevOut;

    const ratio = sampleRate / this.targetSampleRate;

    if (Math.abs(ratio - 1) < 1e-4) {
      for (let i = 0; i < filtered.length; i++) {
        this.buffer.push(filtered[i]);
      }
    } else {
      // Anti-aliasing boxcar low-pass averaging across each decimation window (e.g. 3 samples at 48k -> 16k)
      const halfWin = Math.max(1, Math.floor(ratio / 2));
      let pos = this.resampleCarry;
      while (pos < filtered.length) {
        const center = Math.floor(pos);
        const start = Math.max(0, center - halfWin);
        const end = Math.min(filtered.length - 1, center + halfWin);
        let acc = 0;
        let count = 0;
        for (let k = start; k <= end; k++) {
          acc += filtered[k];
          count += 1;
        }
        this.buffer.push(count > 0 ? acc / count : filtered[center]);
        pos += ratio;
      }
      this.resampleCarry = pos - filtered.length;
    }

    while (this.buffer.length >= this.chunkSamples) {
      const out = new Float32Array(this.chunkSamples);
      let sumSq = 0;
      for (let i = 0; i < this.chunkSamples; i++) {
        const v = this.buffer[i];
        out[i] = v;
        sumSq += v * v;
      }
      this.buffer.splice(0, this.chunkSamples);
      const rms = Math.sqrt(sumSq / this.chunkSamples);
      this.port.postMessage({ samples: out, rms }, [out.buffer]);
    }

    return true;
  }
}

registerProcessor('pcm-16k-processor', Pcm16kProcessor);
