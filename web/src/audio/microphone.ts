import { computeRms, resampleLinear, TARGET_SAMPLE_RATE } from './wav';

export interface MicrophoneFrameCallback {
  (samples: Float32Array, rms: number): void;
}

export class MicrophoneCapture {
  private audioContext: AudioContext | null = null;
  private stream: MediaStream | null = null;
  private sourceNode: MediaStreamAudioSourceNode | null = null;
  private workletNode: AudioWorkletNode | null = null;
  private silentGain: GainNode | null = null;

  public async start(onFrame: MicrophoneFrameCallback): Promise<void> {
    this.stop();

    if (!navigator.mediaDevices?.getUserMedia) {
      throw new Error('Mikrofon-API (getUserMedia) ist in diesem Browser nicht verfügbar.');
    }

    this.stream = await navigator.mediaDevices.getUserMedia({
      audio: {
        channelCount: 1,
        echoCancellation: true,
        noiseSuppression: true,
        autoGainControl: true,
      },
    });

    this.audioContext = new AudioContext();
    await this.audioContext.audioWorklet.addModule('/audio-processor.worklet.js');

    this.sourceNode = this.audioContext.createMediaStreamSource(this.stream);
    this.workletNode = new AudioWorkletNode(this.audioContext, 'pcm-16k-processor');
    this.workletNode.port.onmessage = (event: MessageEvent<{ samples: Float32Array; rms: number }>) => {
      onFrame(event.data.samples, event.data.rms);
    };

    // Keep graph alive with muted gain node (no acoustic feedback)
    this.silentGain = this.audioContext.createGain();
    this.silentGain.gain.value = 0;

    this.sourceNode.connect(this.workletNode);
    this.workletNode.connect(this.silentGain);
    this.silentGain.connect(this.audioContext.destination);
  }

  public stop(): void {
    try {
      this.workletNode?.port.close();
      this.workletNode?.disconnect();
      this.sourceNode?.disconnect();
      this.silentGain?.disconnect();
    } catch {
      // ignore disconnect errors during teardown
    }

    if (this.stream) {
      for (const track of this.stream.getTracks()) {
        track.stop();
      }
    }

    if (this.audioContext && this.audioContext.state !== 'closed') {
      void this.audioContext.close();
    }

    this.workletNode = null;
    this.sourceNode = null;
    this.silentGain = null;
    this.stream = null;
    this.audioContext = null;
  }
}

export async function decodeAudioFileTo16kMono(file: Blob): Promise<{
  samples: Float32Array;
  durationMs: number;
  rms: number;
}> {
  const arrayBuffer = await file.arrayBuffer();
  const ctx = new AudioContext();
  try {
    const decoded = await ctx.decodeAudioData(arrayBuffer.slice(0));
    const numChannels = decoded.numberOfChannels;
    const length = decoded.length;
    const mono = new Float32Array(length);

    if (numChannels === 1) {
      mono.set(decoded.getChannelData(0));
    } else {
      for (let ch = 0; ch < numChannels; ch++) {
        const data = decoded.getChannelData(ch);
        for (let i = 0; i < length; i++) {
          mono[i] += data[i] / numChannels;
        }
      }
    }

    const resampled = resampleLinear(mono, decoded.sampleRate, TARGET_SAMPLE_RATE);
    return {
      samples: resampled,
      durationMs: (resampled.length / TARGET_SAMPLE_RATE) * 1000,
      rms: computeRms(resampled),
    };
  } finally {
    await ctx.close();
  }
}
