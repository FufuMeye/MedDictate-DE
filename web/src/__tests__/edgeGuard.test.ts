import { describe, expect, it, vi } from 'vitest';
import {
  checkEdgeLocalSpeechAvailability,
  EdgeLocalSpeechAdapter,
} from '../engines/edgeLocalSpeech';

describe('EdgeLocalSpeechAdapter strict DSGVO privacy guard', () => {
  it('refuses legacy cloud-only SpeechRecognition that lacks processLocally', async () => {
    class LegacyCloudSpeech {
      lang = '';
      continuous = false;
      interimResults = false;
      onresult = null;
      onerror = null;
      onend = null;
      start = vi.fn();
      stop = vi.fn();
      abort = vi.fn();
    }

    const fakeGlobal = { SpeechRecognition: LegacyCloudSpeech };
    const status = await checkEdgeLocalSpeechAvailability(fakeGlobal);
    expect(status.supported).toBe(false);
    expect(status.status).toBe('unsupported-api');

    const adapter = new EdgeLocalSpeechAdapter();
    await expect(
      adapter.start(
        { onInterim: vi.fn(), onFinal: vi.fn(), onError: vi.fn(), onEnd: vi.fn() },
        fakeGlobal
      )
    ).rejects.toThrow(/Datenschutzgründen blockiert/i);
  });

  it('refuses when browser reports local de-DE model as unavailable', async () => {
    class ModernSpeechUnavailable {
      lang = '';
      continuous = false;
      interimResults = false;
      processLocally = false;
      onresult = null;
      onerror = null;
      onend = null;
      start = vi.fn();
      stop = vi.fn();
      abort = vi.fn();
      static available = vi.fn().mockResolvedValue('unavailable');
    }

    const fakeGlobal = { SpeechRecognition: ModernSpeechUnavailable };
    const status = await checkEdgeLocalSpeechAvailability(fakeGlobal);
    expect(status.supported).toBe(false);
    expect(status.status).toBe('unavailable');
  });

  it('starts ONLY with processLocally = true when local de-DE is available', async () => {
    const startSpy = vi.fn();
    let capturedProcessLocally: boolean | undefined;

    class ModernSpeechLocal {
      lang = '';
      continuous = false;
      interimResults = false;
      processLocally = false;
      onresult = null;
      onerror = null;
      onend = null;
      start = () => {
        capturedProcessLocally = this.processLocally;
        startSpy();
      };
      stop = vi.fn();
      abort = vi.fn();
      static available = vi.fn().mockResolvedValue('available');
    }

    const fakeGlobal = { SpeechRecognition: ModernSpeechLocal };
    const adapter = new EdgeLocalSpeechAdapter();
    await adapter.start(
      { onInterim: vi.fn(), onFinal: vi.fn(), onError: vi.fn(), onEnd: vi.fn() },
      fakeGlobal
    );

    expect(startSpy).toHaveBeenCalledOnce();
    expect(capturedProcessLocally).toBe(true);
    adapter.stop();
  });
});
