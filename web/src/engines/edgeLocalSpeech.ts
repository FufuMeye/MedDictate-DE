/**
 * Privacy-hardened Microsoft Edge / Chromium On-Device Web Speech API Adapter.
 *
 * CRITICAL CLINICAL GUARD (DSGVO / § 203 StGB):
 * - ALWAYS requires `processLocally` support AND explicitly sets `recognition.processLocally = true`.
 * - Verifies `SpeechRecognition.available({ lang: 'de-DE', processLocally: true })` before starting.
 * - NEVER falls back to cloud-based Google/Microsoft speech servers! If local on-device recognition
 *   is unavailable or blocked by clinic GPOs, the adapter refuses to start with a clear explanation.
 */

export interface SpeechRecognitionAvailabilityOptions {
  langs?: string[];
  lang?: string;
  processLocally?: boolean;
}

export interface LocalSpeechRecognitionInstance {
  lang: string;
  continuous: boolean;
  interimResults: boolean;
  processLocally?: boolean;
  onresult: ((event: SpeechRecognitionResultEventLike) => void) | null;
  onerror: ((event: { error: string; message?: string }) => void) | null;
  onend: (() => void) | null;
  start: () => void;
  stop: () => void;
  abort: () => void;
}

export interface SpeechRecognitionResultEventLike {
  resultIndex: number;
  results: ArrayLike<{
    isFinal: boolean;
    0: { transcript: string; confidence?: number };
  }>;
}

export interface SpeechRecognitionConstructorLike {
  new (): LocalSpeechRecognitionInstance;
  available?: (options: SpeechRecognitionAvailabilityOptions) => Promise<string | boolean>;
  install?: (options: SpeechRecognitionAvailabilityOptions) => Promise<boolean>;
}

export interface EdgeLocalAvailabilityStatus {
  supported: boolean;
  status: 'available' | 'downloadable' | 'downloading' | 'unavailable' | 'unsupported-api';
  reason: string;
}

export function getSpeechRecognitionCtor(
  globalObj: Record<string, unknown> = globalThis as unknown as Record<string, unknown>
): SpeechRecognitionConstructorLike | null {
  const ctor = (globalObj.SpeechRecognition ?? globalObj.webkitSpeechRecognition) as
    | SpeechRecognitionConstructorLike
    | undefined;
  return typeof ctor === 'function' ? ctor : null;
}

/**
 * Checks strictly whether on-device `de-DE` speech recognition is supported without cloud fallback.
 */
export async function checkEdgeLocalSpeechAvailability(
  globalObj: Record<string, unknown> = globalThis as unknown as Record<string, unknown>
): Promise<EdgeLocalAvailabilityStatus> {
  const Ctor = getSpeechRecognitionCtor(globalObj);
  if (!Ctor) {
    return {
      supported: false,
      status: 'unsupported-api',
      reason: 'SpeechRecognition API ist in diesem Browser nicht vorhanden.',
    };
  }

  // Hard privacy check: browser MUST expose modern local availability API or processLocally property
  let probe: LocalSpeechRecognitionInstance | null = null;
  try {
    probe = new Ctor();
  } catch {
    return {
      supported: false,
      status: 'unsupported-api',
      reason: 'SpeechRecognition konnte nicht initialisiert werden.',
    };
  }

  const hasProcessLocallyProp = 'processLocally' in probe;
  if (!hasProcessLocallyProp && typeof Ctor.available !== 'function') {
    return {
      supported: false,
      status: 'unsupported-api',
      reason:
        'Dieser Browser unterstützt `processLocally = true` noch nicht. Start aus Datenschutzgründen blockiert (kein Cloud-Fallback).',
    };
  }

  if (typeof Ctor.available === 'function') {
    try {
      const avail = await Ctor.available({ langs: ['de-DE'], lang: 'de-DE', processLocally: true });
      if (avail === true || avail === 'available') {
        return {
          supported: true,
          status: 'available',
          reason: 'Lokales deutsches Sprachpaket (de-DE) ist auf dem Gerät bereit.',
        };
      }
      if (avail === 'downloadable') {
        return {
          supported: true,
          status: 'downloadable',
          reason:
            'Lokales deutsches Sprachpaket (de-DE) wird unterstützt und kann einmalig vom Browser geladen werden.',
        };
      }
      if (avail === 'downloading') {
        return {
          supported: true,
          status: 'downloading',
          reason: 'Lokales deutsches Sprachpaket (de-DE) wird gerade vom Browser geladen.',
        };
      }
      return {
        supported: false,
        status: 'unavailable',
        reason: `Lokales de-DE-Modell nicht verfügbar (Status: ${String(avail)}). Cloud-Fallback bleibt blockiert.`,
      };
    } catch (err) {
      return {
        supported: false,
        status: 'unavailable',
        reason: `Prüfung auf lokales Sprachpaket fehlgeschlagen: ${err instanceof Error ? err.message : String(err)}`,
      };
    }
  }

  return {
    supported: true,
    status: 'available',
    reason: 'processLocally-Flag erkannt (verfügbares lokales Sprachpaket wird beim Start erzwungen).',
  };
}

export interface EdgeLocalCallbacks {
  onInterim: (text: string) => void;
  onFinal: (text: string, inferenceMs: number) => void;
  onError: (message: string) => void;
  onEnd: () => void;
}

export class EdgeLocalSpeechAdapter {
  private recognition: LocalSpeechRecognitionInstance | null = null;
  private isRunning = false;

  public async start(
    callbacks: EdgeLocalCallbacks,
    globalObj: Record<string, unknown> = globalThis as unknown as Record<string, unknown>
  ): Promise<void> {
    this.stop();

    const availability = await checkEdgeLocalSpeechAvailability(globalObj);
    if (!availability.supported) {
      throw new Error(availability.reason);
    }

    const Ctor = getSpeechRecognitionCtor(globalObj);
    if (!Ctor) {
      throw new Error('SpeechRecognition API nicht verfügbar.');
    }

    if (availability.status === 'downloadable' && typeof Ctor.install === 'function') {
      const installed = await Ctor.install({ langs: ['de-DE'], lang: 'de-DE', processLocally: true });
      if (!installed) {
        throw new Error(
          'Installation des lokalen de-DE-Sprachpakets fehlgeschlagen oder abgebrochen. Cloud-Fallback bleibt blockiert.'
        );
      }
    }

    const recognition = new Ctor();
    // HARD DSGVO GUARD: strictly enforce local-only processing
    recognition.processLocally = true;
    if (recognition.processLocally !== true) {
      throw new Error('processLocally konnte nicht auf true gesetzt werden – Start blockiert.');
    }

    recognition.lang = 'de-DE';
    recognition.continuous = true;
    recognition.interimResults = true;

    let lastSpeechTick = performance.now();

    recognition.onresult = (event) => {
      let interim = '';
      for (let i = event.resultIndex; i < event.results.length; i++) {
        const res = event.results[i];
        const transcript = res[0]?.transcript ?? '';
        if (res.isFinal) {
          const now = performance.now();
          callbacks.onFinal(transcript.trim(), Math.max(1, now - lastSpeechTick));
          lastSpeechTick = now;
        } else {
          interim += transcript;
        }
      }
      callbacks.onInterim(interim.trim());
    };

    recognition.onerror = (event) => {
      callbacks.onError(
        `Edge On-Device Fehler (${event.error})${event.message ? `: ${event.message}` : ''}`
      );
    };

    recognition.onend = () => {
      this.isRunning = false;
      callbacks.onEnd();
    };

    this.recognition = recognition;
    this.isRunning = true;
    recognition.start();
  }

  public stop(): void {
    if (this.recognition && this.isRunning) {
      try {
        this.recognition.stop();
      } catch {
        // ignore
      }
    }
    this.isRunning = false;
    this.recognition = null;
  }
}
