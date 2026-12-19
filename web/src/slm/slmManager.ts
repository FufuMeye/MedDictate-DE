import { auditLetterFacts, type FactGuardReport } from '../letter/clinicalFactGuard';
import type { ParsedSlot } from '../letter/templateSlotParser';
import {
  SLM_MODELS,
  type SlmDevicePreference,
  type SlmGenerationMode,
  type SlmModelId,
} from './slmRegistry';
import {
  buildFactRepairMessages,
  buildSlotMessages,
  sanitizeSlmSlotOutput,
  type ChatMessage,
} from './slotPrompts';
import type { SlmWorkerInbound, SlmWorkerOutbound } from './slm.worker';

export interface SlmLoadProgress {
  status: 'idle' | 'downloading' | 'ready' | 'error';
  progressPct: number;
  message: string;
}

export interface LoadedSlmMeta {
  modelId: SlmModelId;
  actualDevice: 'webgpu' | 'wasm';
  dtype: string;
  loadTimeMs: number;
}

export interface SlotLoopStatus {
  slotKey: string;
  index: number;
  total: number;
  phase: 'generating' | 'repairing' | 'done' | 'skipped' | 'fallback';
  tokensPerSec?: number;
}

export interface SlotLoopItemResult {
  slotKey: string;
  text: string;
  mode: 'deterministic' | 'slm' | 'slm-repaired' | 'fallback-original';
  factReport: FactGuardReport | null;
  tokensPerSec?: number;
}

interface PendingReq {
  resolve: (value: unknown) => void;
  reject: (err: Error) => void;
  onProgress?: (progress: SlmLoadProgress) => void;
  onToken?: (partialText: string, tokensPerSec: number) => void;
}

function isLocalBrowserHost(): boolean {
  if (typeof window === 'undefined') return true;
  const h = window.location.hostname;
  return h === 'localhost' || h === '127.0.0.1' || h === '::1';
}

/**
 * Manages the dedicated Browser SLM Web Worker and orchestrates the
 * Section-by-Section Slot Loop with fresh KV-cache per slot and automatic
 * Fact-Guard verification + max. 1 targeted repair pass.
 */
export class SlmManager {
  private worker: Worker | null = null;
  private loadedMeta: LoadedSlmMeta | null = null;
  private pending = new Map<string, PendingReq>();
  private reqCounter = 0;
  private aborted = false;

  public getLoadedMeta(): LoadedSlmMeta | null {
    return this.loadedMeta;
  }

  public async load(
    modelId: SlmModelId,
    devicePreference: SlmDevicePreference = 'auto',
    numThreads?: number,
    onProgress?: (progress: SlmLoadProgress) => void
  ): Promise<LoadedSlmMeta> {
    if (!this.worker) {
      this.worker = new Worker(new URL('./slm.worker.ts', import.meta.url), { type: 'module' });
      this.worker.onmessage = (ev: MessageEvent<SlmWorkerOutbound>) => this.handleMessage(ev.data);
      this.worker.onerror = (ev) => {
        const err = new Error(ev.message || 'SLM Worker Fehler');
        for (const p of this.pending.values()) p.reject(err);
        this.pending.clear();
      };
    }

    const requestId = this.nextId();
    const res = (await this.send(
      {
        type: 'load',
        requestId,
        modelId,
        devicePreference,
        isLocalHost: isLocalBrowserHost(),
        numThreads,
      },
      requestId,
      onProgress
    )) as LoadedSlmMeta;

    this.loadedMeta = res;
    return res;
  }

  public interrupt(): void {
    this.aborted = true;
    this.worker?.postMessage({ type: 'interrupt' } satisfies SlmWorkerInbound);
  }

  public async generateSingle(
    messages: ChatMessage[],
    maxNewTokens = 220,
    onToken?: (partialText: string, tokensPerSec: number) => void
  ): Promise<{ text: string; tokenCount: number; tokensPerSec: number; elapsedMs: number }> {
    if (!this.worker || !this.loadedMeta) {
      throw new Error('Kein Sprachmodell geladen.');
    }
    const requestId = this.nextId();
    return (await this.send(
      { type: 'generate', requestId, messages, maxNewTokens },
      requestId,
      undefined,
      onToken
    )) as { text: string; tokenCount: number; tokensPerSec: number; elapsedMs: number };
  }

  /**
   * Section-by-Section Slot Loop:
   * - Leaves deterministic slots (Befundomat, Vitalwerte, Medikation) untouched when `skipDeterministicSlots` is true.
   * - Runs each populated narrative slot in isolation (fresh KV-cache per slot).
   * - Audits every slot with `auditLetterFacts` immediately; runs max. 1 targeted repair pass on critical deviation,
   *   and falls back safely to the clinician's original input if critical deviations persist.
   */
  public async runSlotLoop(params: {
    slots: ParsedSlot[];
    slotValues: Record<string, string>;
    mode: SlmGenerationMode;
    skipDeterministicSlots: boolean;
    onSlotStatus?: (status: SlotLoopStatus) => void;
    onSlotStream?: (slotKey: string, text: string, tokensPerSec: number) => void;
    onSlotComplete?: (item: SlotLoopItemResult) => void;
  }): Promise<SlotLoopItemResult[]> {
    if (!this.loadedMeta) {
      throw new Error('Kein Sprachmodell geladen.');
    }
    this.aborted = false;
    const spec = SLM_MODELS[this.loadedMeta.modelId];

    const populated = params.slots.filter((s) => (params.slotValues[s.key] ?? '').trim().length > 0);
    const results: SlotLoopItemResult[] = [];

    for (let i = 0; i < populated.length; i++) {
      if (this.aborted) break;
      const slot = populated[i];
      const rawInput = (params.slotValues[slot.key] ?? '').trim();

      const inputWords = rawInput.split(/\s+/).filter(Boolean).length;
      if ((params.skipDeterministicSlots && slot.preferDeterministic) || inputWords < 3) {
        params.onSlotStatus?.({
          slotKey: slot.key,
          index: i + 1,
          total: populated.length,
          phase: 'skipped',
        });
        const item: SlotLoopItemResult = {
          slotKey: slot.key,
          text: rawInput,
          mode: 'deterministic',
          factReport: auditLetterFacts(rawInput, rawInput),
        };
        results.push(item);
        params.onSlotComplete?.(item);
        continue;
      }

      // Pass 1: Isolated single-slot generation (fresh KV-cache, proportionally capped length)
      params.onSlotStatus?.({
        slotKey: slot.key,
        index: i + 1,
        total: populated.length,
        phase: 'generating',
      });

      const messages = buildSlotMessages(slot, rawInput, params.mode, spec);
      const baseMaxTokens =
        slot.kind === 'verlauf'
          ? 260
          : slot.kind === 'befund'
            ? 240
            : slot.kind === 'anamnese'
              ? 200
              : 160;
      const maxTokens = Math.min(baseMaxTokens, Math.max(48, Math.round(inputWords * 2.6 + 32)));
      const firstPass = await this.generateSingle(messages, maxTokens, (partial, tps) => {
        const cleaned = sanitizeSlmSlotOutput(partial, slot.key, rawInput);
        if (cleaned) {
          params.onSlotStream?.(slot.key, cleaned, tps);
        }
      });

      if (this.aborted) break;

      let candidate = sanitizeSlmSlotOutput(firstPass.text, slot.key, rawInput);
      if (!candidate) {
        candidate = rawInput;
      }

      let report = auditLetterFacts(rawInput, candidate);
      let finalMode: SlotLoopItemResult['mode'] = 'slm';
      let finalTps = firstPass.tokensPerSec;

      // Pass 2 (auto-retry): Targeted Fact-Guard repair if critical deviation detected
      if (report.status === 'critical') {
        params.onSlotStatus?.({
          slotKey: slot.key,
          index: i + 1,
          total: populated.length,
          phase: 'repairing',
          tokensPerSec: finalTps,
        });

        const repairMsgs = buildFactRepairMessages(slot, rawInput, candidate, report, spec);
        const repairPass = await this.generateSingle(repairMsgs, maxTokens, (partial, tps) => {
          const cleaned = sanitizeSlmSlotOutput(partial, slot.key, rawInput);
          if (cleaned) {
            params.onSlotStream?.(slot.key, cleaned, tps);
          }
        });

        if (this.aborted) break;

        const repaired = sanitizeSlmSlotOutput(repairPass.text, slot.key, rawInput);
        const repairedReport = repaired ? auditLetterFacts(rawInput, repaired) : null;
        finalTps = repairPass.tokensPerSec;

        if (repaired && repairedReport && repairedReport.status !== 'critical') {
          candidate = repaired;
          report = repairedReport;
          finalMode = 'slm-repaired';
        } else {
          // Clinical safety invariant: never silently keep hallucinated numbers or dropped negations
          candidate = rawInput;
          report = auditLetterFacts(rawInput, rawInput);
          finalMode = 'fallback-original';
        }
      }

      params.onSlotStatus?.({
        slotKey: slot.key,
        index: i + 1,
        total: populated.length,
        phase: finalMode === 'fallback-original' ? 'fallback' : 'done',
        tokensPerSec: finalTps,
      });

      const item: SlotLoopItemResult = {
        slotKey: slot.key,
        text: candidate,
        mode: finalMode,
        factReport: report,
        tokensPerSec: finalTps,
      };
      results.push(item);
      params.onSlotComplete?.(item);
    }

    return results;
  }

  public async dispose(): Promise<void> {
    this.aborted = true;
    if (this.worker) {
      const w = this.worker;
      this.worker = null;
      this.loadedMeta = null;
      try {
        const requestId = this.nextId();
        w.postMessage({ type: 'dispose', requestId } satisfies SlmWorkerInbound);
      } catch {
        // ignore
      }
      setTimeout(() => {
        try {
          w.terminate();
        } catch {
          // ignore
        }
      }, 100);
    }
    for (const p of this.pending.values()) {
      p.reject(new Error('SLM-Worker entladen.'));
    }
    this.pending.clear();
  }

  private nextId(): string {
    this.reqCounter += 1;
    return `slm-${this.reqCounter}`;
  }

  private send(
    payload: SlmWorkerInbound,
    requestId: string,
    onProgress?: (progress: SlmLoadProgress) => void,
    onToken?: (partialText: string, tokensPerSec: number) => void
  ): Promise<unknown> {
    return new Promise((resolve, reject) => {
      if (!this.worker) {
        reject(new Error('SLM-Worker nicht initialisiert.'));
        return;
      }
      this.pending.set(requestId, { resolve, reject, onProgress, onToken });
      this.worker.postMessage(payload);
    });
  }

  private handleMessage(msg: SlmWorkerOutbound): void {
    const req = this.pending.get(msg.requestId);
    if (!req) return;

    if (msg.type === 'progress') {
      req.onProgress?.({
        status: 'downloading',
        progressPct: msg.progressPct,
        message: msg.message,
      });
      return;
    }

    if (msg.type === 'token') {
      req.onToken?.(msg.text, msg.tokensPerSec);
      return;
    }

    this.pending.delete(msg.requestId);

    if (msg.type === 'error') {
      req.reject(new Error(msg.message));
      return;
    }

    if (msg.type === 'loaded') {
      req.resolve({
        modelId: msg.modelId,
        actualDevice: msg.actualDevice,
        dtype: msg.dtype,
        loadTimeMs: msg.loadTimeMs,
      } satisfies LoadedSlmMeta);
      return;
    }

    if (msg.type === 'generated') {
      req.resolve({
        text: msg.text,
        tokenCount: msg.tokenCount,
        tokensPerSec: msg.tokensPerSec,
        elapsedMs: msg.elapsedMs,
      });
      return;
    }

    req.resolve(true);
  }
}
