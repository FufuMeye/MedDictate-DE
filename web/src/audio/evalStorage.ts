import type { RecordedEvalClip } from '../benchmark/prompts';
import { encodeWav16kMono, TARGET_SAMPLE_RATE } from './wav';

const DB_NAME = 'meddictate_de_eval_recordings_v1';
const STORE_NAME = 'clips';

interface StoredRecord {
  promptId: string;
  samples: ArrayBuffer;
  durationMs: number;
  recordedAt: string;
}

function openDb(): Promise<IDBDatabase | null> {
  if (typeof indexedDB === 'undefined') return Promise.resolve(null);
  return new Promise((resolve) => {
    try {
      const req = indexedDB.open(DB_NAME, 1);
      req.onupgradeneeded = () => {
        const db = req.result;
        if (!db.objectStoreNames.contains(STORE_NAME)) {
          db.createObjectStore(STORE_NAME, { keyPath: 'promptId' });
        }
      };
      req.onsuccess = () => resolve(req.result);
      req.onerror = () => resolve(null);
    } catch {
      resolve(null);
    }
  });
}

export async function saveClipPersistently(clip: RecordedEvalClip): Promise<void> {
  // 1. Save in browser IndexedDB (survives refresh / restart / offline)
  const db = await openDb();
  if (db) {
    await new Promise<void>((resolve) => {
      const tx = db.transaction(STORE_NAME, 'readwrite');
      const copy = new Float32Array(clip.samples);
      const record: StoredRecord = {
        promptId: clip.promptId,
        samples: copy.buffer,
        durationMs: clip.durationMs,
        recordedAt: clip.recordedAt,
      };
      tx.objectStore(STORE_NAME).put(record);
      tx.oncomplete = () => resolve();
      tx.onerror = () => resolve();
    });
  }

  // 2. Also mirror as real 16kHz WAV file into `eval/recordings/<promptId>.wav` when local dev server supports it
  try {
    const wavBlob = encodeWav16kMono(clip.samples, TARGET_SAMPLE_RATE);
    await fetch(`/api/eval-recordings/${encodeURIComponent(clip.promptId)}`, {
      method: 'PUT',
      headers: { 'Content-Type': 'audio/wav' },
      body: wavBlob,
    });
  } catch {
    // Static/offline production hosting has no write endpoint – IndexedDB still persists everything.
  }
}

export async function deleteClipPersistently(promptId: string): Promise<void> {
  const db = await openDb();
  if (db) {
    await new Promise<void>((resolve) => {
      const tx = db.transaction(STORE_NAME, 'readwrite');
      tx.objectStore(STORE_NAME).delete(promptId);
      tx.oncomplete = () => resolve();
      tx.onerror = () => resolve();
    });
  }

  try {
    await fetch(`/api/eval-recordings/${encodeURIComponent(promptId)}`, {
      method: 'DELETE',
    });
  } catch {
    // ignore in static mode
  }
}

export async function loadPersistedClips(): Promise<Record<string, RecordedEvalClip>> {
  const result: Record<string, RecordedEvalClip> = {};

  const db = await openDb();
  if (db) {
    const records = await new Promise<StoredRecord[]>((resolve) => {
      const tx = db.transaction(STORE_NAME, 'readonly');
      const req = tx.objectStore(STORE_NAME).getAll();
      req.onsuccess = () => resolve((req.result as StoredRecord[]) ?? []);
      req.onerror = () => resolve([]);
    });

    for (const rec of records) {
      result[rec.promptId] = {
        promptId: rec.promptId,
        samples: new Float32Array(rec.samples),
        durationMs: rec.durationMs,
        recordedAt: rec.recordedAt,
      };
    }
  }

  // Also restore any WAVs already present in `eval/recordings/` on disk (dev server)
  try {
    const listResp = await fetch('/api/eval-recordings');
    if (listResp.ok) {
      const { files } = (await listResp.json()) as { files: string[] };
      for (const promptId of files) {
        if (result[promptId]) continue;
        const wavResp = await fetch(`/api/eval-recordings/${encodeURIComponent(promptId)}`);
        if (!wavResp.ok) continue;
        const buf = await wavResp.arrayBuffer();
        const samples = decodePcm16WavBuffer(buf);
        if (samples) {
          result[promptId] = {
            promptId,
            samples,
            durationMs: Math.round((samples.length / TARGET_SAMPLE_RATE) * 1000),
            recordedAt: new Date().toISOString(),
          };
        }
      }
    }
  } catch {
    // ignore in static mode
  }

  return result;
}

function decodePcm16WavBuffer(buf: ArrayBuffer): Float32Array | null {
  if (buf.byteLength < 44) return null;
  const view = new DataView(buf);
  const numSamples = Math.floor((buf.byteLength - 44) / 2);
  const out = new Float32Array(numSamples);
  for (let i = 0; i < numSamples; i++) {
    out[i] = view.getInt16(44 + i * 2, true) / 32768;
  }
  return out;
}
