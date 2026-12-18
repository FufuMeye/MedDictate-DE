/// <reference lib="webworker" />
import * as ort from 'onnxruntime-web/wasm';
import { computeRms } from '../audio/wav';
import { ENGINE_REGISTRY } from '../config/engines';
import {
  buildWordConfidences,
  getDefaultMedicalHotwords,
  HotwordTrie,
  logSoftmaxSlice,
  normalizeSpeechPeak,
  topKIndices,
  type HotwordTrieNode,
} from './hotwordTrie';
import { computeNemoLogMel, NEMO_128_MEL_CONFIG } from './melSpectrogram';
import type { ComputeDevice, WordConfidence, WorkerInboundMessage, WorkerOutboundMessage } from './types';

/**
 * Variable-length Parakeet TDT 0.6B v3 / Mediform parakeet-medical-de Worker (INT8 ONNX).
 * Supports both:
 *   - Local offline export from Colab (`00_export_existing_models_onnx.ipynb`) in `/models/mediform-parakeet-medical-de/`
 *   - Remote Hugging Face ONNX repos (e.g. `CoderViking/parakeet-tdt-0.6b-v3-onnx` or user's exported medical repo)
 *
 * Expected files:
 *   - encoder-model.int8.onnx
 *   - decoder_joint-model.int8.onnx
 *   - vocab.txt (or tokens.txt)
 *   - nemo128.onnx (optional; falls back cleanly to pure-TS 128-bin NeMo Log-Mel)
 */

const TDT_DURATIONS = [0, 1, 2, 3, 4];
const CACHE_NAME = 'meddictate-onnx-cache-v1';

interface ParakeetState {
  preprocessor: ort.InferenceSession | null;
  encoder: ort.InferenceSession;
  decoderJoint: ort.InferenceSession;
  vocab: string[];
  blankId: number;
  predNumLayers: number;
  predHiddenSize: number;
  hotwordTrie: HotwordTrie;
  cacheKey: string;
}

let state: ParakeetState | null = null;

function post(msg: WorkerOutboundMessage): void {
  self.postMessage(msg);
}

function resolveThreads(requested?: number): number {
  const isolated = Boolean((self as unknown as { crossOriginIsolated?: boolean }).crossOriginIsolated);
  if (!isolated) return 1;
  const cores = typeof navigator !== 'undefined' ? navigator.hardwareConcurrency || 4 : 4;
  return Math.max(1, Math.min(requested ?? cores - 1, 4));
}

async function fetchWithCache(
  url: string,
  allowCache: boolean,
  onProgress?: (loaded: number, total: number) => void
): Promise<ArrayBuffer> {
  if (allowCache && typeof caches !== 'undefined') {
    try {
      const cache = await caches.open(CACHE_NAME);
      const cached = await cache.match(url);
      if (cached) {
        const buf = await cached.arrayBuffer();
        onProgress?.(buf.byteLength, buf.byteLength);
        return buf;
      }
    } catch {
      // ignore
    }
  }

  const resp = await fetch(url);
  if (!resp.ok) {
    throw new Error(`HTTP ${resp.status} beim Laden von ${url}`);
  }

  const contentLength = Number(resp.headers.get('content-length') || 0);
  if (!resp.body || !contentLength) {
    const buf = await resp.arrayBuffer();
    if (allowCache && typeof caches !== 'undefined') {
      try {
        const cache = await caches.open(CACHE_NAME);
        await cache.put(url, new Response(buf.slice(0)));
      } catch {
        // ignore
      }
    }
    onProgress?.(buf.byteLength, buf.byteLength);
    return buf;
  }

  const reader = resp.body.getReader();
  const chunks: Uint8Array[] = [];
  let loaded = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    if (value) {
      chunks.push(value);
      loaded += value.byteLength;
      onProgress?.(loaded, contentLength);
    }
  }

  const merged = new Uint8Array(loaded);
  let offset = 0;
  for (const c of chunks) {
    merged.set(c, offset);
    offset += c.byteLength;
  }

  if (allowCache && typeof caches !== 'undefined') {
    try {
      const cache = await caches.open(CACHE_NAME);
      await cache.put(url, new Response(merged.buffer.slice(0)));
    } catch {
      // ignore
    }
  }

  return merged.buffer;
}

function parseVocab(text: string): { vocab: string[]; blankId: number } {
  const vocab: string[] = [];
  let blankId = -1;
  for (const rawLine of text.split(/\r?\n/)) {
    const line = rawLine.trim();
    if (!line) continue;
    const lastSpace = line.lastIndexOf(' ');
    if (lastSpace === -1) {
      vocab.push(line);
    } else {
      const sym = line.slice(0, lastSpace);
      const id = Number(line.slice(lastSpace + 1));
      if (!Number.isNaN(id)) {
        vocab[id] = sym;
        if (sym === '<blk>' || sym === '<blank>') blankId = id;
      }
    }
  }
  if (blankId === -1) blankId = vocab.length - 1;
  return { vocab, blankId };
}

function detokenize(ids: number[], vocab: string[]): string {
  let out = '';
  for (const id of ids) {
    const sym = vocab[id];
    if (!sym || sym === '<blk>' || sym === '<blank>' || sym === '<unk>' || sym === '<pad>' || /^<\|.*\|>$/.test(sym)) continue;
    out += sym;
  }
  return out
    .replace(/▁/g, ' ')
    .replace(/\s+([.,:;!?])/g, '$1')
    .replace(/\s+/g, ' ')
    .trim();
}

function argmaxSlice(arr: Float32Array, start: number, count: number): number {
  let bestIdx = 0;
  let bestVal = -Infinity;
  for (let i = 0; i < count; i++) {
    const v = arr[start + i];
    if (v > bestVal) {
      bestVal = v;
      bestIdx = i;
    }
  }
  return bestIdx;
}

interface TdtBeam {
  emitted: number[];
  tokenProbs: number[];
  key: string;
  lastToken: number;
  hData: Float32Array;
  cData: Float32Array;
  score: number;
  trieNode: HotwordTrieNode;
  accumulatedBoost: number;
}

function pruneTdtBeams(beams: TdtBeam[], beamSize: number): TdtBeam[] {
  const bestByKey = new Map<string, TdtBeam>();
  for (const b of beams) {
    const existing = bestByKey.get(b.key);
    if (!existing || b.score > existing.score) {
      bestByKey.set(b.key, b);
    }
  }
  const unique = Array.from(bestByKey.values());
  unique.sort((a, b) => b.score - a.score);
  return unique.slice(0, beamSize);
}

function collectTdtCandidates(
  logProbs: Float32Array,
  vocabSize: number,
  blankId: number,
  trie: HotwordTrie,
  trieNode: HotwordTrieNode
): number[] {
  const topIds = topKIndices(logProbs, vocabSize, 4, blankId);
  const seen = new Set<number>(topIds);
  const minThreshold = trieNode === trie.root ? -3.2 : -4.5;
  for (const cid of trie.getActiveContinuations(trieNode)) {
    if (cid !== blankId && cid < vocabSize && logProbs[cid] >= minThreshold && !seen.has(cid)) {
      seen.add(cid);
      topIds.push(cid);
    }
  }
  return topIds;
}

async function runBeamTdtWithTrie(
  pk: ParakeetState,
  samples: Float32Array,
  beamSize = 4
): Promise<{ text: string; wordConfidences: WordConfidence[] }> {
  samples = normalizeSpeechPeak(samples);
  let melTensor: ort.Tensor;
  let melLenTensor: ort.Tensor;

  if (pk.preprocessor) {
    const preIn = pk.preprocessor.inputNames;
    const preOut = await pk.preprocessor.run({
      [preIn[0]]: new ort.Tensor('float32', samples, [1, samples.length]),
      [preIn[1]]: new ort.Tensor('int64', BigInt64Array.from([BigInt(samples.length)]), [1]),
    });
    melTensor = preOut[pk.preprocessor.outputNames[0]];
    melLenTensor = preOut[pk.preprocessor.outputNames[1]];
  } else {
    const { features, numFrames, nMels } = computeNemoLogMel(samples, NEMO_128_MEL_CONFIG);
    melTensor = new ort.Tensor('float32', features, [1, nMels, numFrames]);
    melLenTensor = new ort.Tensor('int64', BigInt64Array.from([BigInt(numFrames)]), [1]);
  }

  const encIn = pk.encoder.inputNames;
  const encOut = await pk.encoder.run({
    [encIn[0]]: melTensor,
    [encIn[1]]: melLenTensor,
  });

  const encTensor = encOut[pk.encoder.outputNames[0]];
  const encLenTensor = encOut[pk.encoder.outputNames[1]];
  const dims = encTensor.dims;
  const encData = encTensor.data as Float32Array;
  const validT = encLenTensor ? Number((encLenTensor.data as BigInt64Array)[0]) : dims[2];
  const isChannelFirst = dims[1] > dims[2] || dims[2] === validT;
  const encDim = isChannelFirst ? dims[1] : dims[2];
  const totalT = isChannelFirst ? dims[2] : dims[1];
  const T = Math.min(validT, totalT);

  const djIn = pk.decoderJoint.inputNames;
  const djOutNames = pk.decoderJoint.outputNames;
  const stateDims = [pk.predNumLayers, 1, pk.predHiddenSize];
  const stateSize = pk.predNumLayers * 1 * pk.predHiddenSize;
  const vocabSize = pk.blankId + 1;
  const trie = pk.hotwordTrie;
  const maxSymbolsPerStep = 6;

  const frameBuf = new Float32Array(encDim);
  const logProbBuf = new Float32Array(vocabSize);

  // Time-synchronous bucket queue for variable TDT duration jumps [0..4]
  const buckets: TdtBeam[][] = Array.from({ length: T + 1 }, () => []);
  buckets[0].push({
    emitted: [],
    tokenProbs: [],
    key: '',
    lastToken: pk.blankId,
    hData: new Float32Array(stateSize),
    cData: new Float32Array(stateSize),
    score: 0,
    trieNode: trie.root,
    accumulatedBoost: 0,
  });

  for (let t = 0; t < T; t++) {
    if (buckets[t].length === 0) continue;
    let frontier = pruneTdtBeams(buckets[t], beamSize);
    buckets[t] = [];

    if (isChannelFirst) {
      for (let d = 0; d < encDim; d++) frameBuf[d] = encData[d * totalT + t];
    } else {
      frameBuf.set(encData.subarray(t * encDim, (t + 1) * encDim));
    }
    const encFrameTensor = new ort.Tensor('float32', frameBuf, [1, encDim, 1]);

    for (let sym = 0; sym < maxSymbolsPerStep && frontier.length > 0; sym++) {
      const nextFrontier: TdtBeam[] = [];

      for (const beam of frontier) {
        const feeds: Record<string, ort.Tensor> = {
          [djIn[0]]: encFrameTensor,
          [djIn[1]]: new ort.Tensor('int32', Int32Array.from([beam.lastToken]), [1, 1]),
          [djIn[2]]: new ort.Tensor('int32', Int32Array.from([1]), [1]),
          [djIn[3]]: new ort.Tensor('float32', beam.hData, stateDims),
          [djIn[4]]: new ort.Tensor('float32', beam.cData, stateDims),
        };

        const out = await pk.decoderJoint.run(feeds);
        const logits = out[djOutNames[0]].data as Float32Array;
        const effectiveVocab = Math.min(vocabSize, logits.length);
        const logProbs = logSoftmaxSlice(logits, 0, effectiveVocab, logProbBuf);

        const durOffset = vocabSize;
        const durCount = Math.min(TDT_DURATIONS.length, Math.max(0, logits.length - durOffset));
        const durLogProbs = durCount > 0 ? logSoftmaxSlice(logits, durOffset, durCount) : null;
        const durIdx = durCount > 0 ? argmaxSlice(logits, durOffset, durCount) : 1;
        const bestDur = TDT_DURATIONS[durIdx] ?? 1;
        const bestDurLogP = durLogProbs ? durLogProbs[durIdx] : 0;

        const argmaxTok = argmaxSlice(logProbs, 0, effectiveVocab);
        const blankLogP = logProbs[pk.blankId];

        // Critical TDT invariant: a blank transition NEVER jumps by a non-blank word's multi-frame
        // duration (which would leap over spoken words!). When blank is not argmax, step = 1.
        if (blankLogP > -3.5) {
          const blankStep = argmaxTok === pk.blankId ? (bestDur === 0 ? 1 : bestDur) : 1;
          const blankDurLp =
            argmaxTok === pk.blankId ? bestDurLogP : (durLogProbs && durCount > 1 ? durLogProbs[1] : 0);
          buckets[Math.min(T, t + blankStep)].push({
            ...beam,
            score: beam.score + blankLogP + blankDurLp,
          });
        }

        // Fast path: skip non-blank expansion when frame is >96% blank and no active Trie match
        let hasActiveTrieMatch = false;
        if (blankLogP > -0.04) {
          if (beam.trieNode !== trie.root) {
            for (const cid of trie.getActiveContinuations(beam.trieNode)) {
              if (cid < effectiveVocab && logProbs[cid] >= -4.2) {
                hasActiveTrieMatch = true;
                break;
              }
            }
          }
          if (!hasActiveTrieMatch) continue;
        }

        const outH = new Float32Array(out[djOutNames[djOutNames.length - 2]].data as Float32Array);
        const outC = new Float32Array(out[djOutNames[djOutNames.length - 1]].data as Float32Array);
        const candidates = collectTdtCandidates(logProbs, effectiveVocab, pk.blankId, trie, beam.trieNode);

        for (const tok of candidates) {
          const tokLogP = logProbs[tok];
          if (tokLogP < -5.5) continue;
          const stepRes = trie.step(beam.trieNode, beam.accumulatedBoost, tok);
          const child: TdtBeam = {
            emitted: [...beam.emitted, tok],
            tokenProbs: [...beam.tokenProbs, Math.exp(tokLogP)],
            key: beam.key ? `${beam.key},${tok}` : `${tok}`,
            lastToken: tok,
            hData: outH,
            cData: outC,
            score: beam.score + tokLogP + bestDurLogP + stepRes.scoreDelta,
            trieNode: stepRes.nextNode,
            accumulatedBoost: stepRes.nextAccumulatedBoost,
          };

          if (bestDur === 0 && sym < maxSymbolsPerStep - 1) {
            nextFrontier.push(child);
          } else {
            const step = bestDur === 0 ? 1 : bestDur;
            buckets[Math.min(T, t + step)].push(child);
          }
        }
      }

      frontier = pruneTdtBeams(nextFrontier, beamSize);
    }

    // Any remaining zero-duration frontier advances to t + 1
    for (const b of frontier) {
      buckets[Math.min(T, t + 1)].push(b);
    }
  }

  const finished = pruneTdtBeams(buckets[T], beamSize * 2);
  let bestBeam = finished[0];
  let bestFinal = -Infinity;
  for (const b of finished) {
    const finalScore = b.score - b.accumulatedBoost;
    if (finalScore > bestFinal) {
      bestFinal = finalScore;
      bestBeam = b;
    }
  }

  const bestIds = bestBeam ? bestBeam.emitted : [];
  const bestProbs = bestBeam ? bestBeam.tokenProbs : [];
  return {
    text: detokenize(bestIds, pk.vocab),
    wordConfidences: buildWordConfidences(bestIds, bestProbs, pk.vocab),
  };
}

async function runGreedyTdt(
  pk: ParakeetState,
  samples: Float32Array
): Promise<{ text: string; wordConfidences: WordConfidence[] }> {
  samples = normalizeSpeechPeak(samples);
  let melTensor: ort.Tensor;
  let melLenTensor: ort.Tensor;

  if (pk.preprocessor) {
    const preIn = pk.preprocessor.inputNames;
    const preOut = await pk.preprocessor.run({
      [preIn[0]]: new ort.Tensor('float32', samples, [1, samples.length]),
      [preIn[1]]: new ort.Tensor('int64', BigInt64Array.from([BigInt(samples.length)]), [1]),
    });
    melTensor = preOut[pk.preprocessor.outputNames[0]];
    melLenTensor = preOut[pk.preprocessor.outputNames[1]];
  } else {
    const { features, numFrames, nMels } = computeNemoLogMel(samples, NEMO_128_MEL_CONFIG);
    melTensor = new ort.Tensor('float32', features, [1, nMels, numFrames]);
    melLenTensor = new ort.Tensor('int64', BigInt64Array.from([BigInt(numFrames)]), [1]);
  }

  const encIn = pk.encoder.inputNames;
  const encOut = await pk.encoder.run({
    [encIn[0]]: melTensor,
    [encIn[1]]: melLenTensor,
  });

  const encTensor = encOut[pk.encoder.outputNames[0]];
  const encLenTensor = encOut[pk.encoder.outputNames[1]];
  const dims = encTensor.dims; // typically [1, D, T_sub]
  const encData = encTensor.data as Float32Array;
  const validT = encLenTensor ? Number((encLenTensor.data as BigInt64Array)[0]) : dims[2];
  const isChannelFirst = dims[1] > dims[2] || dims[2] === validT;
  const encDim = isChannelFirst ? dims[1] : dims[2];
  const totalT = isChannelFirst ? dims[2] : dims[1];
  const T = Math.min(validT, totalT);

  const djIn = pk.decoderJoint.inputNames;
  const djOutNames = pk.decoderJoint.outputNames;

  let hData = new Float32Array(pk.predNumLayers * 1 * pk.predHiddenSize);
  let cData = new Float32Array(pk.predNumLayers * 1 * pk.predHiddenSize);
  const stateDims = [pk.predNumLayers, 1, pk.predHiddenSize];

  const vocabSize = pk.blankId + 1;
  const frameBuf = new Float32Array(encDim);
  const logProbBuf = new Float32Array(vocabSize);
  const emitted: number[] = [];
  const emittedProbs: number[] = [];
  let lastToken = pk.blankId;
  let t = 0;
  let emittedAtFrame = 0;
  const maxSymbolsPerStep = 8;

  while (t < T) {
    if (isChannelFirst) {
      for (let d = 0; d < encDim; d++) {
        frameBuf[d] = encData[d * totalT + t];
      }
    } else {
      frameBuf.set(encData.subarray(t * encDim, (t + 1) * encDim));
    }

    // onnx-asr / parakeet.js merged decoder_joint inputs:
    // [encoder_outputs, targets, target_length, input_states_1, input_states_2]
    const feeds: Record<string, ort.Tensor> = {
      [djIn[0]]: new ort.Tensor('float32', frameBuf, [1, encDim, 1]),
      [djIn[1]]: new ort.Tensor('int32', Int32Array.from([lastToken]), [1, 1]),
      [djIn[2]]: new ort.Tensor('int32', Int32Array.from([1]), [1]),
      [djIn[3]]: new ort.Tensor('float32', hData, stateDims),
      [djIn[4]]: new ort.Tensor('float32', cData, stateDims),
    };

    const out = await pk.decoderJoint.run(feeds);
    const logits = out[djOutNames[0]].data as Float32Array;
    const effectiveVocab = Math.min(vocabSize, logits.length);
    const tokenId = argmaxSlice(logits, 0, effectiveVocab);

    // TDT duration head is appended right after vocab logits
    const durOffset = vocabSize;
    const durCount = Math.min(TDT_DURATIONS.length, Math.max(0, logits.length - durOffset));
    const durIdx = durCount > 0 ? argmaxSlice(logits, durOffset, durCount) : 1;
    let step = TDT_DURATIONS[durIdx] ?? 1;

    if (tokenId !== pk.blankId) {
      const lp = logSoftmaxSlice(logits, 0, effectiveVocab, logProbBuf);
      emitted.push(tokenId);
      emittedProbs.push(Math.exp(lp[tokenId]));
      lastToken = tokenId;
      hData = new Float32Array(out[djOutNames[djOutNames.length - 2]].data as Float32Array);
      cData = new Float32Array(out[djOutNames[djOutNames.length - 1]].data as Float32Array);
      emittedAtFrame += 1;
      if (step === 0 && emittedAtFrame >= maxSymbolsPerStep) {
        step = 1;
      }
    } else if (step === 0) {
      step = 1;
    }

    if (step > 0) {
      t += step;
      emittedAtFrame = 0;
    }
  }

  return {
    text: detokenize(emitted, pk.vocab),
    wordConfidences: buildWordConfidences(emitted, emittedProbs, pk.vocab),
  };
}

self.onmessage = async (event: MessageEvent<WorkerInboundMessage>) => {
  const msg = event.data;

  if (msg.type === 'dispose') {
    if (state) {
      await Promise.allSettled([
        state.preprocessor?.release(),
        state.encoder.release(),
        state.decoderJoint.release(),
      ]);
      state = null;
    }
    post({ type: 'disposed', requestId: msg.requestId });
    return;
  }

  if (msg.type === 'load') {
    const startMs = performance.now();
    try {
      const cap = ENGINE_REGISTRY['mediform-parakeet-medical-de'];
      const { sourceMode, device, customModelPath, numThreads } = msg.options;
      const threadsUsed = resolveThreads(numThreads);

      ort.env.wasm.wasmPaths =
        sourceMode === 'offline-local'
          ? '/wasm/'
          : 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/';
      ort.env.wasm.numThreads = threadsUsed;
      ort.env.wasm.simd = true;

      const baseUrl =
        customModelPath?.trim().replace(/\/+$/, '') ||
        (sourceMode === 'offline-local'
          ? `/models/${cap.localModelDir}`
          : cap.defaultRemoteRepo);

      const cacheKey = `${sourceMode}:${device}:${baseUrl}`;
      if (state && state.cacheKey === cacheKey) {
        post({
          type: 'loaded',
          requestId: msg.requestId,
          loadTimeMs: 0,
          resolvedModelId: baseUrl,
          actualDevice: device,
          threadsUsed,
        });
        return;
      }

      const allowCache = sourceMode !== 'offline-local';
      const emitProgress = (progressPct: number, file: string, message: string) => {
        post({
          type: 'progress',
          requestId: msg.requestId,
          progress: { status: 'downloading', progressPct, file, message },
        });
      };

      emitProgress(4, 'vocab.txt', 'Lade Parakeet Vokabular...');
      let vocabBuf: ArrayBuffer;
      try {
        vocabBuf = await fetchWithCache(`${baseUrl}/vocab.txt`, allowCache);
      } catch {
        vocabBuf = await fetchWithCache(`${baseUrl}/tokens.txt`, allowCache);
      }
      const { vocab, blankId } = parseVocab(new TextDecoder().decode(vocabBuf));

      // Optional nemo128.onnx preprocessor (if absent, pure-TS 128-mel extractor runs automatically)
      let preBuf: ArrayBuffer | null = null;
      try {
        emitProgress(8, 'nemo128.onnx', 'Prüfe optionalen nemo128.onnx Preprocessor...');
        preBuf = await fetchWithCache(`${baseUrl}/nemo128.onnx`, allowCache);
      } catch {
        preBuf = null;
      }

      emitProgress(12, 'encoder-model.int8.onnx', 'Lade Parakeet TDT Encoder (~622 MB INT8)...');
      const encBuf = await fetchWithCache(`${baseUrl}/encoder-model.int8.onnx`, allowCache, (loaded, total) => {
        const pct = total > 0 ? 12 + Math.round((loaded / total) * 72) : 50;
        emitProgress(
          pct,
          'encoder-model.int8.onnx',
          `Lade Parakeet Encoder (${Math.round(loaded / 1048576)} MB)...`
        );
      });

      emitProgress(86, 'decoder_joint-model.int8.onnx', 'Lade Parakeet TDT Decoder/Joiner (~25 MB INT8)...');
      const decJointBuf = await fetchWithCache(`${baseUrl}/decoder_joint-model.int8.onnx`, allowCache);

      post({
        type: 'progress',
        requestId: msg.requestId,
        progress: {
          status: 'initializing',
          progressPct: 94,
          message: 'Initialisiere Parakeet TDT ONNX Sessions (RAM-Intensiv)...',
        },
      });

      const actualDevice: ComputeDevice = device;
      const providers = actualDevice === 'webgpu' ? ['webgpu', 'wasm'] : ['wasm'];
      const sessionOptions: ort.InferenceSession.SessionOptions = {
        executionProviders: providers,
        graphOptimizationLevel: 'all',
      };

      const preprocessor = preBuf ? await ort.InferenceSession.create(preBuf, { executionProviders: ['wasm'] }) : null;
      const encoder = await ort.InferenceSession.create(encBuf, sessionOptions);
      const decoderJoint = await ort.InferenceSession.create(decJointBuf, { executionProviders: ['wasm'] });

      const hotwordTrie = new HotwordTrie(vocab, getDefaultMedicalHotwords());

      state = {
        preprocessor,
        encoder,
        decoderJoint,
        vocab,
        blankId,
        predNumLayers: 2,
        predHiddenSize: 640,
        hotwordTrie,
        cacheKey,
      };

      post({
        type: 'progress',
        requestId: msg.requestId,
        progress: {
          status: 'ready',
          progressPct: 100,
          message: `Parakeet TDT bereit (${threadsUsed} Thread${threadsUsed > 1 ? 's' : ''}, ${hotwordTrie.indexedWordCount} Arznei-Hotwords)`,
        },
      });

      post({
        type: 'loaded',
        requestId: msg.requestId,
        loadTimeMs: Math.round(performance.now() - startMs),
        resolvedModelId: baseUrl,
        actualDevice,
        threadsUsed,
      });
    } catch (err) {
      post({
        type: 'error',
        requestId: msg.requestId,
        error: `Parakeet-Ladefehler: ${err instanceof Error ? err.message : String(err)}`,
      });
    }
    return;
  }

  if (msg.type === 'transcribe') {
    try {
      if (!state) {
        throw new Error('Parakeet-Modell ist nicht geladen.');
      }

      const audioDurationMs = Math.max(1, (msg.samples.length / msg.sampleRate) * 1000);
      const rms = computeRms(msg.samples);

      if (rms < 0.0045) {
        post({
          type: 'result',
          requestId: msg.requestId,
          result: {
            engineId: 'mediform-parakeet-medical-de',
            rawText: '',
            audioDurationMs: Math.round(audioDurationMs),
            inferenceMs: 1,
            rtf: 0.001,
            skippedSilence: true,
          },
        });
        return;
      }

      const startMs = performance.now();
      const useHotwords = msg.enableHotwordBiasing === true;
      const decoded = useHotwords
        ? await runBeamTdtWithTrie(state, msg.samples, 4)
        : await runGreedyTdt(state, msg.samples);
      const inferenceMs = Math.max(1, performance.now() - startMs);

      post({
        type: 'result',
        requestId: msg.requestId,
        result: {
          engineId: 'mediform-parakeet-medical-de',
          rawText: decoded.text,
          wordConfidences: decoded.wordConfidences,
          audioDurationMs: Math.round(audioDurationMs),
          inferenceMs: Math.round(inferenceMs),
          rtf: Number((inferenceMs / audioDurationMs).toFixed(3)),
        },
      });
    } catch (err) {
      post({
        type: 'error',
        requestId: msg.requestId,
        error: `Parakeet-Transkriptionsfehler: ${err instanceof Error ? err.message : String(err)}`,
      });
    }
  }
};
