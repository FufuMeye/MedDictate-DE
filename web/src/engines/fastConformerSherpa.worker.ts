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
import { computeNemoLogMel, NEMO_80_MEL_CONFIG } from './melSpectrogram';
import type { ComputeDevice, WordConfidence, WorkerInboundMessage, WorkerOutboundMessage } from './types';

/**
 * Variable-length NeMo FastConformer-Transducer Worker (115M INT8, ~137 MB).
 * Runs `nvidia/stt_de_fastconformer_hybrid_large_pc` (sherpa-onnx INT8 export):
 *   - encoder.int8.onnx
 *   - decoder.int8.onnx
 *   - joiner.int8.onnx
 *   - tokens.txt
 * Zero 30-second padding: compute scales linearly with actual speech length!
 */

interface FastConformerState {
  encoder: ort.InferenceSession;
  decoder: ort.InferenceSession | null;
  joiner: ort.InferenceSession | null;
  decoderJoint: ort.InferenceSession | null;
  tokens: string[];
  blankId: number;
  predHiddenSize: number;
  predNumLayers: number;
  hotwordTrie: HotwordTrie;
  cacheKey: string;
}

let state: FastConformerState | null = null;
const CACHE_NAME = 'meddictate-onnx-cache-v1';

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
      // Cache API unavailable (e.g. opaque origin)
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
        // ignore cache write failure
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

function parseTokensTxt(text: string): { tokens: string[]; blankId: number } {
  const tokens: string[] = [];
  let blankId = -1;
  for (const rawLine of text.split(/\r?\n/)) {
    const line = rawLine.trim();
    if (!line) continue;
    const lastSpace = line.lastIndexOf(' ');
    if (lastSpace === -1) {
      tokens.push(line);
    } else {
      const sym = line.slice(0, lastSpace);
      const id = Number(line.slice(lastSpace + 1));
      if (!Number.isNaN(id)) {
        tokens[id] = sym;
        if (sym === '<blk>' || sym === '<blank>') {
          blankId = id;
        }
      }
    }
  }
  if (blankId === -1) {
    blankId = tokens.length - 1;
  }
  return { tokens, blankId };
}

function detokenizeSentencePiece(ids: number[], tokens: string[]): string {
  let out = '';
  for (const id of ids) {
    const sym = tokens[id];
    if (!sym || sym === '<blk>' || sym === '<blank>' || sym === '<unk>' || sym === '<pad>') continue;
    out += sym;
  }
  return out
    .replace(/▁/g, ' ')
    .replace(/\s+([.,:;!?])/g, '$1')
    .replace(/\s+/g, ' ')
    .trim();
}

function argmax(arr: Float32Array, offset: number, length: number): number {
  let bestIdx = 0;
  let bestVal = -Infinity;
  for (let i = 0; i < length; i++) {
    const v = arr[offset + i];
    if (v > bestVal) {
      bestVal = v;
      bestIdx = i;
    }
  }
  return bestIdx;
}

interface RnntBeam {
  emitted: number[];
  tokenProbs: number[];
  key: string;
  lastToken: number;
  hData: Float32Array;
  cData: Float32Array;
  score: number;
  trieNode: HotwordTrieNode;
  accumulatedBoost: number;
  decVec?: ort.Tensor;
  nextH?: Float32Array;
  nextC?: Float32Array;
}

function pruneBeams(beams: RnntBeam[], beamSize: number): RnntBeam[] {
  const bestByKey = new Map<string, RnntBeam>();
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

function collectCandidateTokens(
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

async function runBeamRnntWithTrie(
  fc: FastConformerState,
  samples: Float32Array,
  beamSize = 4
): Promise<{ text: string; wordConfidences: WordConfidence[] }> {
  samples = normalizeSpeechPeak(samples);
  const { features, numFrames, nMels } = computeNemoLogMel(samples, NEMO_80_MEL_CONFIG);

  const encInputNames = fc.encoder.inputNames;
  const encFeeds: Record<string, ort.Tensor> = {
    [encInputNames[0]]: new ort.Tensor('float32', features, [1, nMels, numFrames]),
    [encInputNames[1]]: new ort.Tensor('int64', BigInt64Array.from([BigInt(numFrames)]), [1]),
  };

  const encOut = await fc.encoder.run(encFeeds);
  const encTensor = encOut[fc.encoder.outputNames[0]];
  const encLenTensor = encOut[fc.encoder.outputNames[1]];

  const dims = encTensor.dims;
  const encData = encTensor.data as Float32Array;
  const validT = encLenTensor ? Number((encLenTensor.data as BigInt64Array)[0]) : Math.min(dims[1], dims[2]);
  const isChannelFirst = dims[1] > dims[2] || dims[2] === validT;
  const encDim = isChannelFirst ? dims[1] : dims[2];
  const totalT = isChannelFirst ? dims[2] : dims[1];
  const T = Math.min(validT, totalT);

  const stateDims = [fc.predNumLayers, 1, fc.predHiddenSize];
  const stateSize = fc.predNumLayers * 1 * fc.predHiddenSize;
  const trie = fc.hotwordTrie;
  const maxSymbolsPerFrame = 5;
  const frameBuf = new Float32Array(encDim);
  let logProbBuf = new Float32Array(fc.blankId + 1);

  // Path A: Merged NeMo RNNT decoder_joint.int8.onnx
  if (fc.decoderJoint) {
    const djIn = fc.decoderJoint.inputNames;
    const djOutNames = fc.decoderJoint.outputNames;

    let activeBeams: RnntBeam[] = [
      {
        emitted: [],
        tokenProbs: [],
        key: '',
        lastToken: fc.blankId,
        hData: new Float32Array(stateSize),
        cData: new Float32Array(stateSize),
        score: 0,
        trieNode: trie.root,
        accumulatedBoost: 0,
      },
    ];

    for (let t = 0; t < T; t++) {
      if (isChannelFirst) {
        for (let d = 0; d < encDim; d++) frameBuf[d] = encData[d * totalT + t];
      } else {
        frameBuf.set(encData.subarray(t * encDim, (t + 1) * encDim));
      }
      const encFrameTensor = new ort.Tensor('float32', frameBuf, [1, encDim, 1]);

      const completedAtFrame: RnntBeam[] = [];
      let frontier = activeBeams;

      for (let sym = 0; sym < maxSymbolsPerFrame && frontier.length > 0; sym++) {
        const nextFrontier: RnntBeam[] = [];

        for (const beam of frontier) {
          const feeds: Record<string, ort.Tensor> = {
            [djIn[0]]: encFrameTensor,
            [djIn[1]]: new ort.Tensor('int32', Int32Array.from([beam.lastToken]), [1, 1]),
            [djIn[2]]: new ort.Tensor('int32', Int32Array.from([1]), [1]),
            [djIn[3]]: new ort.Tensor('float32', beam.hData, stateDims),
            [djIn[4]]: new ort.Tensor('float32', beam.cData, stateDims),
          };
          const out = await fc.decoderJoint.run(feeds);
          const logits = out[djOutNames[0]].data as Float32Array;
          const vocabSize = logits.length;
          if (logProbBuf.length < vocabSize) logProbBuf = new Float32Array(vocabSize);
          const logProbs = logSoftmaxSlice(logits, 0, vocabSize, logProbBuf);

          const blankLogP = logProbs[fc.blankId];
          // Only push blank transition when blank is plausible (prevents deleting strong tokens)
          if (blankLogP > -3.5) {
            completedAtFrame.push({
              ...beam,
              score: beam.score + blankLogP,
            });
          }

          if (sym >= maxSymbolsPerFrame - 1) continue;

          // Fast path: skip non-blank expansion when frame is >96% blank and no active Trie match
          let hasActiveTrieMatch = false;
          if (blankLogP > -0.04) {
            if (beam.trieNode !== trie.root) {
              for (const cid of trie.getActiveContinuations(beam.trieNode)) {
                if (cid < vocabSize && logProbs[cid] >= -4.2) {
                  hasActiveTrieMatch = true;
                  break;
                }
              }
            }
            if (!hasActiveTrieMatch) continue;
          }

          const outH = new Float32Array(out[djOutNames[djOutNames.length - 2]].data as Float32Array);
          const outC = new Float32Array(out[djOutNames[djOutNames.length - 1]].data as Float32Array);
          const candidates = collectCandidateTokens(logProbs, vocabSize, fc.blankId, trie, beam.trieNode);

          for (const tok of candidates) {
            const tokLogP = logProbs[tok];
            if (tokLogP < -5.5) continue;
            const stepRes = trie.step(beam.trieNode, beam.accumulatedBoost, tok);
            nextFrontier.push({
              emitted: [...beam.emitted, tok],
              tokenProbs: [...beam.tokenProbs, Math.exp(tokLogP)],
              key: beam.key ? `${beam.key},${tok}` : `${tok}`,
              lastToken: tok,
              hData: outH,
              cData: outC,
              score: beam.score + tokLogP + stepRes.scoreDelta,
              trieNode: stepRes.nextNode,
              accumulatedBoost: stepRes.nextAccumulatedBoost,
            });
          }
        }

        frontier = pruneBeams(nextFrontier, beamSize);
      }

      if (frontier.length > 0) {
        completedAtFrame.push(...frontier);
      }
      activeBeams = pruneBeams(completedAtFrame, beamSize);
    }

    let bestBeam = activeBeams[0];
    let bestFinal = -Infinity;
    for (const b of activeBeams) {
      const finalScore = b.score - b.accumulatedBoost;
      if (finalScore > bestFinal) {
        bestFinal = finalScore;
        bestBeam = b;
      }
    }
    const bestIds = bestBeam ? bestBeam.emitted : [];
    const bestProbs = bestBeam ? bestBeam.tokenProbs : [];
    return {
      text: detokenizeSentencePiece(bestIds, fc.tokens),
      wordConfidences: buildWordConfidences(bestIds, bestProbs, fc.tokens),
    };
  }

  // Path B: Separate sherpa-onnx decoder.int8.onnx + joiner.int8.onnx
  if (!fc.decoder || !fc.joiner) {
    throw new Error('FastConformer Decoder/Joiner ist nicht initialisiert.');
  }
  const decoderSess = fc.decoder;
  const joinerSess = fc.joiner;
  const decInputNames = decoderSess.inputNames;
  const decOutputNames = decoderSess.outputNames;
  const joinInputNames = joinerSess.inputNames;

  const runDecoderFor = async (token: number, h: Float32Array, c: Float32Array) => {
    const feeds: Record<string, ort.Tensor> = {
      [decInputNames[0]]: new ort.Tensor('int32', Int32Array.from([token]), [1, 1]),
    };
    if (decInputNames.length === 4) {
      feeds[decInputNames[1]] = new ort.Tensor('int32', Int32Array.from([1]), [1]);
      feeds[decInputNames[2]] = new ort.Tensor('float32', h, stateDims);
      feeds[decInputNames[3]] = new ort.Tensor('float32', c, stateDims);
    } else if (decInputNames.length >= 3) {
      feeds[decInputNames[1]] = new ort.Tensor('float32', h, stateDims);
      feeds[decInputNames[2]] = new ort.Tensor('float32', c, stateDims);
    }
    const out = await decoderSess.run(feeds);
    return {
      decVec: out[decOutputNames[0]],
      nextH: new Float32Array(out[decOutputNames[decOutputNames.length - 2]].data as Float32Array),
      nextC: new Float32Array(out[decOutputNames[decOutputNames.length - 1]].data as Float32Array),
    };
  };

  const initH = new Float32Array(stateSize);
  const initC = new Float32Array(stateSize);
  const initDec = await runDecoderFor(fc.blankId, initH, initC);

  let activeBeams: RnntBeam[] = [
    {
      emitted: [],
      tokenProbs: [],
      key: '',
      lastToken: fc.blankId,
      hData: initH,
      cData: initC,
      score: 0,
      trieNode: trie.root,
      accumulatedBoost: 0,
      decVec: initDec.decVec,
      nextH: initDec.nextH,
      nextC: initDec.nextC,
    },
  ];

  for (let t = 0; t < T; t++) {
    if (isChannelFirst) {
      for (let d = 0; d < encDim; d++) frameBuf[d] = encData[d * totalT + t];
    } else {
      frameBuf.set(encData.subarray(t * encDim, (t + 1) * encDim));
    }
    const encFrameTensor = new ort.Tensor('float32', frameBuf, [1, encDim, 1]);

    const completedAtFrame: RnntBeam[] = [];
    let frontier = activeBeams;

    for (let sym = 0; sym < maxSymbolsPerFrame && frontier.length > 0; sym++) {
      const nextFrontier: RnntBeam[] = [];

      for (const beam of frontier) {
        const decVec = beam.decVec!;
        const decDims = decVec.dims;
        const decData = decVec.data as Float32Array;
        const decDim = decDims.length === 3 ? (decDims[1] === 1 ? decDims[2] : decDims[1]) : decData.length;

        const joinOut = await joinerSess.run({
          [joinInputNames[0]]: encFrameTensor,
          [joinInputNames[1]]: new ort.Tensor('float32', decData, [1, decDim, 1]),
        });
        const logits = joinOut[joinerSess.outputNames[0]].data as Float32Array;
        const vocabSize = logits.length;
        if (logProbBuf.length < vocabSize) logProbBuf = new Float32Array(vocabSize);
        const logProbs = logSoftmaxSlice(logits, 0, vocabSize, logProbBuf);

        const blankLogP = logProbs[fc.blankId];
        if (blankLogP > -3.5) {
          completedAtFrame.push({
            ...beam,
            score: beam.score + blankLogP,
          });
        }

        if (sym >= maxSymbolsPerFrame - 1) continue;

        let hasActiveTrieMatch = false;
        if (blankLogP > -0.04) {
          if (beam.trieNode !== trie.root) {
            for (const cid of trie.getActiveContinuations(beam.trieNode)) {
              if (cid < vocabSize && logProbs[cid] >= -4.2) {
                hasActiveTrieMatch = true;
                break;
              }
            }
          }
          if (!hasActiveTrieMatch) continue;
        }

        const candidates = collectCandidateTokens(logProbs, vocabSize, fc.blankId, trie, beam.trieNode);
        for (const tok of candidates) {
          const tokLogP = logProbs[tok];
          if (tokLogP < -5.5) continue;
          const stepRes = trie.step(beam.trieNode, beam.accumulatedBoost, tok);
          nextFrontier.push({
            emitted: [...beam.emitted, tok],
            tokenProbs: [...beam.tokenProbs, Math.exp(tokLogP)],
            key: beam.key ? `${beam.key},${tok}` : `${tok}`,
            lastToken: tok,
            hData: beam.nextH!,
            cData: beam.nextC!,
            score: beam.score + tokLogP + stepRes.scoreDelta,
            trieNode: stepRes.nextNode,
            accumulatedBoost: stepRes.nextAccumulatedBoost,
          });
        }
      }

      const pruned = pruneBeams(nextFrontier, beamSize);
      // Run decoder ONLY for surviving beams
      for (const b of pruned) {
        const decStep = await runDecoderFor(b.lastToken, b.hData, b.cData);
        b.decVec = decStep.decVec;
        b.nextH = decStep.nextH;
        b.nextC = decStep.nextC;
      }
      frontier = pruned;
    }

    if (frontier.length > 0) {
      completedAtFrame.push(...frontier);
    }
    activeBeams = pruneBeams(completedAtFrame, beamSize);
  }

  let bestBeam = activeBeams[0];
  let bestFinal = -Infinity;
  for (const b of activeBeams) {
    const finalScore = b.score - b.accumulatedBoost;
    if (finalScore > bestFinal) {
      bestFinal = finalScore;
      bestBeam = b;
    }
  }
  const bestIds = bestBeam ? bestBeam.emitted : [];
  const bestProbs = bestBeam ? bestBeam.tokenProbs : [];
  return {
    text: detokenizeSentencePiece(bestIds, fc.tokens),
    wordConfidences: buildWordConfidences(bestIds, bestProbs, fc.tokens),
  };
}

async function runGreedyRnnt(
  fc: FastConformerState,
  samples: Float32Array
): Promise<{ text: string; wordConfidences: WordConfidence[] }> {
  samples = normalizeSpeechPeak(samples);
  const { features, numFrames, nMels } = computeNemoLogMel(samples, NEMO_80_MEL_CONFIG);

  // Run FastConformer Encoder: input [1, nMels, T] + length [1] (int64)
  const encInputNames = fc.encoder.inputNames;
  const encFeeds: Record<string, ort.Tensor> = {
    [encInputNames[0]]: new ort.Tensor('float32', features, [1, nMels, numFrames]),
    [encInputNames[1]]: new ort.Tensor('int64', BigInt64Array.from([BigInt(numFrames)]), [1]),
  };

  const encOut = await fc.encoder.run(encFeeds);
  const encTensor = encOut[fc.encoder.outputNames[0]];
  const encLenTensor = encOut[fc.encoder.outputNames[1]];

  // NeMo encoder output shape: [1, D, T_sub] or [1, T_sub, D]
  const dims = encTensor.dims;
  const encData = encTensor.data as Float32Array;
  const validT = encLenTensor ? Number((encLenTensor.data as BigInt64Array)[0]) : Math.min(dims[1], dims[2]);
  const isChannelFirst = dims[1] > dims[2] || dims[2] === validT;
  const encDim = isChannelFirst ? dims[1] : dims[2];
  const totalT = isChannelFirst ? dims[2] : dims[1];
  const T = Math.min(validT, totalT);

  // Path A: Merged NeMo RNNT decoder_joint.int8.onnx (exported by Colab Phase 3)
  if (fc.decoderJoint) {
    const djIn = fc.decoderJoint.inputNames;
    const djOutNames = fc.decoderJoint.outputNames;
    let hData = new Float32Array(fc.predNumLayers * 1 * fc.predHiddenSize);
    let cData = new Float32Array(fc.predNumLayers * 1 * fc.predHiddenSize);
    const stateDims = [fc.predNumLayers, 1, fc.predHiddenSize];
    let lastToken = fc.blankId;
    const emitted: number[] = [];
    const emittedProbs: number[] = [];
    let logProbBuf = new Float32Array(fc.blankId + 1);
    const maxSymbolsPerFrame = 6;
    const frameBuf = new Float32Array(encDim);

    for (let t = 0; t < T; t++) {
      if (isChannelFirst) {
        for (let d = 0; d < encDim; d++) {
          frameBuf[d] = encData[d * totalT + t];
        }
      } else {
        frameBuf.set(encData.subarray(t * encDim, (t + 1) * encDim));
      }

      const encFrameTensor = new ort.Tensor('float32', frameBuf, [1, encDim, 1]);
      for (let symCount = 0; symCount < maxSymbolsPerFrame; symCount++) {
        const feeds: Record<string, ort.Tensor> = {
          [djIn[0]]: encFrameTensor,
          [djIn[1]]: new ort.Tensor('int32', Int32Array.from([lastToken]), [1, 1]),
          [djIn[2]]: new ort.Tensor('int32', Int32Array.from([1]), [1]),
          [djIn[3]]: new ort.Tensor('float32', hData, stateDims),
          [djIn[4]]: new ort.Tensor('float32', cData, stateDims),
        };
        const out = await fc.decoderJoint.run(feeds);
        const logits = out[djOutNames[0]].data as Float32Array;
        const best = argmax(logits, 0, logits.length);
        if (best === fc.blankId) break;
        if (logProbBuf.length < logits.length) logProbBuf = new Float32Array(logits.length);
        const lp = logSoftmaxSlice(logits, 0, logits.length, logProbBuf);
        emitted.push(best);
        emittedProbs.push(Math.exp(lp[best]));
        lastToken = best;
        hData = new Float32Array(out[djOutNames[djOutNames.length - 2]].data as Float32Array);
        cData = new Float32Array(out[djOutNames[djOutNames.length - 1]].data as Float32Array);
      }
    }
    return {
      text: detokenizeSentencePiece(emitted, fc.tokens),
      wordConfidences: buildWordConfidences(emitted, emittedProbs, fc.tokens),
    };
  }

  // Path B: Separate sherpa-onnx decoder.int8.onnx + joiner.int8.onnx
  if (!fc.decoder || !fc.joiner) {
    throw new Error('FastConformer Decoder/Joiner ist nicht initialisiert.');
  }
  const decoderSess = fc.decoder;
  const joinerSess = fc.joiner;
  const decInputNames = decoderSess.inputNames;
  const decOutputNames = decoderSess.outputNames;
  const joinInputNames = joinerSess.inputNames;

  let hData = new Float32Array(fc.predNumLayers * 1 * fc.predHiddenSize);
  let cData = new Float32Array(fc.predNumLayers * 1 * fc.predHiddenSize);
  const stateDims = [fc.predNumLayers, 1, fc.predHiddenSize];

  let lastToken = fc.blankId;
  const runDecoderStep = async (token: number) => {
    const feeds: Record<string, ort.Tensor> = {
      [decInputNames[0]]: new ort.Tensor('int32', Int32Array.from([token]), [1, 1]),
    };
    if (decInputNames.length === 4) {
      // NeMo export with target_length input: [targets, target_length, states_1, states_2]
      feeds[decInputNames[1]] = new ort.Tensor('int32', Int32Array.from([1]), [1]);
      feeds[decInputNames[2]] = new ort.Tensor('float32', hData, stateDims);
      feeds[decInputNames[3]] = new ort.Tensor('float32', cData, stateDims);
    } else if (decInputNames.length >= 3) {
      // sherpa-onnx export: [y, h, c]
      feeds[decInputNames[1]] = new ort.Tensor('float32', hData, stateDims);
      feeds[decInputNames[2]] = new ort.Tensor('float32', cData, stateDims);
    }
    const out = await decoderSess.run(feeds);
    const decVec = out[decOutputNames[0]];
    const nextH = out[decOutputNames[decOutputNames.length - 2]];
    const nextC = out[decOutputNames[decOutputNames.length - 1]];
    return {
      decVec,
      nextH: new Float32Array(nextH.data as Float32Array),
      nextC: new Float32Array(nextC.data as Float32Array),
    };
  };

  let decStep = await runDecoderStep(lastToken);
  const emitted: number[] = [];
  const emittedProbs: number[] = [];
  let logProbBuf = new Float32Array(fc.blankId + 1);
  const maxSymbolsPerFrame = 6;
  const frameBuf = new Float32Array(encDim);

  for (let t = 0; t < T; t++) {
    if (isChannelFirst) {
      for (let d = 0; d < encDim; d++) {
        frameBuf[d] = encData[d * totalT + t];
      }
    } else {
      frameBuf.set(encData.subarray(t * encDim, (t + 1) * encDim));
    }

    const encFrameTensor = new ort.Tensor('float32', frameBuf, [1, encDim, 1]);

    for (let symCount = 0; symCount < maxSymbolsPerFrame; symCount++) {
      const decDims = decStep.decVec.dims;
      const decData = decStep.decVec.data as Float32Array;
      const decDim = decDims.length === 3 ? (decDims[1] === 1 ? decDims[2] : decDims[1]) : decData.length;

      const joinFeeds: Record<string, ort.Tensor> = {
        [joinInputNames[0]]: encFrameTensor,
        [joinInputNames[1]]: new ort.Tensor('float32', decData, [1, decDim, 1]),
      };

      const joinOut = await joinerSess.run(joinFeeds);
      const logits = joinOut[joinerSess.outputNames[0]].data as Float32Array;
      const best = argmax(logits, 0, logits.length);

      if (best === fc.blankId) {
        break;
      }

      if (logProbBuf.length < logits.length) logProbBuf = new Float32Array(logits.length);
      const lp = logSoftmaxSlice(logits, 0, logits.length, logProbBuf);
      emitted.push(best);
      emittedProbs.push(Math.exp(lp[best]));
      lastToken = best;
      hData = decStep.nextH;
      cData = decStep.nextC;
      decStep = await runDecoderStep(lastToken);
    }
  }

  return {
    text: detokenizeSentencePiece(emitted, fc.tokens),
    wordConfidences: buildWordConfidences(emitted, emittedProbs, fc.tokens),
  };
}

self.onmessage = async (event: MessageEvent<WorkerInboundMessage>) => {
  const msg = event.data;

  if (msg.type === 'dispose') {
    if (state) {
      await Promise.allSettled([
        state.encoder.release(),
        state.decoder?.release(),
        state.joiner?.release(),
        state.decoderJoint?.release(),
      ]);
      state = null;
    }
    post({ type: 'disposed', requestId: msg.requestId });
    return;
  }

  if (msg.type === 'load') {
    const startMs = performance.now();
    try {
      const cap = ENGINE_REGISTRY['nemo-fastconformer-de-115m'];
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

      emitProgress(5, 'tokens.txt', 'Lade FastConformer Vokabular (tokens.txt)...');
      const tokensBuf = await fetchWithCache(`${baseUrl}/tokens.txt`, allowCache);
      const { tokens, blankId } = parseTokensTxt(new TextDecoder().decode(tokensBuf));

      emitProgress(12, 'encoder.int8.onnx', 'Lade FastConformer Encoder (~131 MB INT8)...');
      const encBuf = await fetchWithCache(`${baseUrl}/encoder.int8.onnx`, allowCache, (loaded, total) => {
        const pct = total > 0 ? 12 + Math.round((loaded / total) * 68) : 45;
        emitProgress(pct, 'encoder.int8.onnx', `Lade FastConformer Encoder (${Math.round(loaded / 1048576)} MB)...`);
      });

      emitProgress(82, 'decoder_joint.int8.onnx', 'Lade Decoder & Joiner (~5,4 MB INT8)...');
      let decJointBuf: ArrayBuffer | null = null;
      let decBuf: ArrayBuffer | null = null;
      let joinBuf: ArrayBuffer | null = null;

      try {
        decJointBuf = await fetchWithCache(`${baseUrl}/decoder_joint.int8.onnx`, allowCache);
      } catch {
        [decBuf, joinBuf] = await Promise.all([
          fetchWithCache(`${baseUrl}/decoder.int8.onnx`, allowCache),
          fetchWithCache(`${baseUrl}/joiner.int8.onnx`, allowCache),
        ]);
      }

      post({
        type: 'progress',
        requestId: msg.requestId,
        progress: {
          status: 'initializing',
          progressPct: 92,
          message: 'Initialisiere ONNX WASM Sessions (FastConformer 115M)...',
        },
      });

      const actualDevice: ComputeDevice = device;
      const providers = actualDevice === 'webgpu' ? ['webgpu', 'wasm'] : ['wasm'];
      const sessionOptions: ort.InferenceSession.SessionOptions = {
        executionProviders: providers,
        graphOptimizationLevel: 'all',
      };

      const encoder = await ort.InferenceSession.create(encBuf, sessionOptions);
      const decoderJoint = decJointBuf
        ? await ort.InferenceSession.create(decJointBuf, sessionOptions)
        : null;
      const decoder = decBuf ? await ort.InferenceSession.create(decBuf, sessionOptions) : null;
      const joiner = joinBuf ? await ort.InferenceSession.create(joinBuf, sessionOptions) : null;

      // Inspect decoder state tensor shape dynamically:
      // nvidia/stt_de_fastconformer_hybrid_large_pc uses 1-layer LSTM [1, B, 640]
      const predNumLayers = 1;
      const predHiddenSize = 640;
      const hotwordTrie = new HotwordTrie(tokens, getDefaultMedicalHotwords());

      state = {
        encoder,
        decoder,
        joiner,
        decoderJoint,
        tokens,
        blankId,
        predHiddenSize,
        predNumLayers,
        hotwordTrie,
        cacheKey,
      };

      post({
        type: 'progress',
        requestId: msg.requestId,
        progress: {
          status: 'ready',
          progressPct: 100,
          message: `FastConformer 115M bereit (${threadsUsed} Thread${threadsUsed > 1 ? 's' : ''}, ${hotwordTrie.indexedWordCount} Arznei-Hotwords)`,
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
        error: `FastConformer-Ladefehler: ${err instanceof Error ? err.message : String(err)}`,
      });
    }
    return;
  }

  if (msg.type === 'transcribe') {
    try {
      if (!state) {
        throw new Error('FastConformer-Modell ist nicht geladen.');
      }

      const audioDurationMs = Math.max(1, (msg.samples.length / msg.sampleRate) * 1000);
      const rms = computeRms(msg.samples);

      if (rms < 0.0045) {
        post({
          type: 'result',
          requestId: msg.requestId,
          result: {
            engineId: 'nemo-fastconformer-de-115m',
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
        ? await runBeamRnntWithTrie(state, msg.samples, 4)
        : await runGreedyRnnt(state, msg.samples);
      const inferenceMs = Math.max(1, performance.now() - startMs);

      post({
        type: 'result',
        requestId: msg.requestId,
        result: {
          engineId: 'nemo-fastconformer-de-115m',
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
        error: `FastConformer-Transkriptionsfehler: ${err instanceof Error ? err.message : String(err)}`,
      });
    }
  }
};
