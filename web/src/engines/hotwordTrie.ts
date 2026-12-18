import drugData from '../../../ml/lexicon/arzneistoffe_de_v2.json';

/**
 * Decoding-time BPE Token-Trie for Contextual Hotword Biasing (Context Graph).
 *
 * Implements the credit-and-refund prefix-tree algorithm (k2 / sherpa-onnx / NVIDIA GPU-PB):
 * - Encodes all German INN drug names (and optional clinic custom terms) into each model's
 *   exact SentencePiece BPE token ID sequence at model load time (< 2 ms, 0 MB extra ONNX RAM).
 * - During Modified Beam Search (Beam=4), grants a conservative log-probability boost along
 *   matching BPE prefix transitions and refunds any uncompleted partial boost immediately if a
 *   hypothesis exits the Trie without finishing a drug name.
 *
 * Clinical LASA safety invariant:
 * - Short words (< 5 chars) are excluded to avoid biasing ordinary German function words.
 * - Per-step boost is intentionally bounded (default +0.85 log-prob per subword, +0.50 terminal)
 *   so it rescues close acoustic misses (e.g. "Apicaban" -> "Apixaban") without ever overpowering
 *   clear acoustic evidence or forcing LASA swaps (e.g. "Cefotaxim" <-> "Cefuroxim").
 */

export interface HotwordTrieNode {
  id: number;
  depth: number;
  children: Map<number, HotwordTrieNode>;
  isTerminal: boolean;
  word?: string;
}

export interface HotwordStepResult {
  nextNode: HotwordTrieNode;
  scoreDelta: number;
  nextAccumulatedBoost: number;
  matchedWord?: string;
}

export interface HotwordTrieConfig {
  /** Log-probability boost per matched BPE token inside a hotword (default: 0.85) */
  stepBoost?: number;
  /** Extra log-probability bonus upon completing a full hotword (default: 0.50) */
  terminalBoost?: number;
  /** Minimum character length of a hotword to index (default: 5) */
  minWordLength?: number;
  /** Maximum total boost allowed for a single hotword (default: 3.4) */
  maxWordBoost?: number;
}

const DEFAULT_CONFIG: Required<HotwordTrieConfig> = {
  stepBoost: 0.65,
  terminalBoost: 0.4,
  minWordLength: 5,
  maxWordBoost: 2.6,
};

/**
 * Returns the built-in German clinical hotword list (651 INN drugs + 24 vaccines
 * extracted from IMPP Arzneistoffliste V2.0).
 */
export function getDefaultMedicalHotwords(): string[] {
  const words = new Set<string>();
  const data = drugData as {
    primary_substances?: string[];
    additional_representatives?: string[];
    combinations?: string[];
    vaccines?: string[];
  };
  const rawList: string[] = [
    ...(data.primary_substances ?? []),
    ...(data.additional_representatives ?? []),
    ...(data.combinations ?? []),
    ...(data.vaccines ?? []),
    'Metoprololsuccinat',
    'Metoprololtartrat',
    'ASS',
    'Marcumar',
    'Eliquis',
    'Xarelto',
    'Lixiana',
    'Entresto',
    'Jardiance',
    'Forxiga',
    'NSTEMI',
    'STEMI',
    'HFrEF',
    'HFpEF',
    'NT-proBNP',
    'HbA1c',
    'COPD',
    'pAVK',
    'TAVI',
    'ERCP',
    'MRCP',
    'MRSA',
    'ESBL',
    'ECMO',
    'CPAP',
    'NYHA',
    'NSCLC',
    'SCLC',
    'DOAK',
    'NOAK',
  ];

  for (const entry of rawList) {
    const clean = entry.trim();
    if (!clean) continue;
    // Split combination drugs ("Amoxicillin/Clavulansäure") into individual biasable tokens
    for (const part of clean.split(/[+/()]+/)) {
      for (const word of part.trim().split(/\s+/)) {
        const token = word.trim().replace(/^[-–]+|[-–]+$/g, '');
        if (token.length >= 5 && /^[A-Za-zÄÖÜäöüß0-9-]+$/.test(token)) {
          words.add(token);
        }
      }
    }
  }
  return Array.from(words);
}

/**
 * Deterministic greedy longest-match SentencePiece BPE encoder against a model's token list.
 */
export function buildTokenLookup(tokens: string[]): {
  tokenToId: Map<string, number>;
  maxPieceLen: number;
} {
  const tokenToId = new Map<string, number>();
  let maxPieceLen = 1;
  for (let i = 0; i < tokens.length; i++) {
    const sym = tokens[i];
    if (!sym || sym.startsWith('<')) continue;
    if (!tokenToId.has(sym)) {
      tokenToId.set(sym, i);
      if (sym.length > maxPieceLen) {
        maxPieceLen = sym.length;
      }
    }
  }
  return { tokenToId, maxPieceLen };
}

export function encodeSentencePieceGreedy(
  word: string,
  tokenToId: Map<string, number>,
  maxPieceLen: number
): number[] | null {
  const text = `▁${word.trim()}`;
  const ids: number[] = [];
  let pos = 0;
  while (pos < text.length) {
    let matchedId = -1;
    let matchedLen = 0;
    const upper = Math.min(text.length, pos + maxPieceLen);
    for (let end = upper; end > pos; end--) {
      const sub = text.slice(pos, end);
      const id = tokenToId.get(sub);
      if (id !== undefined) {
        matchedId = id;
        matchedLen = end - pos;
        break;
      }
    }
    if (matchedId === -1) {
      return null;
    }
    ids.push(matchedId);
    pos += matchedLen;
  }
  return ids.length > 0 ? ids : null;
}

export class HotwordTrie {
  public readonly root: HotwordTrieNode;
  public readonly stepBoost: number;
  public readonly terminalBoost: number;
  public readonly maxWordBoost: number;
  public readonly indexedWordCount: number;
  public readonly nodeCount: number;

  constructor(tokens: string[], words: string[], config: HotwordTrieConfig = {}) {
    const cfg = { ...DEFAULT_CONFIG, ...config };
    this.stepBoost = cfg.stepBoost;
    this.terminalBoost = cfg.terminalBoost;
    this.maxWordBoost = cfg.maxWordBoost;

    let nextId = 0;
    this.root = {
      id: nextId++,
      depth: 0,
      children: new Map(),
      isTerminal: false,
    };

    const { tokenToId, maxPieceLen } = buildTokenLookup(tokens);
    let indexed = 0;

    for (const rawWord of words) {
      const clean = rawWord.trim();
      if (clean.length < cfg.minWordLength) continue;

      const variants = [clean];
      const lower = clean.toLowerCase();
      if (lower !== clean) {
        variants.push(lower);
      }

      let addedAnyVariant = false;
      for (const variant of variants) {
        const ids = encodeSentencePieceGreedy(variant, tokenToId, maxPieceLen);
        if (!ids || ids.length === 0) continue;
        // Skip single-token words that are very short (< 6 chars) to prevent spurious hits
        if (ids.length === 1 && variant.length < 6) continue;

        let cur = this.root;
        for (let i = 0; i < ids.length; i++) {
          const tid = ids[i];
          let child = cur.children.get(tid);
          if (!child) {
            child = {
              id: nextId++,
              depth: i + 1,
              children: new Map(),
              isTerminal: false,
            };
            cur.children.set(tid, child);
          }
          cur = child;
        }
        cur.isTerminal = true;
        cur.word = clean;
        addedAnyVariant = true;
      }

      if (addedAnyVariant) {
        indexed += 1;
      }
    }

    this.indexedWordCount = indexed;
    this.nodeCount = nextId;
  }

  /**
   * Advances the Trie state on emitting `tokenId` and returns the exact credit-and-refund
   * log-probability delta.
   */
  public step(
    currentNode: HotwordTrieNode,
    accumulatedBoost: number,
    tokenId: number
  ): HotwordStepResult {
    const directChild = currentNode.children.get(tokenId);
    if (directChild) {
      const remainingCap = Math.max(0, this.maxWordBoost - accumulatedBoost);
      const grantedStep = Math.min(this.stepBoost, remainingCap);
      const nextAccum = accumulatedBoost + grantedStep;

      if (directChild.isTerminal) {
        const terminalCap = Math.max(0, this.maxWordBoost - nextAccum);
        const grantedTerminal = Math.min(this.terminalBoost, terminalCap);
        // Lock in full word bonus (no future refund). If longer compounds continue
        // (e.g. Metoprolol -> Metoprololsuccinat), stay on node with accumulatedBoost = 0.
        const stayNode = directChild.children.size > 0 ? directChild : this.root;
        return {
          nextNode: stayNode,
          scoreDelta: grantedStep + grantedTerminal,
          nextAccumulatedBoost: 0,
          matchedWord: directChild.word,
        };
      }

      return {
        nextNode: directChild,
        scoreDelta: grantedStep,
        nextAccumulatedBoost: nextAccum,
      };
    }

    // Did not continue current Trie path -> refund any uncompleted partial bonus
    const refund = -accumulatedBoost;

    // Check if this token starts a brand new hotword from root
    if (currentNode !== this.root) {
      const rootChild = this.root.children.get(tokenId);
      if (rootChild) {
        const grantedStep = Math.min(this.stepBoost, this.maxWordBoost);
        if (rootChild.isTerminal) {
          const grantedTerminal = Math.min(
            this.terminalBoost,
            Math.max(0, this.maxWordBoost - grantedStep)
          );
          const stayNode = rootChild.children.size > 0 ? rootChild : this.root;
          return {
            nextNode: stayNode,
            scoreDelta: refund + grantedStep + grantedTerminal,
            nextAccumulatedBoost: 0,
            matchedWord: rootChild.word,
          };
        }
        return {
          nextNode: rootChild,
          scoreDelta: refund + grantedStep,
          nextAccumulatedBoost: grantedStep,
        };
      }
    }

    return {
      nextNode: this.root,
      scoreDelta: refund,
      nextAccumulatedBoost: 0,
    };
  }

  /**
   * Returns candidate token IDs that continue the active Trie node (useful to ensure
   * acoustically plausible hotword tokens are never dropped during top-K beam pruning).
   */
  public getActiveContinuations(node: HotwordTrieNode): IterableIterator<number> {
    return node.children.keys();
  }
}

/**
 * Numerically stable log-softmax over a slice `logits[offset .. offset + count - 1]`.
 */
export function logSoftmaxSlice(
  logits: Float32Array,
  offset: number,
  count: number,
  out?: Float32Array
): Float32Array {
  const dst = out && out.length >= count ? out : new Float32Array(count);
  let maxVal = -Infinity;
  for (let i = 0; i < count; i++) {
    const v = logits[offset + i];
    if (v > maxVal) maxVal = v;
  }
  let sumExp = 0;
  for (let i = 0; i < count; i++) {
    sumExp += Math.exp(logits[offset + i] - maxVal);
  }
  const logZ = maxVal + Math.log(sumExp);
  for (let i = 0; i < count; i++) {
    dst[i] = logits[offset + i] - logZ;
  }
  return dst;
}

/**
 * Returns the top-K indices (excluding `excludeId`) from `logProbs[0..count-1]`.
 */
export function topKIndices(
  logProbs: Float32Array,
  count: number,
  k: number,
  excludeId: number
): number[] {
  const topIds: number[] = [];
  const topVals: number[] = [];

  for (let i = 0; i < count; i++) {
    if (i === excludeId) continue;
    const v = logProbs[i];
    if (topIds.length < k) {
      topIds.push(i);
      topVals.push(v);
      // Bubble up so smallest stays at end
      let pos = topIds.length - 1;
      while (pos > 0 && topVals[pos] > topVals[pos - 1]) {
        const tmpV = topVals[pos - 1];
        topVals[pos - 1] = topVals[pos];
        topVals[pos] = tmpV;
        const tmpI = topIds[pos - 1];
        topIds[pos - 1] = topIds[pos];
        topIds[pos] = tmpI;
        pos--;
      }
    } else if (v > topVals[k - 1]) {
      topIds[k - 1] = i;
      topVals[k - 1] = v;
      let pos = k - 1;
      while (pos > 0 && topVals[pos] > topVals[pos - 1]) {
        const tmpV = topVals[pos - 1];
        topVals[pos - 1] = topVals[pos];
        topVals[pos] = tmpV;
        const tmpI = topIds[pos - 1];
        topIds[pos - 1] = topIds[pos];
        topIds[pos] = tmpI;
        pos--;
      }
    }
  }
  return topIds;
}

/**
 * Gentle peak normalization for quiet clinical microphones (never amplifies pure silence).
 */
export function normalizeSpeechPeak(samples: Float32Array): Float32Array {
  let peak = 0;
  for (let i = 0; i < samples.length; i++) {
    const a = Math.abs(samples[i]);
    if (a > peak) peak = a;
  }
  if (peak <= 0.03 || peak >= 0.55) {
    return samples;
  }
  const gain = Math.min(3.5, 0.7 / peak);
  const out = new Float32Array(samples.length);
  for (let i = 0; i < samples.length; i++) {
    out[i] = Math.max(-1, Math.min(1, samples[i] * gain));
  }
  return out;
}

/**
 * Aggregates per-token posterior probabilities into per-word acoustic confidence scores
 * (minimum subword confidence per SentencePiece word).
 */
export function buildWordConfidences(
  ids: number[],
  tokenProbs: number[],
  vocab: string[]
): Array<{ word: string; confidence: number }> {
  const words: Array<{ word: string; confidence: number }> = [];
  let curWord = '';
  let curMinProb = 1;

  const flush = () => {
    const cleaned = curWord.replace(/^[^\p{L}\p{N}]+|[^\p{L}\p{N}]+$/gu, '').trim();
    if (cleaned) {
      words.push({
        word: cleaned,
        confidence: Number(Math.max(0, Math.min(1, curMinProb)).toFixed(3)),
      });
    }
    curWord = '';
    curMinProb = 1;
  };

  for (let i = 0; i < ids.length; i++) {
    const sym = vocab[ids[i]];
    if (!sym || sym.startsWith('<')) continue;
    const p = tokenProbs[i] ?? 1;
    if (sym.startsWith('▁')) {
      flush();
      curWord = sym.slice(1);
      curMinProb = p;
    } else {
      curWord += sym;
      if (p < curMinProb) curMinProb = p;
    }
  }
  flush();
  return words;
}
