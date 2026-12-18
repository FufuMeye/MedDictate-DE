import { describe, expect, it } from 'vitest';
import {
  buildTokenLookup,
  encodeSentencePieceGreedy,
  getDefaultMedicalHotwords,
  HotwordTrie,
  logSoftmaxSlice,
  topKIndices,
} from '../engines/hotwordTrie';

describe('BPE Token-Trie Hotword Biasing', () => {
  const mockTokens = [
    '<unk>',
    '▁Api',
    'x',
    'c',
    'aban',
    '▁Me',
    'inung',
    'toprolol',
    'succinat',
    '▁Cef',
    'otaxim',
    'uroxim',
    '<blk>',
  ];

  it('loads all German INN medical hotwords from IMPP Arzneistoffliste V2.0', () => {
    const words = getDefaultMedicalHotwords();
    expect(words.length).toBeGreaterThan(600);
    expect(words).toContain('Apixaban');
    expect(words).toContain('Metoprolol');
    expect(words).toContain('Candesartan');
  });

  it('encodes SentencePiece subwords greedily and boosts completed hotwords', () => {
    const { tokenToId, maxPieceLen } = buildTokenLookup(mockTokens);
    const ids = encodeSentencePieceGreedy('Apixaban', tokenToId, maxPieceLen);
    expect(ids).toEqual([1, 2, 4]); // ▁Api, x, aban

    const trie = new HotwordTrie(mockTokens, ['Apixaban'], {
      stepBoost: 0.85,
      terminalBoost: 0.5,
      maxWordBoost: 3.4,
    });
    expect(trie.indexedWordCount).toBe(1);

    let node = trie.root;
    let accum = 0;
    let totalDelta = 0;

    // Step 1: ▁Api
    const s1 = trie.step(node, accum, 1);
    totalDelta += s1.scoreDelta;
    node = s1.nextNode;
    accum = s1.nextAccumulatedBoost;
    expect(s1.scoreDelta).toBeCloseTo(0.85, 5);
    expect(accum).toBeCloseTo(0.85, 5);

    // Step 2: x
    const s2 = trie.step(node, accum, 2);
    totalDelta += s2.scoreDelta;
    node = s2.nextNode;
    accum = s2.nextAccumulatedBoost;
    expect(s2.scoreDelta).toBeCloseTo(0.85, 5);

    // Step 3: aban -> terminal completion!
    const s3 = trie.step(node, accum, 4);
    totalDelta += s3.scoreDelta;
    expect(s3.matchedWord).toBe('Apixaban');
    expect(s3.nextAccumulatedBoost).toBe(0);
    expect(totalDelta).toBeCloseTo(0.85 * 3 + 0.5, 5);
  });

  it('refunds partial prefix boost to exactly 0 on non-drug words (zero false bias)', () => {
    const trie = new HotwordTrie(mockTokens, ['Metoprolol', 'Metoprololsuccinat'], {
      stepBoost: 0.85,
      terminalBoost: 0.5,
    });

    // Enter prefix "▁Me"
    const s1 = trie.step(trie.root, 0, 5);
    expect(s1.scoreDelta).toBeCloseTo(0.85, 5);

    // Exit with "inung" ("Meinung" is NOT a drug) -> full refund!
    const s2 = trie.step(s1.nextNode, s1.nextAccumulatedBoost, 6);
    expect(s1.scoreDelta + s2.scoreDelta).toBeCloseTo(0, 6);
    expect(s2.nextNode).toBe(trie.root);
    expect(s2.nextAccumulatedBoost).toBe(0);
  });

  it('keeps LASA drug pairs symmetric so acoustic probability decides', () => {
    const trie = new HotwordTrie(mockTokens, ['Cefotaxim', 'Cefuroxim'], {
      stepBoost: 0.85,
      terminalBoost: 0.5,
    });

    const a1 = trie.step(trie.root, 0, 9); // ▁Cef
    const a2 = trie.step(a1.nextNode, a1.nextAccumulatedBoost, 10); // otaxim

    const b1 = trie.step(trie.root, 0, 9); // ▁Cef
    const b2 = trie.step(b1.nextNode, b1.nextAccumulatedBoost, 11); // uroxim

    expect(a1.scoreDelta + a2.scoreDelta).toBeCloseTo(b1.scoreDelta + b2.scoreDelta, 6);
    expect(a2.matchedWord).toBe('Cefotaxim');
    expect(b2.matchedWord).toBe('Cefuroxim');
  });

  it('computes numerically stable logSoftmax and topK excluding blank', () => {
    const logits = new Float32Array([1.0, 4.0, 2.0, 5.0]);
    const lp = logSoftmaxSlice(logits, 0, 4);
    const sumP = Array.from(lp).reduce((acc, v) => acc + Math.exp(v), 0);
    expect(sumP).toBeCloseTo(1.0, 5);

    const top = topKIndices(lp, 4, 2, 3); // exclude index 3
    expect(top).toEqual([1, 2]);
  });
});
