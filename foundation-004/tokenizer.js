// Language Foundation 004 — Byte Pair Encoding (BPE) tokenizer.
// Learns subword merges from the user's own text. No pretrained vocabulary.
(function (global) {
  'use strict';
  const SPECIALS = ['<pad>', '<unk>', '<bos>', '<eos>'];

  function splitChunks(text) {
    // Keep whitespace as its own chunks so decode(encode(text)) round-trips.
    return text.match(/\s+|\S+/g) || [];
  }

  class BPETokenizer {
    constructor() {
      this.vocab = SPECIALS.slice();      // id -> token string
      this.tokenToId = new Map(this.vocab.map((t, i) => [t, i]));
      this.merges = [];                    // [[a,b], ...] in learned order
      this.mergeRank = new Map();
    }
    get vocabSize() { return this.vocab.length; }

    train(text, targetVocabSize) {
      targetVocabSize = Math.max(16, targetVocabSize || 512);
      // Cap the sample used for merge learning so phones stay responsive.
      const sample = text.length > 300000 ? text.slice(0, 300000) : text;
      const wordFreq = new Map();
      const chars = new Set();
      for (const chunk of splitChunks(sample)) {
        wordFreq.set(chunk, (wordFreq.get(chunk) || 0) + 1);
        for (const ch of chunk) chars.add(ch);
      }
      this.vocab = SPECIALS.concat(Array.from(chars).sort());
      this.merges = [];
      // Each distinct chunk starts as a list of single characters.
      let words = Array.from(wordFreq.entries()).map(([w, f]) => ({ symbols: Array.from(w), freq: f }));
      while (this.vocab.length < targetVocabSize) {
        const pairCounts = new Map();
        for (const { symbols, freq } of words) {
          for (let i = 0; i + 1 < symbols.length; i++) {
            const key = symbols[i] + '\u0001' + symbols[i + 1];
            pairCounts.set(key, (pairCounts.get(key) || 0) + freq);
          }
        }
        let best = null, bestCount = 1; // a merge must occur at least twice
        for (const [key, count] of pairCounts) {
          if (count > bestCount) { bestCount = count; best = key; }
        }
        if (!best) break;
        const [a, b] = best.split('\u0001');
        const merged = a + b;
        this.merges.push([a, b]);
        this.vocab.push(merged);
        for (const word of words) {
          const out = [];
          for (let i = 0; i < word.symbols.length; i++) {
            if (i + 1 < word.symbols.length && word.symbols[i] === a && word.symbols[i + 1] === b) {
              out.push(merged); i++;
            } else out.push(word.symbols[i]);
          }
          word.symbols = out;
        }
      }
      this._rebuildIndex();
      return { vocabSize: this.vocabSize, merges: this.merges.length };
    }

    _rebuildIndex() {
      this.tokenToId = new Map(this.vocab.map((t, i) => [t, i]));
      this.mergeRank = new Map(this.merges.map(([a, b], i) => [a + '\u0001' + b, i]));
    }

    encodeChunk(chunk) {
      let symbols = Array.from(chunk);
      while (symbols.length > 1) {
        let bestRank = Infinity, bestIndex = -1;
        for (let i = 0; i + 1 < symbols.length; i++) {
          const rank = this.mergeRank.get(symbols[i] + '\u0001' + symbols[i + 1]);
          if (rank !== undefined && rank < bestRank) { bestRank = rank; bestIndex = i; }
        }
        if (bestIndex < 0) break;
        symbols.splice(bestIndex, 2, symbols[bestIndex] + symbols[bestIndex + 1]);
      }
      return symbols.map(s => this.tokenToId.has(s) ? this.tokenToId.get(s) : 1); // <unk>
    }

    encode(text, addBosEos) {
      const ids = [];
      if (addBosEos) ids.push(2);
      for (const chunk of splitChunks(text)) ids.push.apply(ids, this.encodeChunk(chunk));
      if (addBosEos) ids.push(3);
      return ids;
    }

    decode(ids) {
      return ids.map(id => (id >= 0 && id < this.vocab.length && id > 3) ? this.vocab[id] : '').join('');
    }

    toJSON() {
      return { type: 'bpe', version: 1, vocab: this.vocab, merges: this.merges };
    }
    static fromJSON(data) {
      const t = new BPETokenizer();
      t.vocab = data.vocab.slice();
      t.merges = data.merges.map(m => [m[0], m[1]]);
      t._rebuildIndex();
      return t;
    }
  }

  global.BPETokenizer = BPETokenizer;
  if (typeof module !== 'undefined' && module.exports) module.exports = { BPETokenizer };
})(typeof window !== 'undefined' ? window : globalThis);
