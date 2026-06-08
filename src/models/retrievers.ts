/** The four retrievers over the synthetic monorepo. */

import type { Corpus, QuerySet } from "../data/generate.js";
import type { RetrieverName } from "../types.js";

const K1 = 1.4;
const B = 0.75;
const TOPN = 60;
const RRF_K = 60;

export class SearchEngine {
  private idf: Float64Array;
  private avgLen: number;
  private chunkLen: Int32Array;

  constructor(private corpus: Corpus) {
    const { vocab, nChunks, df, tokOffsets } = corpus;
    this.idf = new Float64Array(vocab);
    for (let t = 0; t < vocab; t++) {
      this.idf[t] = Math.log((nChunks - df[t]! + 0.5) / (df[t]! + 0.5) + 1.0);
    }
    this.chunkLen = new Int32Array(nChunks);
    for (let c = 0; c < nChunks; c++) this.chunkLen[c] = tokOffsets[c + 1]! - tokOffsets[c]!;
    let total = 0;
    for (let c = 0; c < nChunks; c++) total += this.chunkLen[c]!;
    this.avgLen = total / nChunks;
  }

  /** BM25 score over the chunks that contain any query term. */
  private bm25(terms: Int32Array, scores: Float64Array, touched: number[]): void {
    const { termOffsets, postChunk, tokOffsets, tokens } = this.corpus;
    for (const term of terms) {
      const idf = this.idf[term]!;
      for (let i = termOffsets[term]!; i < termOffsets[term + 1]!; i++) {
        const c = postChunk[i]!;
        // term frequency of `term` in chunk c
        let tf = 0;
        for (let j = tokOffsets[c]!; j < tokOffsets[c + 1]!; j++) if (tokens[j] === term) tf++;
        const denom = tf + K1 * (1 - B + (B * this.chunkLen[c]!) / this.avgLen);
        const add = (idf * (tf * (K1 + 1))) / denom;
        if (scores[c] === 0) touched.push(c);
        scores[c]! += add;
      }
    }
  }

  private dense(qEmb: Float32Array, qBase: number, scores: Float64Array): void {
    const { emb, dim, nChunks } = this.corpus;
    for (let c = 0; c < nChunks; c++) {
      let dot = 0;
      const cb = c * dim;
      for (let d = 0; d < dim; d++) dot += emb[cb + d]! * qEmb[qBase + d]!;
      scores[c] = dot;
    }
  }

  private topDocs(scores: Float64Array, candidates: number[] | null, n: number): number[] {
    if (candidates) {
      candidates.sort((a, b) => scores[b]! - scores[a]!);
      return candidates.slice(0, n);
    }
    // dense path: bounded selection over the full score array, no full sort.
    return topKIndices(scores, n);
  }

  rank(name: RetrieverName, q: QuerySet, qi: number): number[] {
    const terms = q.qTokens.subarray(q.qOffsets[qi]!, q.qOffsets[qi + 1]!);
    const n = this.corpus.nChunks;

    if (name === "tfidf") {
      const scores = new Float64Array(n);
      const touched: number[] = [];
      this.bm25(terms, scores, touched);
      return this.topDocs(scores, touched, TOPN);
    }
    if (name === "dense") {
      const scores = new Float64Array(n);
      this.dense(q.qEmb, qi * this.corpus.dim, scores);
      return this.topDocs(scores, null, TOPN);
    }

    // both legs for hybrid variants
    const lex = new Float64Array(n);
    const touched: number[] = [];
    this.bm25(terms, lex, touched);
    const lexRank = this.topDocs(lex, touched.slice(), TOPN);
    const den = new Float64Array(n);
    this.dense(q.qEmb, qi * this.corpus.dim, den);
    const denRank = this.topDocs(den, null, TOPN);

    const fused = rrf(lexRank, denRank, TOPN);
    if (name === "hybrid") return fused;

    // hybrid_symbol: an explicit exact-identifier lookup. Chunks that literally
    // contain the decisive symbol are injected at the head of the candidate set
    // (this is what a symbol-aware code search does), then the fused ranking
    // fills the tail. This guarantees recall of the exact function.
    const sym = q.symbol[qi]!;
    const { termOffsets, postChunk } = this.corpus;
    const head: number[] = [];
    const seen = new Set<number>();
    for (let i = termOffsets[sym]!; i < termOffsets[sym + 1]!; i++) {
      const c = postChunk[i]!;
      if (!seen.has(c)) {
        seen.add(c);
        head.push(c);
      }
    }
    // rank the exact-symbol matches by dense similarity (tie-break among them)
    head.sort((a, b) => den[b]! - den[a]!);
    const tail = fused.filter((c) => !seen.has(c));
    return [...head, ...tail].slice(0, TOPN);
  }
}

/** Top-k indices of a score array via a size-k min-heap. O(n log k), no full sort. */
function topKIndices(scores: Float64Array, k: number): number[] {
  const n = scores.length;
  const heapIdx = new Int32Array(k);
  const heapVal = new Float64Array(k);
  let size = 0;
  const swap = (i: number, j: number): void => {
    const ti = heapIdx[i]!;
    heapIdx[i] = heapIdx[j]!;
    heapIdx[j] = ti;
    const tv = heapVal[i]!;
    heapVal[i] = heapVal[j]!;
    heapVal[j] = tv;
  };
  for (let c = 0; c < n; c++) {
    const v = scores[c]!;
    if (size < k) {
      heapIdx[size] = c;
      heapVal[size] = v;
      let i = size++;
      while (i > 0) {
        const p = (i - 1) >> 1;
        if (heapVal[p]! <= heapVal[i]!) break;
        swap(i, p);
        i = p;
      }
    } else if (v > heapVal[0]!) {
      heapIdx[0] = c;
      heapVal[0] = v;
      let i = 0;
      for (;;) {
        const l = 2 * i + 1;
        const r = l + 1;
        let s = i;
        if (l < k && heapVal[l]! < heapVal[s]!) s = l;
        if (r < k && heapVal[r]! < heapVal[s]!) s = r;
        if (s === i) break;
        swap(i, s);
        i = s;
      }
    }
  }
  const out = Array.from(heapIdx.subarray(0, size));
  out.sort((a, b) => scores[b]! - scores[a]!);
  return out;
}

function rrf(a: number[], b: number[], topn: number): number[] {
  const score = new Map<number, number>();
  a.forEach((d, r) => score.set(d, (score.get(d) ?? 0) + 1 / (RRF_K + r + 1)));
  b.forEach((d, r) => score.set(d, (score.get(d) ?? 0) + 1 / (RRF_K + r + 1)));
  return [...score.keys()].sort((x, y) => score.get(y)! - score.get(x)!).slice(0, topn);
}
