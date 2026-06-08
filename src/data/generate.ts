/**
 * Deterministic generator for a synthetic monorepo of code chunks.
 *
 * Relevance is decided by a *rare identifier* (the function name). Each query
 * carries a few prose tokens describing what the developer wants plus the one
 * decisive symbol token. That asymmetry is the point of the bench:
 *
 *  - TF-IDF upweights the rare symbol via inverse document frequency and finds
 *    the gold chunk sharply.
 *  - Mean-pooled dense embeddings average the symbol against eleven common prose
 *    tokens, washing the decisive signal out, so dense gets the topic right but
 *    the exact function wrong.
 *
 * This is the mirror image of multilingual prose retrieval, where dense wins.
 */

import { Mulberry32 } from "../util/rng.js";

export interface Corpus {
  nChunks: number;
  vocab: number;
  /** CSR by chunk: token ids, with offsets per chunk */
  tokOffsets: Int32Array;
  tokens: Int32Array;
  /** inverted index CSR by term: chunk ids sorted by term */
  termOffsets: Int32Array;
  postChunk: Int32Array;
  /** chunk embeddings, row-major [nChunks * dim], L2-normalised */
  emb: Float32Array;
  dim: number;
  /** document frequency per term */
  df: Int32Array;
}

export interface QuerySet {
  nQueries: number;
  /** CSR by query: token ids */
  qOffsets: Int32Array;
  qTokens: Int32Array;
  /** the decisive symbol term id per query */
  symbol: Int32Array;
  /** query embeddings [nQueries * dim] */
  qEmb: Float32Array;
  goldChunk: Int32Array;
}

/** prose tokens occupy [0, proseVocab); symbols occupy [proseVocab, vocab). */
export function generate(spec: {
  nChunks: number;
  nPackages: number;
  proseVocab: number;
  symbolVocab: number;
  dim: number;
  tokensPerChunk: number;
  nQueries: number;
  embNoise: number;
  seed: number;
}): { corpus: Corpus; queries: QuerySet } {
  const rng = new Mulberry32(spec.seed);
  const { nChunks, dim, tokensPerChunk: tpc } = spec;
  const vocab = spec.proseVocab + spec.symbolVocab;

  // each package owns a salient prose-token set; each chunk owns one symbol.
  const salientPer = 40;
  const pkgSalient = new Int32Array(spec.nPackages * salientPer);
  for (let i = 0; i < pkgSalient.length; i++) {
    pkgSalient[i] = rng.int(spec.proseVocab);
  }
  const chunkPkg = new Int32Array(nChunks);
  const chunkSymbol = new Int32Array(nChunks);
  for (let c = 0; c < nChunks; c++) {
    chunkPkg[c] = rng.int(spec.nPackages);
    chunkSymbol[c] = spec.proseVocab + rng.int(spec.symbolVocab);
  }

  // token embeddings: each token has a fixed random vector; chunk emb = mean.
  const tokenVec = new Float32Array(vocab * dim);
  for (let i = 0; i < tokenVec.length; i++) tokenVec[i] = rng.gauss();

  // build chunk token lists (CSR) + accumulate embeddings.
  const nnz = nChunks * tpc;
  const tokens = new Int32Array(nnz);
  const tokOffsets = new Int32Array(nChunks + 1);
  const emb = new Float32Array(nChunks * dim);
  const df = new Int32Array(vocab);
  let p = 0;
  for (let c = 0; c < nChunks; c++) {
    tokOffsets[c] = p;
    const pkg = chunkPkg[c]!;
    const sym = chunkSymbol[c]!;
    const base = c * dim;
    for (let t = 0; t < tpc; t++) {
      let tok: number;
      if (t === 0) {
        tok = sym; // the decisive rare identifier, once per chunk
      } else if (rng.next() < 0.8) {
        tok = pkgSalient[pkg * salientPer + rng.int(salientPer)]!;
      } else {
        tok = rng.int(spec.proseVocab); // background prose
      }
      tokens[p++] = tok;
      const tb = tok * dim;
      for (let d = 0; d < dim; d++) emb[base + d]! += tokenVec[tb + d]!;
    }
    // noise + normalise
    let norm = 0;
    for (let d = 0; d < dim; d++) {
      emb[base + d]! += spec.embNoise * rng.gauss();
      norm += emb[base + d]! * emb[base + d]!;
    }
    norm = Math.sqrt(norm) || 1;
    for (let d = 0; d < dim; d++) emb[base + d]! /= norm;
  }
  tokOffsets[nChunks] = p;

  // document frequency (unique terms per chunk)
  for (let c = 0; c < nChunks; c++) {
    const seen = new Set<number>();
    for (let i = tokOffsets[c]!; i < tokOffsets[c + 1]!; i++) seen.add(tokens[i]!);
    for (const term of seen) df[term]!++;
  }

  // inverted index CSR by term (counting sort over the unique (term,chunk) pairs)
  const termOffsets = new Int32Array(vocab + 1);
  for (let term = 0; term < vocab; term++) termOffsets[term + 1] = termOffsets[term]! + df[term]!;
  const postChunk = new Int32Array(termOffsets[vocab]!);
  const cursor = termOffsets.slice(0, vocab);
  for (let c = 0; c < nChunks; c++) {
    const seen = new Set<number>();
    for (let i = tokOffsets[c]!; i < tokOffsets[c + 1]!; i++) {
      const term = tokens[i]!;
      if (!seen.has(term)) {
        seen.add(term);
        postChunk[cursor[term]!++] = c;
      }
    }
  }

  const corpus: Corpus = { nChunks, vocab, tokOffsets, tokens, termOffsets, postChunk, emb, dim, df };

  // queries: pick a gold chunk, build a prose+symbol query.
  const nq = spec.nQueries;
  const qOffsets = new Int32Array(nq + 1);
  const qtokPer = 5;
  const qTokens = new Int32Array(nq * qtokPer);
  const symbol = new Int32Array(nq);
  const goldChunk = new Int32Array(nq);
  const qEmb = new Float32Array(nq * dim);
  let qp = 0;
  for (let q = 0; q < nq; q++) {
    qOffsets[q] = qp;
    const gold = rng.int(nChunks);
    goldChunk[q] = gold;
    const pkg = chunkPkg[gold]!;
    const sym = chunkSymbol[gold]!;
    symbol[q] = sym;
    const base = q * dim;
    for (let t = 0; t < qtokPer; t++) {
      const tok = t === 0 ? sym : pkgSalient[pkg * salientPer + rng.int(salientPer)]!;
      qTokens[qp++] = tok;
      const tb = tok * dim;
      for (let d = 0; d < dim; d++) qEmb[base + d]! += tokenVec[tb + d]!;
    }
    let norm = 0;
    for (let d = 0; d < dim; d++) norm += qEmb[base + d]! * qEmb[base + d]!;
    norm = Math.sqrt(norm) || 1;
    for (let d = 0; d < dim; d++) qEmb[base + d]! /= norm;
  }
  qOffsets[nq] = qp;

  const queries: QuerySet = { nQueries: nq, qOffsets, qTokens, symbol, qEmb, goldChunk };
  return { corpus, queries };
}
