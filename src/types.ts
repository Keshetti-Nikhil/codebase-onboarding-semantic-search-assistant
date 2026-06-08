/** Typed specs and results for the code-search bench. */

export type RetrieverName = "tfidf" | "dense" | "hybrid" | "hybrid_symbol";

export const RETRIEVERS: readonly RetrieverName[] = [
  "tfidf",
  "dense",
  "hybrid",
  "hybrid_symbol",
] as const;

export interface DataSpec {
  /** number of code chunks (functions) in the synthetic monorepo */
  nChunks: number;
  /** number of packages; controls topical clustering */
  nPackages: number;
  /** prose vocabulary size (doc-comment words, shared across packages) */
  proseVocab: number;
  /** identifier vocabulary size (rare per-function symbols) */
  symbolVocab: number;
  /** embedding dimension */
  dim: number;
  /** tokens per chunk */
  tokensPerChunk: number;
  /** number of evaluation queries */
  nQueries: number;
  /** noise added to chunk embeddings */
  embNoise: number;
  seed: number;
}

export function defaultSpec(): DataSpec {
  return {
    nChunks: 1_100_000,
    nPackages: 320,
    proseVocab: 9_000,
    symbolVocab: 3_000_000,
    dim: 24,
    tokensPerChunk: 12,
    nQueries: 600,
    embNoise: 0.6,
    seed: 0x5eed_1d,
  };
}

export interface RetrievalResult {
  retriever: RetrieverName;
  recallAtK: Record<number, number>;
  ndcgAt10: number;
  mrr: number;
  hitAt1: number;
  contextPrecision: number;
  latencyMsPerQuery: number;
  nQueries: number;
}

export const KS = [1, 5, 10, 20, 50] as const;
