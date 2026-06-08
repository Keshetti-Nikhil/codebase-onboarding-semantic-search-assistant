/** Orchestration: generate, retrieve, score, write summary.json. */

import { mkdirSync, writeFileSync } from "node:fs";
import { join } from "node:path";

import { generate } from "./data/generate.js";
import { SearchEngine } from "./models/retrievers.js";
import * as M from "./bench/metrics.js";
import { KS, RETRIEVERS, type DataSpec, type RetrievalResult } from "./types.js";

export function evaluate(
  engine: SearchEngine,
  queries: ReturnType<typeof generate>["queries"],
  name: (typeof RETRIEVERS)[number],
): RetrievalResult {
  const nq = queries.nQueries;
  const recall: Record<number, number> = {};
  for (const k of KS) recall[k] = 0;
  let ndcg = 0;
  let mrr = 0;
  let hit1 = 0;
  let cprec = 0;

  const t0 = performance.now();
  for (let qi = 0; qi < nq; qi++) {
    const ranked = engine.rank(name, queries, qi);
    const gold = queries.goldChunk[qi]!;
    for (const k of KS) recall[k]! += M.recallAtK(ranked, gold, k);
    ndcg += M.ndcgAtK(ranked, gold, 10);
    mrr += M.reciprocalRank(ranked, gold);
    hit1 += M.hitAtK(ranked, gold, 1);
    cprec += M.contextPrecisionAtK(ranked, gold, 10);
  }
  const elapsed = performance.now() - t0;

  const recallAtK: Record<number, number> = {};
  for (const k of KS) recallAtK[k] = recall[k]! / nq;
  return {
    retriever: name,
    recallAtK,
    ndcgAt10: ndcg / nq,
    mrr: mrr / nq,
    hitAt1: hit1 / nq,
    contextPrecision: cprec / nq,
    latencyMsPerQuery: elapsed / nq,
    nQueries: nq,
  };
}

export function run(outDir: string, spec: DataSpec): { spec: DataSpec; results: RetrievalResult[] } {
  mkdirSync(outDir, { recursive: true });
  const { corpus, queries } = generate(spec);
  const engine = new SearchEngine(corpus);
  const results = RETRIEVERS.map((r) => evaluate(engine, queries, r));
  const summary = { spec, nChunks: spec.nChunks, results };
  writeFileSync(join(outDir, "summary.json"), JSON.stringify(summary, null, 2));
  return summary;
}
