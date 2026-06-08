import { describe, expect, it } from "vitest";

import { generate } from "../src/data/generate.js";
import { SearchEngine } from "../src/models/retrievers.js";
import { evaluate } from "../src/runner.js";
import { defaultSpec, RETRIEVERS } from "../src/types.js";

function spec(seed = 13) {
  return { ...defaultSpec(), nChunks: 4000, nPackages: 40, symbolVocab: 8000, nQueries: 150, seed };
}

describe("retrievers", () => {
  it("all four return ranked chunk ids", () => {
    const { corpus, queries } = generate(spec());
    const engine = new SearchEngine(corpus);
    for (const r of RETRIEVERS) {
      const ranked = engine.rank(r, queries, 0);
      expect(ranked.length).toBeGreaterThan(0);
      expect(Math.max(...ranked)).toBeLessThan(corpus.nChunks);
    }
  });

  it("tfidf beats dense at finding the exact function (the core claim)", () => {
    const { corpus, queries } = generate(spec());
    const engine = new SearchEngine(corpus);
    const tfidf = evaluate(engine, queries, "tfidf");
    const dense = evaluate(engine, queries, "dense");
    expect(tfidf.mrr).toBeGreaterThan(dense.mrr);
  });

  it("symbol-boosted hybrid is the strongest retriever", () => {
    const { corpus, queries } = generate(spec());
    const engine = new SearchEngine(corpus);
    const best = evaluate(engine, queries, "hybrid_symbol");
    for (const r of ["tfidf", "dense", "hybrid"] as const) {
      expect(best.mrr).toBeGreaterThanOrEqual(evaluate(engine, queries, r).mrr - 1e-9);
    }
  });
});
