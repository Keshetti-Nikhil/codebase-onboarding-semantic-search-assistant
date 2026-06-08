import { describe, expect, it } from "vitest";

import { generate } from "../src/data/generate.js";
import { defaultSpec } from "../src/types.js";

function smallSpec(seed = 42) {
  return { ...defaultSpec(), nChunks: 3000, nPackages: 30, symbolVocab: 6000, nQueries: 80, seed };
}

describe("generate", () => {
  it("is deterministic for a seed", () => {
    const a = generate(smallSpec(7));
    const b = generate(smallSpec(7));
    expect([...a.queries.goldChunk]).toEqual([...b.queries.goldChunk]);
    expect([...a.corpus.emb.subarray(0, 64)]).toEqual([...b.corpus.emb.subarray(0, 64)]);
  });

  it("produces the requested shapes", () => {
    const { corpus, queries } = generate(smallSpec());
    expect(corpus.nChunks).toBe(3000);
    expect(corpus.tokOffsets.length).toBe(3001);
    expect(queries.goldChunk.length).toBe(80);
  });

  it("embeddings are unit norm", () => {
    const { corpus } = generate(smallSpec());
    const { emb, dim } = corpus;
    for (let c = 0; c < 50; c++) {
      let n = 0;
      for (let d = 0; d < dim; d++) n += emb[c * dim + d]! ** 2;
      expect(Math.sqrt(n)).toBeCloseTo(1, 4);
    }
  });

  it("every query carries its gold symbol token", () => {
    const { queries } = generate(smallSpec());
    for (let q = 0; q < queries.nQueries; q++) {
      const toks = queries.qTokens.subarray(queries.qOffsets[q]!, queries.qOffsets[q + 1]!);
      expect([...toks]).toContain(queries.symbol[q]!);
    }
  });
});
