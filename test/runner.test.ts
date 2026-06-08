import { mkdtempSync, readFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

import { describe, expect, it } from "vitest";

import { run } from "../src/runner.js";
import { defaultSpec, RETRIEVERS } from "../src/types.js";

describe("runner", () => {
  it("writes a summary with one result per retriever", () => {
    const dir = mkdtempSync(join(tmpdir(), "cosa-"));
    const spec = { ...defaultSpec(), nChunks: 4000, nPackages: 40, symbolVocab: 8000, nQueries: 120 };
    const summary = run(dir, spec);
    expect(summary.results.length).toBe(RETRIEVERS.length);
    const onDisk = JSON.parse(readFileSync(join(dir, "summary.json"), "utf8"));
    expect(onDisk.results.length).toBe(RETRIEVERS.length);
    for (const r of summary.results) {
      expect(r.mrr).toBeGreaterThanOrEqual(0);
      expect(r.mrr).toBeLessThanOrEqual(1);
    }
  });
});
