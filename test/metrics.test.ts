import { describe, expect, it } from "vitest";

import * as M from "../src/bench/metrics.js";

describe("metrics", () => {
  it("reciprocal rank", () => {
    expect(M.reciprocalRank([5, 2, 9], 5)).toBe(1);
    expect(M.reciprocalRank([5, 2, 9], 9)).toBeCloseTo(1 / 3);
    expect(M.reciprocalRank([5, 2, 9], 99)).toBe(0);
  });

  it("ndcg respects position", () => {
    expect(M.ndcgAtK([1, 2, 3], 1, 10)).toBe(1);
    expect(M.ndcgAtK([1, 2, 3], 3, 10)).toBeLessThan(M.ndcgAtK([1, 2, 3], 1, 10));
    expect(M.ndcgAtK([1, 2, 3], 99, 10)).toBe(0);
  });

  it("hit and recall", () => {
    expect(M.hitAtK([7, 3, 1], 3, 5)).toBe(1);
    expect(M.hitAtK([7, 3, 1], 3, 1)).toBe(0);
    expect(M.recallAtK([7, 3, 1], 7, 1)).toBe(1);
  });

  it("context precision", () => {
    expect(M.contextPrecisionAtK([7, 3, 1], 7, 10)).toBeCloseTo(0.1);
    expect(M.contextPrecisionAtK([7, 3, 1], 99, 10)).toBe(0);
  });
});
