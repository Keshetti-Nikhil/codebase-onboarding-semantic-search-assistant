/** Pure retrieval metrics over a ranked list of chunk ids with a single gold. */

export function hitAtK(ranked: number[], gold: number, k: number): number {
  return ranked.slice(0, k).includes(gold) ? 1 : 0;
}

export function recallAtK(ranked: number[], gold: number, k: number): number {
  return hitAtK(ranked, gold, k);
}

export function reciprocalRank(ranked: number[], gold: number): number {
  const i = ranked.indexOf(gold);
  return i < 0 ? 0 : 1 / (i + 1);
}

export function ndcgAtK(ranked: number[], gold: number, k: number): number {
  const i = ranked.slice(0, k).indexOf(gold);
  return i < 0 ? 0 : 1 / Math.log2(i + 2);
}

export function contextPrecisionAtK(ranked: number[], gold: number, k: number): number {
  return ranked.slice(0, k).includes(gold) ? 1 / k : 0;
}
