/** CLI: `cosa info` and `cosa bench`. */

import { defaultSpec, type DataSpec } from "../types.js";
import { run } from "../runner.js";
import { renderAll } from "../viz/render.js";

function parseArgs(argv: string[]): Record<string, string> {
  const out: Record<string, string> = {};
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i]!;
    if (a.startsWith("--")) {
      const key = a.slice(2);
      const val = argv[i + 1] && !argv[i + 1]!.startsWith("--") ? argv[++i]! : "true";
      out[key] = val;
    }
  }
  return out;
}

async function main(): Promise<void> {
  const [cmd, ...rest] = process.argv.slice(2);
  const args = parseArgs(rest);

  if (cmd === "info") {
    const s = defaultSpec();
    console.log(`Chunks: ${s.nChunks.toLocaleString()}  Packages: ${s.nPackages}`);
    console.log(`Symbol vocab: ${s.symbolVocab.toLocaleString()}  Queries: ${s.nQueries}`);
    return;
  }

  if (cmd === "bench") {
    const spec: DataSpec = { ...defaultSpec() };
    if (args.docs) spec.nChunks = Number(args.docs);
    if (args.queries) spec.nQueries = Number(args.queries);
    if (args.seed) spec.seed = Number(args.seed);
    const outDir = args.out ?? "runs/latest";
    const summary = run(outDir, spec);

    const header = ["retriever", "MRR", "NDCG@10", "Hit@1", "R@50", "ms/q"];
    console.log(header.join("\t"));
    for (const r of summary.results) {
      console.log(
        [
          r.retriever.padEnd(13),
          r.mrr.toFixed(3),
          r.ndcgAt10.toFixed(3),
          r.hitAt1.toFixed(3),
          (r.recallAtK[50] ?? 0).toFixed(3),
          r.latencyMsPerQuery.toFixed(2),
        ].join("\t"),
      );
    }
    await renderAll(`${outDir}/summary.json`, "results/figures");
    console.log("wrote summary.json + 6 charts");
    return;
  }

  console.error("usage: cosa <info|bench> [--docs N] [--queries N] [--out DIR]");
  process.exit(1);
}

await main();
