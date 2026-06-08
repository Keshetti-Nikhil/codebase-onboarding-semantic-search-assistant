# codebase-onboarding-semantic-search-assistant

![typescript](https://img.shields.io/badge/TypeScript-strict-3178c6)
![node](https://img.shields.io/badge/node-22+-339933)
![tests](https://img.shields.io/badge/tests-12_passing-brightgreen)
![lint](https://img.shields.io/badge/eslint-clean-4B32C3)
![scale](https://img.shields.io/badge/corpus-1.1M_code_chunks-orange)
![license](https://img.shields.io/badge/license-MIT-green)

A code-search benchmark for the "where is the function that does X" problem new
engineers hit on day one. It builds a 1,100,000-chunk synthetic monorepo and
compares four retrievers, **TF-IDF**, **dense** embeddings, **hybrid** reciprocal
rank fusion, and **symbol-aware hybrid**, on the same 600 queries. Written in
strict TypeScript, deterministic, offline, full run in about 54 seconds.

## The challenge

Code search is not prose search. The signal that decides relevance is usually a
single rare identifier, the function name, not the surrounding prose. That breaks
both standard retrievers in opposite ways. BM25 saturates: a chunk stuffed with
common query words out-scores the one chunk that actually defines the symbol,
because the symbol occurs only once. Dense embeddings pool: averaging the rare
identifier against eleven common tokens dilutes it into noise. This bench shows
how badly each fails and what it takes to fix.

## Use case

Use it when you are designing code search or RAG-over-code retrieval and need a
reproducible demonstration of why naive lexical or vector search underperforms on
identifier-driven queries, and why symbol-aware retrieval is not optional.

## Headline result

1,100,000 chunks · 320 packages · 3,000,000 symbol vocabulary · 600 queries.

| Retriever | MRR | NDCG@10 | Hit@1 | Recall@50 | latency (ms/q) |
|---|---|---|---|---|---|
| tfidf | 0.117 | 0.127 | 0.062 | 0.452 | 1.5 |
| dense | 0.003 | 0.004 | 0.002 | 0.013 | 25.3 |
| hybrid (RRF) | 0.065 | 0.082 | 0.027 | 0.348 | 26.9 |
| symbol-aware hybrid | **0.948** | **0.961** | **0.900** | **1.000** | 26.8 |

- **Dense retrieval is the worst possible choice here (0.003 MRR).** Mean-pooled
  embeddings destroy the one token that matters, so the gold function is almost
  never in the top 50. This is the exact opposite of multilingual prose search,
  where dense wins.
- **Plain BM25 is only marginally better (0.117 MRR).** Term-frequency saturation
  lets prose-heavy chunks out-rank the single-occurrence identifier; the gold
  function is in the top 50 just 45% of the time.
- **Naive fusion does not rescue it (0.065 MRR)**, because it averages two weak
  rankings rather than recognising the identifier.
- **Symbol-aware hybrid reaches 0.948 MRR with perfect Recall@50** by doing an
  explicit exact-identifier lookup and only then falling back to fusion. The
  remaining 10% Hit@1 gap is symbol collisions, which the dense tie-break orders.

## Architecture

```mermaid
flowchart LR
    Q[Query: prose + identifier] --> LX[BM25 over inverted index]
    Q --> DN[Dense cosine over mean-pooled embeddings]
    Q --> SY[Exact identifier lookup]
    LX --> F[RRF fusion]
    DN --> F
    SY --> H[Head: exact matches first]
    F --> H
    H --> R[Ranked chunks -> metrics]
```

## Chart gallery

| | | |
|---|---|---|
| ![](results/figures/chart_1.png) | ![](results/figures/chart_2.png) | ![](results/figures/chart_3.png) |
| ![](results/figures/chart_4.png) | ![](results/figures/chart_5.png) | ![](results/figures/chart_6.png) |

## Test pyramid

```
            /\        runner end-to-end (runner.test)
           /  \
          /----\      retriever behaviour + core claim (retrievers.test)
         /      \
        /--------\    generation + metrics (generate.test, metrics.test)
       /__________\   12 tests total
```

## Quickstart

```bash
npm install
npm test            # 12 vitest tests
npm run bench:fast  # 4k chunks, ~1s
npm run bench       # full 1.1M-chunk run, ~54s (set NODE_OPTIONS=--max-old-space-size=8192)
```

`npm run bench` writes `runs/latest/summary.json` and renders six PNG charts to
`results/figures/` (SVG built in-process, rasterised with sharp, no native chart
dependency).

## What is in the repo

```
src/
  types.ts             DataSpec, RetrievalResult, retriever names
  util/rng.ts          deterministic Mulberry32 + Box-Muller Gaussian
  data/generate.ts     synthetic monorepo generator (typed arrays, CSR index)
  models/retrievers.ts BM25, dense, RRF, symbol-aware hybrid, top-k min-heap
  bench/metrics.ts     MRR, NDCG@k, recall@k, hit@k, context precision
  viz/render.ts        six hand-written SVG charts -> PNG via sharp
  runner.ts            orchestration -> summary.json
  cli/main.ts          `cosa info` and `cosa bench`
```

## References

1. Robertson & Zaragoza (2009). *The Probabilistic Relevance Framework: BM25 and Beyond.*
2. Husain et al. (2019). *CodeSearchNet Challenge: Evaluating the State of Semantic Code Search.*
3. Feng et al. (2020). *CodeBERT: A Pre-Trained Model for Programming and Natural Languages.*
4. Cormack et al. (2009). *Reciprocal Rank Fusion.* SIGIR.
5. Guo et al. (2021). *GraphCodeBERT: Pre-training Code Representations with Data Flow.*

## License

MIT.
