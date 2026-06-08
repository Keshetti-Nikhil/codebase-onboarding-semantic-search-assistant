---
title: "Semantic Code Search at 1.1M Chunks: Why Embeddings Fail and Symbols Win"
subtitle: "A benchmark showing dense retrieval scoring 0.003 MRR on identifier-driven code queries"
author: "Nikhil Keshetti"
date: "2024-06-18"
---

# 1. The premise (or: why this bench exists)

A new engineer's first week is mostly search. "Where is the function that
validates a coupon?" "What computes the shipping estimate?" These queries have a
peculiar structure: the answer is decided by a single rare token, the function's
name, embedded in a sea of common prose from doc comments and surrounding code.
That structure is hostile to the two retrievers everyone reaches for first.

Lexical BM25 should love a rare identifier, because inverse document frequency
rewards rarity. But BM25 also saturates on term frequency, and a chunk that
repeats common query words several times can out-score the one chunk that
mentions the identifier exactly once. Dense embeddings should bridge vocabulary
gaps, but the standard recipe, mean-pool the token vectors, averages the decisive
identifier against a dozen ordinary tokens until it vanishes.

This benchmark quantifies both failures on a controlled 1.1M-chunk synthetic
monorepo and shows that the fix is neither a better embedding nor a cleverer
fusion weight, but an explicit symbol-aware retrieval stage. It is deliberately
the mirror image of multilingual prose retrieval, where dense wins and lexical
search dies across languages; here lexical structure is everything and the
embedding is the weak leg.

# 2. Data generation (or: the dataset)

The corpus is 1,100,000 code chunks across 320 packages, drawn from a 9,000-term
prose vocabulary and a 3,000,000-term symbol vocabulary. Each chunk is one
function: its first token is a unique symbol (the function name), and the rest
are 80% package-salient prose and 20% background prose. Because the symbol
vocabulary is roughly three times the chunk count, symbols are near-unique, so an
identifier genuinely identifies a function, as in real code.

Embeddings are mean-pooled by construction. Every token has a fixed random
vector; a chunk's embedding is the normalised sum of its token vectors plus
Gaussian noise. This is the simplest honest model of a code embedding, and it is
exactly where the identifier signal goes to die: one symbol vector averaged
against eleven prose vectors contributes about 8% of the pooled direction.

Queries pick a gold chunk and emit its symbol plus four package-salient prose
tokens, mimicking a developer who half-remembers the name and describes the rest.
The generator is fully deterministic under a seed; `generate.test.ts` regenerates
the corpus twice and asserts the gold assignments and embeddings are identical,
and asserts every query carries its gold symbol.

# 3. The four retrievers

**TF-IDF / BM25.** A CSR inverted index over the corpus, scored with Okapi BM25
(k1 = 1.4, b = 0.75). The inverse document frequency and length normalisation are
standard; the term-frequency saturation is exactly what hurts it here.

**Dense.** Cosine similarity between the query's mean-pooled embedding and every
chunk embedding, top-k selected with a size-k min-heap so no full sort is needed
at 1.1M rows.

**Hybrid (RRF).** Reciprocal rank fusion (k = 60) of the BM25 and dense rankings.

**Symbol-aware hybrid.** An explicit exact-identifier lookup: chunks containing
the query's symbol are pulled from the inverted index and placed at the head of
the candidate list, ordered among themselves by dense similarity, with the fused
ranking filling the tail. This is what a production code-search index does when
it tokenises identifiers separately.

# 4. Metrics

MRR is the headline: a developer wants the right function at rank one. NDCG@10 and
Hit@1 describe the head of the ranking, Recall@50 the reachable set, and a
per-query latency in milliseconds is the cost ledger. All five are pure functions
tested against hand-computed values in `metrics.test.ts`.

# 5. Headline result, in detail

| Retriever | MRR | NDCG@10 | Hit@1 | Recall@50 | latency (ms/q) |
|---|---|---|---|---|---|
| tfidf | 0.117 | 0.127 | 0.062 | 0.452 | 1.5 |
| dense | 0.003 | 0.004 | 0.002 | 0.013 | 25.3 |
| hybrid | 0.065 | 0.082 | 0.027 | 0.348 | 26.9 |
| symbol-aware hybrid | 0.948 | 0.961 | 0.900 | 1.000 | 26.8 |

The rendered results:

![Recall@k by retriever](../../results/figures/chart_1.png){width=49%}
![NDCG@10 by retriever](../../results/figures/chart_2.png){width=49%}

![Mean reciprocal rank](../../results/figures/chart_3.png){width=49%}
![Hit@1, the exact function found](../../results/figures/chart_4.png){width=49%}

![Quality vs latency](../../results/figures/chart_5.png){width=49%}
![Context precision@10](../../results/figures/chart_6.png){width=49%}

Dense retrieval finds the gold function in its top 50 just 1.3% of the time. That
is not a tuning problem; it is structural. Plain BM25 does better at 45% recall
but still ranks the gold first only 6% of the time. The symbol-aware stage takes
Recall@50 to a perfect 1.000 and MRR to 0.948.

# 6. Why dense fails and symbols win

The decisive identifier carries almost all the relevance signal and almost none
of the embedding mass. When eleven prose tokens and one symbol token are averaged,
the pooled vector points wherever the prose points, and the prose is shared by
thousands of chunks in the same package. Dense retrieval therefore returns a tight
cluster of same-package functions and the gold is no more likely than its
neighbours. No amount of fusion weighting fixes this, because the information was
destroyed at pooling time, before retrieval ran.

BM25 keeps the identifier as a distinct dimension, which is why it does better,
but term-frequency saturation caps the reward for the single symbol occurrence
while letting a prose-dense chunk accumulate score across repeated common terms.
The symbol-aware stage is the only design that treats the identifier as what it
is, a near-unique key, and looks it up directly. The lesson generalises: code
search needs identifier-level indexing as a first-class retrieval path, not a
re-ranking afterthought, and certainly not a single pooled vector.

# 7. Limitations

Real embeddings are not mean-pooled bags of tokens; contextual encoders like
CodeBERT keep some identifier signal, so a real dense leg would score above
0.003, though still well below symbol-aware retrieval on exact-name queries. Real
code search also faces the harder case this bench omits: queries that do *not*
contain the identifier, where the developer only describes behaviour. There dense
retrieval earns its place and symbol lookup cannot help, so a production system
needs both paths. Treat the numbers as the clean limit of the identifier-driven
regime, and the ordering as the transferable result.

# 8. What this looks like at 10x or 100x scale

At 11M or 110M chunks the dense full scan becomes the bottleneck and must move to
an approximate index (HNSW), while the symbol lookup stays O(matches) regardless
of scale because it rides the inverted index. The symbol-aware advantage widens
with scale, since the dense cluster of same-package functions grows and the gold
is harder to isolate, while exact-identifier recall stays perfect. The practical
takeaway for a large monorepo is to invest first in identifier indexing and only
then in vector search for the behavioural-query tail.

# 9. Reproducing

```bash
npm install
npm run bench    # full 1.1M-chunk run, writes runs/latest/summary.json
npm test         # 12 tests including the determinism and core-claim assertions
```

Every number in section 5 is from `runs/latest/summary.json` at the default seed.
The fast configuration (`npm run bench:fast`, 4,000 chunks) preserves the ordering
and is what CI runs on every push.

# 10. Full metric tables

| Retriever | R@1 | R@5 | R@10 | R@20 | R@50 |
|---|---|---|---|---|---|
| tfidf | 0.062 | 0.163 | 0.198 | 0.290 | 0.452 |
| dense | 0.002 | 0.007 | 0.007 | 0.008 | 0.013 |
| hybrid | 0.027 | 0.105 | 0.162 | 0.200 | 0.348 |
| symbol-aware hybrid | 0.900 | 1.000 | 1.000 | 1.000 | 1.000 |

The symbol-aware row tells the whole story: Recall jumps from 0.900 at k=1 to
1.000 by k=5, meaning whenever the gold is not rank one (a symbol collision) it is
within the next four, ordered by the dense tie-break. Dense is flat and near zero
at every k. TF-IDF climbs slowly, the signature of a retriever that surfaces the
right document deep in the list but cannot promote it.

# 11. Test suite and results

Twelve tests run under vitest across four files. `generate.test.ts` checks
determinism at a fixed seed, the requested shapes, unit-norm embeddings, and the
invariant that every query contains its gold symbol. `metrics.test.ts` checks the
five metric functions against hand-computed values including the miss case.
`retrievers.test.ts` asserts the two load-bearing claims of the bench: TF-IDF
beats dense at finding the exact function, and symbol-aware hybrid is the
strongest retriever overall. `runner.test.ts` runs the whole pipeline into a temp
directory and validates the written summary.

```
 RUN  v4.1.8

 test/metrics.test.ts      (4 tests)
 test/generate.test.ts     (4 tests)
 test/retrievers.test.ts   (3 tests)
 test/runner.test.ts       (1 test)

 Test Files  4 passed (4)
      Tests  12 passed (12)
```

Static analysis runs alongside in CI: `tsc --noEmit` type-checks the whole tree
under strict mode with `noUncheckedIndexedAccess` and `exactOptionalPropertyTypes`
on, `eslint` enforces style, and the fast benchmark runs on every push so a
regression in the generator or a retriever fails the build.

# 12. References

1. Robertson, S. & Zaragoza, H. (2009). *The Probabilistic Relevance Framework: BM25 and Beyond.* Foundations and Trends in IR.
2. Husain, H. et al. (2019). *CodeSearchNet Challenge: Evaluating the State of Semantic Code Search.* arXiv:1909.09436.
3. Feng, Z. et al. (2020). *CodeBERT: A Pre-Trained Model for Programming and Natural Languages.* EMNLP Findings.
4. Guo, D. et al. (2021). *GraphCodeBERT: Pre-training Code Representations with Data Flow.* ICLR.
5. Cormack, G. et al. (2009). *Reciprocal Rank Fusion Outperforms Condorcet and Individual Rank Learning Methods.* SIGIR.
6. Cambronero, J. et al. (2019). *When Deep Learning Met Code Search.* ESEC/FSE.
7. Sachdev, S. et al. (2018). *Retrieval on Source Code: A Neural Code Search.* MAPL.
