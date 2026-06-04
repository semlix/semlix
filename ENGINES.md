# Choosing an engine: Whoosh core vs bm25s

semlix ships **two lexical engines** behind the same `Index` protocol. The
semantic / hybrid layer rides on either, so this choice is about the *lexical*
half.

## The numbers (this machine, 20k docs, `benchmark/bench_engines.py`)

| engine | indexing | query p50 | query mean |
|---|---|---|---|
| Whoosh core (`semlix.index`) | ~1,400 docs/s | ~4.5 ms | ~4.5 ms |
| **bm25s** (`semlix.bm25.BM25Index`) | **~56,000 docs/s** | **~0.08 ms** | **~0.08 ms** |
| ratio | **~40× faster** | **~57× faster** | — |

Reproduce: `python benchmark/bench_engines.py --docs 20000 --query-runs 50`
(needs `pip install bm25s PyStemmer`).

That gap is real: bm25s does BM25 scoring with numpy/native code over an
in-memory matrix, while the Whoosh core is a pure-Python disk-based inverted
index. **bm25s is the "stupidly fast" path** — but it buys that speed by doing
less.

## What each gives up / keeps

**bm25s — fast, but:**
- In-memory: the corpus must fit in RAM; the index is rebuilt on each `commit()`
  (great for batch/bulk, poor for frequent small incremental updates).
- Bag-of-words BM25 only: **no phrase/proximity, no positions, no faceting,
  highlighting, spelling, or the full query language** — `AND/OR/NOT`, wildcards,
  ranges etc. are not the point here.
- Persistence is a saved corpus + index (pickle-based today).

**Whoosh core — full-featured, but slower:**
- Disk-based, incremental, segment-merging — scales past RAM, supports live
  add/update/delete without a full rebuild.
- Full query language, phrase/proximity & positions, faceting, collapsing,
  highlighting, spelling/"did you mean", spans, nested docs.
- Pluggable analyzers, scoring (BM25F default), codecs, storage.

## Decision

Use **bm25s** (`semlix.bm25.create_bm25_index`) when:
- you want maximum lexical throughput/latency,
- the corpus fits in memory (or shards do),
- ranking = BM25 over words is enough (typical RAG / retrieval, the lexical leg
  of hybrid search),
- updates are batchy (rebuild-on-commit is acceptable).

Use the **Whoosh core** (`semlix.index.create_in`) when:
- you need the rich query language, phrases/positions, facets, highlighting,
  spelling, or custom analyzers/scoring,
- the index is larger than RAM or needs incremental live updates,
- exact feature-parity with classic Whoosh matters.

For **hybrid/semantic search**, `HybridSearcher` accepts either as its lexical
`index` — so you can pair bm25s (fast lexical) with a vector store, or use the
core engine when you also need highlighting on the results. The opinionated
`semlix.unified` package already wires **bm25s + pgvector** together for the
fast-lexical + semantic combination.

## Practical tip

For a fast lexical or hybrid service, default to **bm25s**; reach for the Whoosh
core only when a feature it provides (phrases, facets, highlighting, >RAM
indexes, live incremental updates) is actually required. This is the
two-engine design noted in CLAUDE.md §2 — pick deliberately.
