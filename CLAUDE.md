# CLAUDE.md — semlix

Guidance for AI coding agents (Claude Code et al.) working in this repository.
This file is read every session; keep it dense and accurate. Update it when the
architecture changes.

---

## 1. What semlix is

**semlix** is a fast, pure-Python full-text indexing + search library, **forked
from Whoosh** (by Matt Chaput) and extended with a modern **semantic / hybrid
search** layer. The name = **Sem**antic + **Lex**ical + **Ind**ex.

- Pure-Python core (no compiled extensions in the inherited engine).
- Backward compatible with Whoosh APIs — the namespace was renamed `whoosh` →
  `semlix`, module structure preserved.
- Version `(3, 2, 0)` (see `src/semlix/__init__.py`). License: 2-clause BSD.
- Layout: **`src/` layout** — all code under `src/semlix/`. `setup.py` uses
  `package_dir={'': 'src'}`. The git repo root is this directory.

### Active mission (read this before proposing changes)

The owner's goals, in priority order:

1. **Make it "stupidly fast"** — it is already fast for pure Python; the target
   is a step-change, not micro-tuning. See §9 (Performance & Modernization).
2. **Integrate with another project** — keep the public API stable and the
   coupling clean so semlix can be embedded/imported elsewhere.
3. **Audit & modernize** — find anything stale (Python 2 baggage, dead CI,
   superseded algorithms/libs) and propose better methods.

When you touch hot paths, **measure** (`benchmark/`, `stress/`) before and after;
don't claim a speedup you haven't timed.

---

## 2. Two engines live here — know which one you're in

semlix contains **two parallel lexical engines**. This is the single most
important thing to understand before editing.

| | **semlix core engine (inherited, ex-Whoosh)** | **bm25 engine (new)** |
|---|---|---|
| Code | `src/semlix/` core: `index.py`, `writing.py`, `reading.py`, `searching.py`, `codec/`, `filedb/`, `query/`, `matching/`, `scoring.py` | `src/semlix/bm25/`, `src/semlix/stores/bm25s_store.py` |
| Implementation | Pure Python, custom on-disk inverted index | Wraps the **`bm25s`** library (numpy/Rust-backed, ~1000+ qps) |
| Speed | Fast *for pure Python* | Much faster scoring |
| Use it for | Full Whoosh feature set: faceting, highlighting, spelling, spans, nested, custom fields | High-throughput lexical scoring; the lexical half of `unified/` |
| Index type | `semlix.index.FileIndex` | `semlix.bm25.BM25Index` (implements the same `Index` protocol) |

The semantic layer (`semantic/`) can sit on **either** engine because both
expose the same `Index` protocol (`searcher()`, `writer()`, `schema`,
`doc_count()`).

**Measured (20k docs, `benchmark/bench_engines.py`): bm25s is ~40× faster to
index and ~57× faster to query** than the pure-Python core — it's the
"stupidly fast" path, but it's bag-of-words BM25 in memory (no phrases,
positions, facets, highlighting, or >RAM/incremental indexes). **See
the engine guide (docs/source/engines.rst) for the decision guide** — default to bm25s for raw
speed / the lexical leg of hybrid; use the core when you need its rich features.

---

## 3. Repository map

```
src/semlix/
  __init__.py            # __version__ = (3,2,0), versionstring()
  index.py               # FileIndex, TOC, create_in/open_dir  — index lifecycle
  writing.py             # SegmentWriter, PostingPool, merge policies, AsyncWriter
  reading.py             # IndexReader, SegmentReader, MultiReader, EmptyReader
  fields.py              # Schema + FieldType subclasses (TEXT, ID, NUMERIC, ...)
  formats.py             # Posting formats (Frequency, Positions, Characters)
  columns.py             # Column stores for sortable/facetable per-doc values
  searching.py           # Searcher, Results, Hit, SearchContext
  scoring.py             # WeightingModel; BM25F (default), TF_IDF, PL2, DFree
  collectors.py          # Top/Sorting/Filter/Facet/Collapse/TimeLimit collectors
  sorting.py             # Facet, FieldFacet, RangeFacet, Categorizer, FacetMap
  matching/              # Matcher protocol; Intersection/Union/AndNot/Multi matchers
  query/                 # Query tree: Term, And, Or, Phrase, Range, spans, nested
  qparser/               # QueryParser + plugin pipeline (text -> Query tree)
  automata/              # FSA/NFA/DFA, Levenshtein, glob, regex — fuzzy/wildcard
  highlight.py           # Fragmenters, scorers, HTML formatters for snippets
  spelling.py            # Corrector / ReaderCorrector (Levenshtein over lexicon)
  classify.py            # Expander / more-like-this term extraction
  idsets.py              # DocIdSet / BitSet (filter & collapse doc sets)
  codec/                 # On-disk format. whoosh3.py (W3Codec) is the default
  filedb/                # FileStorage, StructFile, compound segments, GAE, drivers/
  analysis/              # Tokenizer -> Filter chain -> Analyzer; Token object
  lang/                  # Stemmers (Porter/Porter2/Snowball/Lovins/ISRI), stopwords  [3rd-party]
  util/                  # Encoding helpers: varints, numlists, numeric, text, cache
  support/               # charset, unicode, levenshtein, base85, relativedelta  [partly 3rd-party]
  compat.py              # Python 2/3 shim  <-- legacy, see §9
  multiproc.py           # Parallel indexing (SubWriterTask)
  externalsort.py        # K-way external merge sort (imerge, SortingPool)

  # --- New (semlix's differentiators) ---
  semantic/              # embeddings.py, hybrid.py, indexing.py, fusion.py
    stores/              # VectorStore backends: numpy, faiss, pgvector
  bm25/                  # Standalone fast BM25 engine over the bm25s library
  stores/                # bm25s_store.py (BM25sStore backing bm25/)
  unified/               # UnifiedIndex/Searcher/Writer: BM25 + pgvector, batteries-included
  tools/                 # migrate.py (Whoosh -> semlix migration helpers)

tests/                   # 37 test_*.py + tests/semantic/
examples/                # 5 runnable examples (best entry point: bm25_basic_example.py)
benchmark/  stress/       # perf harnesses (EXCLUDED from pytest)
docs/source/             # Sphinx .rst (27 files incl. semantic.rst, bm25.rst, unified.rst)
scripts/                 # dev scripts (pylint.ini etc.)
```

---

## 4. Core data flow (semlix core engine)

**Indexing:** `add_document(**fields)` → `Schema`/`FieldType.index()` yields
`(btext, freq, weight, vbytes)` → `PostingPool` (buffers + external-sorts) →
`W3Codec` writers (`W3PerDocWriter`, `W3FieldWriter`, `W3PostingsWriter`) →
`StructFile` on `FileStorage`. A `commit()` finalizes a **segment**, applies a
**merge policy** (`MERGE_SMALL` default, or `OPTIMIZE`/`NO_MERGE`/`CLEAR`), and
atomically writes a new **TOC** (`_{indexname}_{generation}.toc`).

- Entry points: `Index.writer()` → `SegmentWriter` (`writing.py`),
  `SegmentWriter.add_document()`, `SegmentWriter.commit()`.
- On-disk per segment: `.trm` (terms), `.pst` (postings), `.vps` (vector
  postings), `.col` (columns), optionally bundled into one `.seg` compound file.
- TOC format version: `_CURRENT_TOC_VERSION = -111` (`index.py`); it pickles the
  schema + segment list and validates the machine architecture on load.

**Reading:** `Index.reader()` → `EmptyReader` (0 segments) /`SegmentReader`
(1) / `MultiReader` (N). `MultiReader` maps per-segment local docnums to global
docnums via cumulative `doc_offsets`.

**Searching:** `Searcher.search(query, ...)` builds a `Collector`, then per leaf
searcher: `query.matcher(subsearcher, context)` → matcher tree →
`scorer.score(matcher)` → collector accumulates → `Results` (list of
`(score, docnum)`, `Hit` wrappers). Block-quality skipping (`max_quality()` /
`block_quality()`) lets `TopCollector` skip postings blocks below the cutoff.

**Query parsing:** `QueryParser.parse()` runs an ordered plugin pipeline
(Whitespace → Fields → Wildcard → Phrase → Range → Group → Operators → Boost)
to turn a string into a normalized `Query` tree. Default grouping is `AndGroup`.

---

## 5. Semantic / hybrid layer (`semantic/`)

Public API (import from `semlix.semantic`):

- **`HybridSearcher`** (`hybrid.py`) — runs lexical (BM25) + semantic (vector)
  search and fuses them. `search(query, limit, alpha, fusion_method)`. `alpha`
  ∈ [0,1]: 0 = pure lexical, 1 = pure semantic, 0.5 = balanced. Fetches
  `limit*3` from each side before fusing. Enriches hits with stored fields +
  highlights from the lexical index.
- **`HybridIndexWriter`** (`indexing.py`) — writes to **both** the lexical index
  and the vector store. Buffers doc text and **defers embedding until
  `commit()`** (batched, big throughput win). Context-manager friendly.
  `build_vector_store_from_index()` backfills embeddings into an existing index.
- **Embedding providers** (`embeddings.py`) — `EmbeddingProvider` protocol
  (`.dimension`, `.encode(texts)`), implemented by
  `SentenceTransformerProvider` (local), `OpenAIProvider`, `CohereProvider`,
  `HuggingFaceInferenceProvider`. Each lazy-imports its optional dep and raises a
  helpful `ImportError` if missing. Embeddings are L2-normalized for cosine.
- **Fusion** (`fusion.py`) — `FusionMethod` enum: **RRF** (rank-based,
  `1/(k+rank)`, default `k=60`, robust to scale differences), **LINEAR**
  (`(1-α)·lex + α·sem`, optional min-max norm), **DBSF** (z-score),
  **RELATIVE_SCORE** (percentile). Returns `FusedResult`.

### Vector stores (`semantic/stores/`)

`VectorStore` protocol (`base.py`): `.dimension`, `.count`, `.add()`,
`.search(query_emb, k, filter_ids)`, `.delete()`, `.save()/.load()`.

| Store | Dep | Scale | Delete | Persist |
|---|---|---|---|---|
| `NumpyVectorStore` | numpy only | <~100k, dev | ✅ rebuilds index | single `.pkl` |
| `FaissVectorStore` | `faiss-cpu` | millions | ❌ `NotImplementedError` | `.faiss` + `.meta` |
| `PgVectorStore` | `psycopg2` + `pgvector` | any, ACID + metadata filter | ✅ SQL DELETE | DB-backed |

### `unified/` vs `semantic/`

`unified/` is an **opinionated wrapper**: it fixes the lexical engine to
`bm25/BM25Index` and the vector store to `PgVectorStore`, adds schema management
and metadata persistence (`unified_metadata.json` + `schema.pkl`).
`UnifiedSearcher` extends `HybridSearcher` with faceting, sorting, phrase search.
Use **`HybridSearcher`** for flexibility (any Index + any VectorStore + any
provider); use **`UnifiedIndex`** for a batteries-included Postgres workflow.
Factories: `create_unified_index()`, `open_unified_index()`.

---

## 6. Analysis & language

Pipeline: **Tokenizer → Filter chain → Analyzer**, composed with the `|`
operator (`analysis/acore.py`, `analyzers.py`). The `|` enforces "tokenizer
first, filters after" and raises `CompositionError` otherwise.

- **`Token` is a single reused object** per stream (perf optimization). Filters
  must NOT store token references across iterations — copy attributes, or
  `token.copy()`. `list(tokenizer(text))` yields N identical objects; this is a
  classic bug source.
- Built-ins: `StandardAnalyzer` (regex+lowercase+stop), `StemmingAnalyzer`
  (+Porter stem w/ LRU cache, default 50k), `SimpleAnalyzer`, `FancyAnalyzer`
  (IntraWord splitting of camelCase/underscores), `LanguageAnalyzer`,
  `KeywordAnalyzer`, `IDAnalyzer`.
- Language: `stemmer_for_language(lang)` / `stopwords_for_language(lang)`
  (`lang/__init__.py`); Snowball covers 14 languages, plus Porter/Porter2/
  Lovins/Paice-Husk (en), ISRI (ar), Double Metaphone phonetic.

---

## 7. How to work in this repo

### Install
```bash
pip install -e .                    # core
pip install -e ".[semantic]"        # + numpy
pip install -e ".[semantic-full]"   # + sentence-transformers, openai, cohere, huggingface_hub, faiss-cpu
# uv pip install -e ".[semantic-full]"   # uv is the preferred modern tool
# bm25 engine also needs: pip install bm25s PyStemmer
```

### Test
```bash
pytest tests/                                   # full suite (config in setup.cfg [tool:pytest])
pytest tests/semantic/                          # semantic tests only (need numpy)
pytest tests/test_searching.py                  # one file
pytest tests/test_searching.py::test_name -v    # one test
```
- pytest `addopts = -rs --tb=native`; test files match `test_*.py`.
- `norecursedirs` excludes `benchmark/` and `stress/` — they are perf harnesses,
  not unit tests. Run them manually when measuring performance.

### Docs
```bash
sphinx-build -b html docs/source docs/build/html
```

### CI
- **Active:** `.github/workflows/publish.yml` — builds + `twine check` + publishes
  to PyPI on GitHub release (trusted publishing, Python 3.10). **There is no CI
  test workflow** — tests run locally only.
- **Stale:** `.travis.yml` (nosetests, py2.7–3.7) is dead; ignore it.

### Examples
Start with `examples/bm25_basic_example.py`. Then `unified_index_example.py`,
`pgvector_example.py`, `migration_example.py`.

---

## 8. Conventions & gotchas

- **Do NOT hand-edit vendored 3rd-party files** (flagged in `setup.cfg`
  `pep8ignore`): everything under `lang/` and `lang/snowball/`,
  `support/relativedelta.py`, `support/charset.py`, `support/unicode.py`. Some
  contain non-ASCII that breaks naive tooling.
- **Posting order matters:** `FieldWriter.add_postings` requires
  fieldname → term → docnum order; violations raise `OutOfOrderError`.
- **Schema is immutable once writing has begun**; it's pickled into the TOC.
- **Segment-local vs global docnums:** collectors work segment-relative; add the
  subsearcher offset for global docnums.
- **`sortable=True` doubles storage** for that field (copies values into `.col`).
- **Vector dimension is fixed at store creation** and must equal the provider's
  `.dimension`; mismatch raises `ValueError`.
- **FAISS can't delete**; `HybridIndexWriter.delete_by_query()` only deletes from
  the lexical index, not the vector store. Plan deletions accordingly.
- **Highlighting requires a lexical match + a stored field**; semantic-only hits
  have no snippets. Pass `terms=True` to populate term tracking.
- **Naming:** when adding code, match the surrounding Whoosh-derived style
  (lowercase module names, `CamelCase` classes, terse docstrings). Imports are
  `semlix.*`, never `whoosh.*`.

---

## 9. Performance & modernization roadmap (the mission)

This section is the working backlog for "stupidly fast" + audit + integration.
Treat items as **candidates** — confirm with a benchmark before/after. Update as
work lands.

> **The full phased plan lives in [`PERFORMANCE.md`](PERFORMANCE.md)** (Phase 0
> baseline/CI/API-lock → Phase 6 optional-native). Decisions on record: optional
> native extensions only (pure-Python core must always work), all four
> bottlenecks in scope (query latency, indexing throughput, vector search,
> memory), and semlix is consumed as an **imported library** so the public API
> stays stable. Read it before starting perf work.

### Known "old"/stale things found in audit
- **Python 2 compat shim is still pervasive** — `compat.py` is imported by ~74
  files (`iteritems`, `xrange`, `b()`/`u()`, `cPickle`, py2.5 backfills like
  `permutations`). Targeting Python 3.8+ only would let us delete the shim,
  inline `dict.items()`/`range`, drop the indirection, and modestly speed hot
  loops. **Big, mechanical, high-value modernization.**
- `tox.ini` (py27–py37) and `.travis.yml` are stale; `.readthedocs.yml` builds
  on Python 3.13. Align the project on a modern Python floor and add a real CI
  **test** workflow (GitHub Actions) — currently nothing runs tests in CI.
- `setup.py` classifiers still list Python 2.5. Consider migrating to
  `pyproject.toml` (PEP 621) while modernizing.

### Performance levers (ranked rough-cut, verify with `benchmark/`)
1. **Lean on the `bm25s` engine** (`bm25/`, `stores/bm25s_store.py`) for the
   lexical hot path instead of the pure-Python Whoosh scorer where the full
   feature set isn't needed — it's numpy/native-backed and already integrated.
2. **Drop the py2 compat layer** (above) — removes per-call indirection in
   tokenizing/posting loops.
3. **Hot-loop native acceleration:** the pure-Python codec/matcher/posting decode
   paths (`codec/whoosh3.py`, `matching/`, `util/varints.py`, `util/numlists.py`)
   are the classic Whoosh bottlenecks. Options: Cython/`mypyc` compilation,
   rewriting `varint`/delta-decode in a small C/Rust extension, or vectorizing
   with numpy. This is where a true step-change lives — but it breaks the
   "pure-Python" promise, so confirm that tradeoff with the owner first.
4. **Vector search at scale:** default to FAISS (HNSW/IVF) or pgvector over the
   brute-force `NumpyVectorStore` for large corpora; batch embeddings (already
   deferred to commit) and cache query embeddings.
5. **mmap / I/O:** confirm compound-file mmap is used; reduce per-segment open
   cost; tune `blocklimit`/`compression` in `W3Codec` (zlib is a CPU/IO
   tradeoff).
6. **Parallel indexing:** `multiproc.py` exists — verify it's wired for the
   integration's bulk-load path.

### Before merging any perf change
- Run the relevant harness in `benchmark/` (and `stress/` for concurrency)
  before and after; record the numbers in the PR/commit.
- Keep the public API and the `Index`/`VectorStore`/`EmbeddingProvider`
  protocols stable so the downstream integration project isn't broken.
- Add/extend a test in `tests/` covering the changed behavior; semantic changes
  go in `tests/semantic/`.

---

## 10. Quick reference — canonical usage

```python
# Hybrid: Whoosh index + Numpy vectors (simple/dev)
from semlix.index import create_in
from semlix.fields import Schema, TEXT, ID
from semlix.semantic import HybridSearcher, HybridIndexWriter, SentenceTransformerProvider
from semlix.semantic.stores import NumpyVectorStore

ix = create_in("index", Schema(id=ID(stored=True, unique=True), content=TEXT(stored=True)))
embedder = SentenceTransformerProvider("all-MiniLM-L6-v2")
vs = NumpyVectorStore(dimension=embedder.dimension)
with HybridIndexWriter(ix, vs, embedder) as w:
    w.add_document(id="1", content="how to fix login issues")
vs.save("vectors.pkl")
hits = HybridSearcher(ix, NumpyVectorStore.load("vectors.pkl"), embedder).search("authentication problems", alpha=0.5)

# Production: BM25 + pgvector via unified
from semlix.unified import create_unified_index
ix = create_unified_index("my_index", schema, "postgresql://localhost/mydb", embedder)
with ix.writer() as w:
    w.add_document(id="1", content="...")
    w.commit()
with ix.searcher() as s:
    results = s.hybrid_search("query")
```
