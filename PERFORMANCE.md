# PERFORMANCE.md — making semlix "stupidly fast"

Phased optimization + modernization plan for semlix. Derived from a deep,
multi-agent audit of the lexical engine (codec/matchers/scoring) and the
semantic/vector/BM25 path.

**Owner's constraints (decision record):**
- **Optional-native, pure-Python core.** Native (Cython/Rust) acceleration is
  allowed **only** as an *optional* speedup with a working pure-Python fallback.
  The library must import and run with zero compiled artifacts.
- **All four bottlenecks matter:** query latency, indexing throughput, vector/
  semantic search, and memory.
- **Integration = imported library.** The public API (`HybridSearcher`,
  `HybridIndexWriter`, `Index` / `VectorStore` / `EmbeddingProvider` protocols)
  must stay stable and clean. No breaking changes without a deprecation path.

> ⚠️ Line numbers below come from an automated audit snapshot — **verify the
> exact location before editing**, code drifts. Every perf claim is a
> hypothesis until a benchmark confirms it.

---

## Progress log

**2026-06-04 (cont.) — StandardAnalyzer indexing fast path.** Added a fused
tokenize+lowercase+stop+count path (`analysis/fastpath.py`) used by
`Frequency`/`Positions.word_values` when the field uses exactly the standard
chain (`RegexTokenizer(default) | LowercaseFilter | StopFilter`); everything else
(stemming, custom filters, char offsets, list values) falls back to the token
pipeline. Output is asserted **bit-for-bit identical** to the generic path
(`tests/test_fastpath.py`, full suite 652 passed).
- Isolated: **1.8× pure-Python, 4.3× compiled** vs the generic token pipeline.
- **End-to-end indexing: only ~1.05× (5%)** — measured with a controlled in-process
  A/B (15k docs, fast path 15000/15000 active). **Key finding:** tokenization is
  only ~15% of indexing time; the **codec/posting-write layer dominates** (it's
  the real "stupidly fast" target). Shipped the pure-Python fast path (safe,
  universal, no build deps); did **not** add the Cython variant — the extra ~5%
  on a 5% slice isn't worth a second build toolchain. The codec is the same
  OO-coupled pure-Python that hits the mypyc interpreted-subclass ceiling, so the
  big indexing win needs a codec rewrite (or leaning on the bm25s engine).


**2026-06-04 — Phase 0 ✅, Phase 1 ✅, partial Phase 2/3.** All landed with the
full suite green (**630 passed, 46 skipped**) and measured on
`benchmark/bench_core.py` / `profile_core.py`.

- **Phase 0** — baseline harness, profiler, CI workflow, public-API lock test.
  See the Phase 0 section.
- **Phase 1 (modernization):**
  - Fixed real bug `whoosh3.py:1120` `is 0` → `== 0` (was a `SyntaxWarning`).
  - Dropped the `cached-property` dependency → `functools.cached_property`
    (`reading.py`); `install_requires` is now empty (pure stdlib core).
  - Rewrote `compat.py` as **Python-3-only** (removed the entire Python-2 branch
    + 2.5 backfills, ~120 lines), keeping export names so the ~70 importers are
    untouched.
  - `python_requires=">=3.9"`, modern classifiers; `tox.ini` → py39–py313;
    removed stale `pytest-pep8`/`pep8ignore` config and the universal-wheel flag.
- **Phase 3.3 (done, measured):** field-length scoring lookup fully optimized.
  Step 1 removed the per-document `lambda`. Step 2 added a pre-bound length
  accessor: `IndexReader.doc_field_length_reader(fieldname)` →
  `PerDocumentReader.field_length_reader()` (fast W3 override binds the length
  column once; base classes fall back via `doc_field_length`, so memory/plaintext
  codecs are unchanged). The scorer now does one column lookup per scored doc
  instead of dispatching searcher→reader→codec and re-resolving the column each
  call. Profiler: the `score()` subtree went **0.350 → 0.224 s cum** (~36%
  leaner); `reading.py` `doc_field_length` left the query hot path entirely.
  Scores are bit-identical (`test_weightings` passes). New test locks the API.
- **Phase 2.1 (done, tested):** `HybridSearcher.search()` now runs the lexical
  and semantic searches **concurrently** (`ThreadPoolExecutor`, both
  GIL-releasing) and **skips** the unused side when `alpha` is 0 or 1 (no wasted
  index scan / embed call). New `parallel=True` kwarg. Tests assert
  parallel==sequential ranking and that lexical-only never calls the embedder.
- **Phase 2.3 (done, tested):** bounded query-embedding cache in `HybridSearcher`
  (`query_cache_size=128`, FIFO eviction). Returns a copy so in-place-normalizing
  stores (FAISS) can't corrupt the cache. Test confirms a repeated query is
  embedded only once.
- **Phase 2.4 (done):** `NumpyVectorStore.delete()` now returns a C-contiguous
  array (`np.ascontiguousarray`) so later `np.dot` searches stay fast.
- **Phase 4.1 (done, tested — NumpyVectorStore):** persistence is now
  **pickle-free** — a numpy `.npz` (embeddings) + a JSON sidecar (doc IDs +
  metadata), loaded with `allow_pickle=False`. Eliminates the arbitrary-code-
  execution risk of unpickling a shared/untrusted index (matters for the
  library-integration + regulated-use goals). Legacy pickle stores still load,
  with a `DeprecationWarning`, so existing indexes migrate on next save. Tests
  assert the file is a zip/npz (not a pickle) and that legacy load still works.
  *Remaining (own change):* same treatment for `FaissVectorStore` `.meta`.

- **Phase 2.2 (done, tested):** `BM25sStore` now caches per-document tokens
  (`corpus_tokens`, kept in sync via `_sync_token_cache()`), so incremental
  `add_documents()` tokenizes **only the new docs** instead of re-tokenizing the
  whole corpus every call — O(N·batches) → O(N) tokenizations (measured 3× fewer
  on a 5-batch reuters run; ~50× on a 100-batch stream). `delete_document` and
  `optimize` reuse the cache too. The bm25s index rebuild itself remains (the
  library has no incremental index), but tokenization was the profiled cost.

Two real bugs fixed along the way (surfaced once CI ran the bm25 tests with
`bm25s` installed in the uv venv):
  - `bm25s_store.search()` called `bm25s.tokenize(..., update_vocab=False)` — that
    kwarg was removed in bm25s 0.3.9, and the call was wrong anyway (the index is
    built from raw token lists). Now passes `[query_tokens]` to `retrieve()`.
  - `bm25s_store.search()` crashed when `k` > corpus size; now clamps `k`.

New Phase-1 finding: `test_mpwriter.py` triggers a Python 3.12 `DeprecationWarning`
("fork() may lead to deadlocks" — multi-threaded process forking). Pre-existing,
from `multiproc.py`'s implicit fork start method; switch to `spawn`/`forkserver`
during modernization.

**Tooling:** dev venv is now created with **uv** (`uv venv .venv --python 3.12`)
at `Projects/semlix/.venv`, with `bm25s` + `PyStemmer` installed so the bm25
tests run locally. Suite: **644 passed, 35 skipped** (skips = no Postgres/psycopg2).

- **Phase 6 (foundation done, tested both ways):** optional **mypyc** native
  acceleration — `SEMLIX_COMPILE=1` compiles a curated `NATIVE_MODULES` set to
  C extensions; pure-Python is the default and the automatic fallback (see
  docs/source/native.rst). Verified set (6): `util/varints.py`, `util/numeric.py`,
  `util/text.py`, `idsets.py`, `automata/lev.py`, `support/levenshtein.py` —
  full suite **648 passed** both compiled and interpreted. Build artifacts
  gitignored.
  - Found while compiling: `varint_to_int` had a latent **Python-3 bug**
    (`ord()` on bytes elements — crashes on py3); fixed + regression test.
    `read_varint` now indexes instead of `ord()`.
  - `idsets.py` and `numeric.py` were **made mypyc-safe**: dropped the Python-2
    `__nonzero__` (→ annotated `__bool__`), and replaced `math.ceil` with integer
    arithmetic (also removes a latent float-rounding edge in `bits_required`).
  - Key lesson (in docs/source/native.rst): compiling cleanly ≠ behaving identically — every
    addition must keep the suite green *with the `.so` present*.
  - *Hot-cluster ceiling found:* `formats.py` + the analysis modules compile
    cleanly under mypyc, but the cluster is **subclassed by interpreted code**
    (every analyzer/tokenizer/filter in `lang/`, user analyzers), and mypyc
    forbids "interpreted classes inheriting from compiled" at import. So the big
    indexing win needs either `@mypyc_attr(allow_interpreted_subclasses=True)`
    on the base classes (which costs dispatch speed) or compiling the whole
    subclass tree (impossible for user analyzers) — a larger refactor, not a
    drop-in. `formats.__eq__` was made `__dict__`-free so formats is mypyc-ready
    when that lands. See docs/source/native.rst.

**Next up:** make the hot indexing/query cluster mypyc-safe (Phase 6 step-change),
Phase 3.2 (matcher `.id()` cache / `__slots__`).

---

## Phase 0 — Baseline & guardrails (do this FIRST)  ✅ DONE 2026-06-04

You cannot call anything "faster" without numbers. Nothing else starts until
this exists.

- [x] **Benchmark harness:** `benchmark/bench_core.py` — self-contained,
      pure-Python-core only (no optional extras), measures index throughput
      (docs/s), query latency (p50/p95/p99), and peak RSS. Run:
      `python benchmark/bench_core.py --runs 5 --out BASELINE.md`. First baseline
      committed in `benchmark/BASELINE.md`.
- [x] **CI test workflow:** `.github/workflows/test.yml` — `core` matrix
      (py3.9–3.13, minimal `[semantic]` install proves the library-import
      contract), a `full` job (+bm25s) and a `benchmark-smoke` job. Suite is
      green locally: **627 passed, 46 skipped** (skips = absent bm25s/Postgres).
- [x] **Lock the public API:** `tests/test_public_api.py` pins the core imports
      and the full `semlix.semantic` export set, the `FusionMethod` members, the
      `VectorStore` protocol, lazy providers, and documents the bm25s/pgvector
      import contract. 10 passed / 2 skipped.
- [x] **Profiling:** `benchmark/profile_core.py` (cProfile; corpus built from
      reuters + `docs/source/*.rst`, scaled by cycling). First run: 20k docs,
      450 queries → report in `benchmark/PROFILE.md`. **Confirmed the real hot
      loops** (see PROFILE.md "What this means"):
      - *Query:* matcher `skip_to`/`id`/`is_active` dominate (`id` called 1.14M×,
        `is_active` 1.39M× for 450 queries) + BM25F field-length `<lambda>`
        (`scoring.py:203`). → validates Phase 6.1 (native matcher) + Phase 3.3
        (field-length cache).
      - *Indexing:* the **analysis pipeline** (`tokenizers.py:102`,
        `formats.py:217 word_values` = heaviest subtree, filter `__call__`s,
        `acore.py:42 <genexpr>`) dominates — **not** varint. Re-prioritized below.

**Dev environment:** an externally-managed host (PEP 668) needs a venv. The one
used for the baseline lives at `Projects/semlix/.venv` (outside the git repo):
```bash
python3 -m venv .venv && .venv/bin/pip install -e "semlix/.[semantic]" pytest psutil
```

**Findings surfaced during Phase 0 (fold into Phase 1 modernization):**
- `src/semlix/codec/whoosh3.py:1120` — `elif fixedsize is 0:` (`is` with int
  literal; latent bug + `SyntaxWarning`).
- `cached-property` is a hard base dependency but `functools.cached_property`
  has been stdlib since Python 3.8 — drop the external dep.
- `semlix.bm25` / `semlix.stores` raise `ImportError` at *import* time without
  `bm25s` (helpful message, but a hard dep for those subpackages — Phase 7 seam).
- `setup.cfg` still configures `pep8ignore` for the dead `pytest-pep8` plugin
  (modern pytest warns "Unknown config option"). Remove during modernization.

---

## Phase 1 — Modernization (safe, mechanical, high-leverage)

Removes dead weight and unblocks faster stdlib paths. Low risk, broad benefit.

| # | Change | Where | Impact | Effort |
|---|--------|-------|--------|--------|
| 1.1 | **Delete the Python-2 compat shim.** Inline `xrange→range`, `iteritems(d)→d.items()`, `b()/u()`, `integer_types→int`, `cPickle→pickle`. ~74 importing files. | `compat.py` + repo-wide | Med (1–3% in tight loops) + huge maintainability | M |
| 1.2 | **Set a modern Python floor** (3.9+). Update `setup.py` classifiers; delete stale `tox.ini` (py27–37) and `.travis.yml`. | `setup.py`, `tox.ini`, `.travis.yml` | enables 1.1, 1.3 | S |
| 1.3 | **Pickle protocol 5** (`pickle.HIGHEST_PROTOCOL`) for codec block writes once Py2 is gone (read-compat with old protocol-2 indexes preserved). | `codec/whoosh3.py` | Low–Med | S |
| 1.4 | Migrate packaging to `pyproject.toml` (PEP 621) while touching `setup.py`. | root | maintainability | M |

> ⚠️ Note an inconsistency to resolve: the semantic subpackage reports its own
> `__version__ = "0.1.0"` while the package is `(3,1,0)`. Unify versioning.

---

## Phase 2 — Semantic/vector quick wins (biggest latency + throughput ROI)

These are the **highest impact-per-effort** items and are pure-Python safe.

| # | Change | Where | Impact | Effort |
|---|--------|-------|--------|--------|
| 2.1 | **Run lexical + semantic search concurrently** (ThreadPoolExecutor, 2 workers) instead of sequentially — both are I/O bound and independent. | `semantic/hybrid.py` (~199–200) | **High** (~40–50% hybrid latency) | M |
| 2.2 | **Incremental BM25s indexing.** Today every `add_documents()` retokenizes the *entire* corpus. Cache per-doc tokens; only tokenize new docs. | `stores/bm25s_store.py` (~364) | **High** (50–80% bulk-index throughput) | M–L |
| 2.3 | **Query-embedding LRU cache** keyed by query string. Re-encoding the same query is 5–100 ms wasted. | `semantic/hybrid.py` (~298) | High for repeated/interactive | S |
| 2.4 | **Contiguous arrays after delete** in NumpyVectorStore (`np.ascontiguousarray`) — boolean-mask slicing leaves non-contiguous memory that slows `np.dot`. | `stores/numpy_store.py` (~242) | Low–Med | S |
| 2.5 | **Skip redundant normalization.** Don't re-`normalize_L2` embeddings that providers already normalized (add a `pre_normalized` flag / norm≈1 check). | `faiss_store.py` (~165,212), `embeddings.py` (~320 OpenAI) | Med (add throughput) | S |
| 2.6 | **Configurable over-fetch multiplier** (currently hard-coded `limit*3`); share one helper across stores. | `hybrid.py` (~189), `faiss_store.py` (~266) | Med for small-k | M |
| 2.7 | **Batch query tokenization cache** + **PgVector bulk insert** (`execute_values` in large chunks, single index build after load). | `bm25s_store.py` (~400), `pgvector_store.py` (~260) | Med–High bulk | M |

---

## Phase 3 — Lexical pure-Python wins  *(re-ranked after profiling)*

| # | Change | Where | Impact | Effort |
|---|--------|-------|--------|--------|
| 3.3 | **★ Pre-load field lengths** into an in-memory array (numpy if present) so BM25F scoring indexes by docnum instead of the per-hit column lookup via `<lambda>`. **Profile-confirmed hot** (`scoring.py:203` lambda 0.228 s cum; `doc_field_length` 126k calls/query layer). | `scoring.py` (~203–210), `whoosh3.py:420`, `reading.py:733` | **Med–High** (validated) | M |
| 3.2 | **★ Cache `.id()` across one matcher iteration**; add `__slots__` to hot matcher classes. **Profile-confirmed**: `id()` 1.14M calls, `is_active()` 1.39M calls per 450 queries. | `matching/binary.py`, `combo.py`, `codec/whoosh3.py:976–1018` | **Med** (validated) | M |
| 3.5 | **★ NEW — speed up the analysis pipeline + `word_values`.** Profiling shows indexing is dominated by `tokenizers.py:102`, `formats.py:217 word_values` (heaviest subtree, 2.45 s cum), filter `__call__`s and the per-token `acore.py:42 <genexpr>`. Reduce per-token Python overhead: avoid the generator wrapper, inline the lowercase/stop filters' hot path, reuse the `Token` more aggressively, drop Py2 indirection (Phase 1). | `analysis/tokenizers.py`, `analysis/filters.py`, `analysis/acore.py`, `formats.py` (217/231) | **High (indexing)** | M–L |
| 3.4 | **Reuse posting-block buffers** (pre-allocated arrays) in the postings writer to cut allocation churn. | `codec/whoosh3.py` (~740) | Low–Med | M |
| 3.1 | ~~Varint `ord()` removal / cache grow~~ — **DEMOTED.** Profiling shows varint/`length_to_byte` do **not** appear in the indexing top, and `delta_decode`, though called 526k×/query, is cheap in self-time. Skip unless a future profile says otherwise. | `util/varints.py`, `util/numlists.py` | Low | S |

---

## Phase 4 — Format & codec modernization

| # | Change | Where | Impact | Effort |
|---|--------|-------|--------|--------|
| 4.1 | **Replace pickle persistence for vector stores** with `.npy` (arrays) + `.json` (metadata); FAISS keeps native binary + JSON sidecar. **Security** (pickle = arbitrary code exec), portability, and speed. Add a loader that still reads legacy pickle + a deprecation warning. | `numpy_store.py`, `faiss_store.py` | **High** (safety/adoption) | M–L |
| 4.2 | **Optional zstd block compression** (`zstandard`, 2–4× faster than zlib at similar ratio); fall back to zlib when unavailable, and keep zlib read-compat. Make the level configurable. | `codec/whoosh3.py` (~79) | Med (I/O-bound indexing) | M |
| 4.3 | **PgVector binary vector format** (`psycopg2 Binary`) instead of `emb.tolist()` to cut ~1 GB/1M-vector temporary allocation on add. | `pgvector_store.py` (~256) | Med (memory + speed) | M |

---

## Phase 5 — Memory

| # | Change | Where | Impact | Effort |
|---|--------|-------|--------|--------|
| 5.1 | **Optional int8 quantization** for embeddings (4× RAM reduction, <5% recall loss) with dequant in search. 1M×768 float32 ≈ 3 GB → ~750 MB. | `embeddings.py` + stores | **High** (large corpora) | M |
| 5.2 | **De-duplicate metadata.** It's currently held in the vector store *and* the lexical index's stored fields (up to 3×). Keep it in one place; fetch lazily. | `numpy_store.py`, `faiss_store.py` | High (metadata-heavy) | M–L |
| 5.3 | **Streaming bulk add** (`stream_add_documents(iterable)`) so a 100k-doc load doesn't require all pending docs + embeddings in RAM at once. | `semantic/indexing.py` (~143) | Low–Med | M |

---

## Phase 6 — Optional native acceleration (the "stupidly fast" step-change)

Only after Phases 0–3 prove the hot loops with real profiles. **Every native
module ships with a pure-Python fallback** selected at import time
(`try: from ._fast import X except ImportError: from ._py import X`).

| # | Target | Why it's the right target | Speedup | Effort |
|---|--------|---------------------------|---------|--------|
| 6.1 | **`W3LeafMatcher.skip_to()/next()/id()`** posting-iteration loop → Cython/mypyc | **Profile #1 query hot loop** (`skip_to` top self-time; `id` 1.14M calls). Tightest inner loop in query execution. | 5–10× on the loop (≈2–5% overall, more on big result sets) | L |
| 6.2 | **Tokenizer + filter chain + `Format.word_values`** → Cython/mypyc | **Profile #1 indexing hot loop** (`tokenizers.py:102` 985k calls; `word_values` 2.45 s cum). Per-token Python overhead is the indexing bottleneck. | high on index throughput | L |
| 6.3 | varint/delta decode → Cython/numpy `cumsum` | **DEMOTED** by profiling (not in the hot path). Only if a later profile justifies it. | low | S–M |

Packaging: build extensions with `mypyc` or Cython behind an extra
(`pip install semlix[fast]`); wheels are optional, sdist always works in pure
Python. This satisfies the "optional-native, core stays pure" constraint.

---

## Phase 7 — Library-integration hardening

The other project imports semlix, so polish the seams.

- [ ] **Validate `id_field` is stored** in the schema at `HybridSearcher.__init__`
      (today a non-stored id field fails silently in `document_number`). `hybrid.py` (~342)
- [ ] **Unify the filter API:** fold `PgVectorStore.search_with_filter()` into
      `search(..., metadata_filter=...)` so it matches the `VectorStore` protocol;
      keep a deprecated wrapper.
- [ ] **Configurable FAISS distance metric** (currently hard-coded inner product;
      add L2/cosine like PgVector has). `faiss_store.py` (~105)
- [ ] **Ship type stubs / `py.typed`** for good IDE support in the consuming project.
- [ ] **Document optional-dependency matrix** and the two-engine choice (see CLAUDE.md §2)
      so integrators pick Whoosh-core vs. bm25s-core deliberately.

---

## Suggested execution order (fastest path to a visible win)

1. **Phase 0** (baseline + CI + API lock + profiling) — ✅ **done**.
2. **Phase 2.1 + 2.3 + 2.2** (parallel search, query cache, incremental BM25s) —
   biggest, safest, user-visible latency/throughput wins.
3. **Phase 1** (kill Py2 compat + fix `is`-literal bug + drop `cached-property`) —
   clears the deck, speeds the analysis loops slightly, fixes latent bugs.
4. **Phase 3.3 + 3.2** (field-length cache, `.id()` cache/`__slots__`) and
   **Phase 3.5** (analysis pipeline / `word_values`) — the **profile-validated**
   lexical wins. Then **Phase 4.1** (drop pickle, security).
5. **Phase 5** (memory) as corpus size demands.
6. **Phase 6** (native: 6.1 matcher, 6.2 analysis pipeline) last, now
   profile-justified, behind an optional `[fast]` extra with pure-Python fallback.

Re-run **both** `benchmark/bench_core.py` (→ BASELINE.md) and
`benchmark/profile_core.py` (→ PROFILE.md) after each phase and record deltas.
