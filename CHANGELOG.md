# Changelog

All notable changes to semlix are documented here. The format is based on
[Keep a Changelog](https://keepachangelog.com/), and the project aims to follow
semantic versioning. The single source of truth for the version is
`__version__` in `src/semlix/__init__.py`.

## [3.2.2] - 2026-07-07

Bug-fix patch.

### Fixed
- `BM25Writer.commit()` now accepts a `merge` keyword (and `**kwargs`) for
  compatibility with the core `IndexWriter`. `HybridIndexWriter` commits with
  `merge=`, so hybrid/semantic search backed by a `BM25Index` previously crashed
  at commit (`TypeError: commit() got an unexpected keyword argument 'merge'`).
  bm25s has no on-disk segments, so `merge` is accepted and ignored.

## [3.2.1] - 2026-06-04

Documentation-only patch (no code changes).

### Fixed
- README rendered with reStructuredText artifacts on PyPI (literal ``::`` and a
  stray "Maintained" heading) although it is declared as Markdown; rewritten as
  clean Markdown.
- API docs: the page documenting ``semlix.idsets`` was titled
  "support.bitvector module"; corrected to "idsets module".
- Fixed the remaining Sphinx literal-block warning (``releases/3_0.rst``); docs
  now build with zero warnings.

## [3.2.0] - 2026-06-04

A modernization + performance + tooling pass. Backward compatible for Python 3
users; **Python 2 support was removed** (it had been unmaintained for years).

### Added
- **Engine guide** (docs/source/engines.rst): measured comparison of the two lexical
  engines. On 20k docs the bm25s engine indexes ~40× faster and queries ~57×
  faster than the pure-Python core — use it for raw lexical speed / the lexical
  leg of hybrid search; use the core for its full feature set.
- **Optional native acceleration** (docs/source/native.rst): `SEMLIX_COMPILE=1` compiles a
  curated set of hot modules with mypyc; pure-Python remains the default and the
  automatic fallback (no compiler needed). `pip install semlix[fast]` pulls the
  build dep.
- **StandardAnalyzer indexing fast path**: `Frequency`/`Positions.word_values`
  use a fused tokenize+lowercase+stop+count loop for the standard analyzer
  chain; bit-for-bit identical to the generic pipeline, which is still used for
  everything else.
- **Parallel hybrid search**: `HybridSearcher.search()` runs the lexical and
  semantic searches concurrently and skips the unused side when `alpha` is 0/1.
  New `parallel=True` kwarg.
- **Query-embedding cache** in `HybridSearcher` (bounded; avoids re-embedding
  repeated queries).
- Benchmark/profiler harness (`benchmark/bench_core.py`, `profile_core.py`,
  `bench_engines.py`), a CI test workflow, and a public-API lock test.

### Changed
- **Dropped Python 2 support; require Python >= 3.9.** `compat.py` is now a thin
  Python-3 shim and the external `cached-property` dependency was removed in
  favour of stdlib `functools.cached_property`. The core install now has no
  third-party runtime dependencies.
- **Incremental BM25s indexing**: `BM25sStore` caches per-document tokens, so
  adding documents tokenizes only the new ones instead of re-tokenizing the
  whole corpus on every commit (O(N) instead of O(N·batches)).
- **Faster BM25F scoring**: a pre-bound per-field length reader
  (`IndexReader.doc_field_length_reader`) removes per-document dispatch overhead.
- `NumpyVectorStore.delete()` returns a C-contiguous array (keeps later searches
  fast).
- Packaging/CI modernized: `python_requires>=3.9`, py3.9–3.13 classifiers,
  refreshed `tox.ini`, removed the dead `pytest-pep8` config.

### Fixed
- `varint_to_int` crashed on Python 3 (`ord()` on a bytes element); also sped up
  `read_varint`.
- `BM25sStore.search`: dropped the `update_vocab` kwarg removed in bm25s 0.3.9
  and corrected query tokenization.
- `BM25sStore.search`: clamp `k` to the corpus size (previously crashed when
  asking for more results than documents).
- `codec/whoosh3.py`: `elif fixedsize is 0` → `== 0` (a `SyntaxWarning` and
  latent bug).

### Security
- `NumpyVectorStore` persistence is now pickle-free (a numpy `.npz` + JSON
  sidecar, loaded with `allow_pickle=False`), removing the arbitrary-code-
  execution risk of unpickling a shared/untrusted index. Legacy pickle stores
  still load, with a `DeprecationWarning`, and migrate on the next save.

## [3.1.0] - 2025-12-02
- High-performance BM25 engine (`bm25s`), unified BM25 + pgvector index,
  migration tools, PgVectorStore. See `docs/source/releases/3_1.rst`.

## [3.0.0] - 2025-11-27
- Rebrand from Whoosh to semlix; semantic / hybrid search layer.
  See `docs/source/releases/3_0.rst`.
