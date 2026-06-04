# semlix core profile — 2026-06-04 08:41:20

- semlix 3.1.0, python 3.12.3
- corpus: 20000 docs (reuters + docs/source, cycled)
- index phase: 8.22 s (2433 docs/s)
- query phase: 1.47 s for 450 queries (3.272 ms/query)

Reproduce: `python benchmark/profile_core.py --docs 20000 --query-runs 30 --out PROFILE.md`

---

## What this means for PERFORMANCE.md (Phase 0 conclusions)

**Query path — the audit's predictions were confirmed almost exactly:**

- The matcher inner loop dominates. `W3LeafMatcher.skip_to` (`whoosh3.py:1018`)
  is the #1 self-time function; `id()` (`whoosh3.py:979`) is called **1.14M
  times** and `is_active()` **1.39M times** for 450 queries. → validates the
  **optional-native Cython target (Phase 6.1)** and the **`.id()` caching +
  `__slots__`** win (Phase 3.2).
- Field-length lookup is real and hot: the BM25F **`<lambda>` at
  `scoring.py:203`** carries 0.228 s cumulative, and `doc_field_length` is hit
  in two layers (`whoosh3.py:420` + `reading.py:733`), 126k calls each. →
  validates **field-length pre-caching (Phase 3.3)**.
- `delta_decode` (`numlists.py:17`) is called 526k times but is cheap in
  self-time → the numpy-cumsum idea (Phase 3.1) is **low priority**; the
  per-call overhead matters more than the math.
- `bm25` math itself (`scoring.py:266`) is negligible (0.021 s) — do **not**
  optimize scoring arithmetic.

**Indexing path — reality differs from the audit; re-prioritize:**

- Indexing is dominated by the **analysis pipeline**, not varint encoding.
  `tokenizers.py:102 __call__` (985k calls), `formats.py:217 word_values`
  (0.469 s own / **2.449 s cum** — the single heaviest indexing subtree), the
  filter `__call__`s (`filters.py:294`, `filters.py:224`), and the per-token
  generator `acore.py:42 <genexpr>` (749k calls) together own most of the time.
- `varint`/`length_to_byte` **do not appear** in the indexing top — so the
  audit's "varint dominates indexing" was wrong. **De-prioritize varint work
  for indexing throughput.**
- `doc_field_length` (`whoosh3.py:420`) is, however, called **516k times during
  indexing** via column reads — worth a look.
- New indexing targets to add to the plan: the **tokenizer/filter chain** and
  **`Format.word_values`/`encode`** (`formats.py:217/231`) are the real hot
  loops. These are also good optional-native (Cython) candidates and benefit
  from removing the Py2-compat indirection (Phase 1).

**Net:** confirms Phase 6.1 (matcher) and Phase 3.3 (field-length) as the
highest-value lexical wins; adds the **analysis pipeline + `word_values`** as the
top *indexing* hot loop (was not in the original audit ranking); demotes
varint/delta micro-optimizations.

---

## Indexing — top by own time (tottime)

| ncalls | tottime | cumtime | function |
|---|---|---|---|
| 985017 | 0.475 | 0.602 | __call__ (tokenizers.py:102) |
| 516036 | 0.469 | 2.449 | word_values (formats.py:217) |
| 516036 | 0.437 | 0.956 | add_posting (whoosh3.py:688) |
| 516036 | 0.393 | 0.602 | add (writing.py:155) |
| 1 | 0.319 | 3.739 | add_postings (base.py:162) |
| 709532 | 0.288 | 1.252 | __call__ (filters.py:294) |
| 496036 | 0.282 | 0.515 | encode (formats.py:231) |
| 20000 | 0.253 | 4.107 | add_document (writing.py:725) |
| 985017 | 0.237 | 0.919 | __call__ (filters.py:224) |
| 516036 | 0.225 | 1.231 | doc_field_length (whoosh3.py:420) |
| 556036 | 0.197 | 2.783 | index (fields.py:144) |
| 496036 | 0.147 | 0.492 | get (structfile.py:320) |
| 496036 | 0.125 | 0.748 | __getitem__ (columns.py:643) |
| 749532 | 0.103 | 1.379 | <genexpr> (acore.py:42) |

## Querying — top by own time (tottime)

| ncalls | tottime | cumtime | function |
|---|---|---|---|
| 98520 | 0.153 | 0.387 | skip_to (whoosh3.py:1018) |
| 1391310 | 0.072 | 0.072 | is_active (whoosh3.py:976) |
| 20880/12870 | 0.066 | 0.502 | _find_next (binary.py:469) |
| 114930 | 0.063 | 0.669 | matches (collectors.py:376) |
| 126720 | 0.063 | 0.350 | score (scoring.py:209) |
| 1142580 | 0.060 | 0.278 | id (whoosh3.py:979) |
| 126720 | 0.060 | 0.181 | doc_field_length (whoosh3.py:420) |
| 153638 | 0.035 | 0.035 | get (structfile.py:367) |
| 114480 | 0.034 | 0.468 | collect (collectors.py:365) |
| 126720 | 0.032 | 0.093 | __getitem__ (columns.py:643) |
| 480510 | 0.031 | 0.036 | next (whoosh3.py:1006) |
| 126720 | 0.026 | 0.207 | doc_field_length (reading.py:733) |
| 4530 | 0.026 | 0.218 | _read_ids (whoosh3.py:1083) |
| 136380 | 0.025 | 0.046 | _score (scoring.py:330) |
| 450 | 0.024 | 1.161 | collect_matches (collectors.py:205) |
| 126720 | 0.024 | 0.051 | __getitem__ (columns.py:375) |
| 526740 | 0.024 | 0.024 | delta_decode (numlists.py:17) |
| 114480 | 0.022 | 0.030 | _collect (collectors.py:461) |
| 136380 | 0.021 | 0.021 | bm25 (scoring.py:266) |
| 31890 | 0.021 | 0.033 | next (binary.py:194) |

## Querying — top by cumulative time (cumtime)

| ncalls | tottime | cumtime | function |
|---|---|---|---|
| 1 | 0.001 | 1.472 | <lambda> (profile_core.py:182) |
| 1 | 0.004 | 1.472 | do_query (profile_core.py:112) |
| 450 | 0.001 | 1.417 | search (searching.py:731) |
| 450 | 0.000 | 1.411 | search_with_collector (searching.py:789) |
| 450 | 0.001 | 1.410 | run (collectors.py:139) |
| 450 | 0.024 | 1.161 | collect_matches (collectors.py:205) |
| 114930 | 0.063 | 0.669 | matches (collectors.py:376) |
| 20880/12870 | 0.066 | 0.502 | _find_next (binary.py:469) |
| 114480 | 0.034 | 0.468 | collect (collectors.py:365) |
| 12480/11640 | 0.007 | 0.387 | next (binary.py:550) |
| 98520 | 0.153 | 0.387 | skip_to (whoosh3.py:1018) |
| 126720 | 0.020 | 0.371 | score (mcore.py:620) |
| 126720 | 0.063 | 0.350 | score (scoring.py:209) |
| 1142580 | 0.060 | 0.278 | id (whoosh3.py:979) |
| 9090 | 0.008 | 0.267 | skip_to (binary.py:500) |
| 450 | 0.000 | 0.248 | set_subsearcher (collectors.py:148) |
| 126720 | 0.021 | 0.228 | <lambda> (scoring.py:203) |
| 360/300 | 0.000 | 0.228 | matcher (compound.py:199) |
| 300 | 0.001 | 0.227 | _tree_matcher (compound.py:218) |
| 240 | 0.000 | 0.219 | _matcher (compound.py:265) |
| 4530 | 0.026 | 0.218 | _read_ids (whoosh3.py:1083) |
| 126720 | 0.026 | 0.207 | doc_field_length (reading.py:733) |

