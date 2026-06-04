#!/usr/bin/env python3
# Copyright 2026 Alberto Ferrer. All rights reserved.
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
#    1. Redistributions of source code must retain the above copyright notice,
#       this list of conditions and the following disclaimer.
#
#    2. Redistributions in binary form must reproduce the above copyright
#       notice, this list of conditions and the following disclaimer in the
#       documentation and/or other materials provided with the distribution.
#
# THIS SOFTWARE IS PROVIDED BY ALBERTO FERRER ``AS IS'' AND ANY EXPRESS OR
# IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED WARRANTIES OF
# MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO
# EVENT SHALL ALBERTO FERRER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT,
# INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT
# LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA,
# OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF
# LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING
# NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE,
# EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
#
# The views and conclusions contained in the software and documentation are
# those of the authors and should not be interpreted as representing official
# policies, either expressed or implied, of Alberto Ferrer.

"""
cProfile-based hot-loop profiler for the semlix core (Whoosh) engine.

Phase 0 of PERFORMANCE.md asks us to confirm the *real* hot loops before
optimizing anything. This profiles two phases separately:

  1. bulk indexing
  2. query execution

...and reports the functions that own the most time (tottime) plus the heaviest
call chains (cumtime). The corpus is built from real text shipped in the repo —
the reuters dataset and the docs/source/*.rst files — and scaled up by cycling
to a target document count so the profile is volume-realistic.

Usage:
    python benchmark/profile_core.py                  # ~20k docs, query x20
    python benchmark/profile_core.py --docs 50000     # bigger index phase
    python benchmark/profile_core.py --query-runs 50  # heavier query phase
    python benchmark/profile_core.py --out PROFILE.md # write a markdown report
    python benchmark/profile_core.py --top 40         # show more rows

Run from the repo root. Depends only on the pure-Python core (no extras).
"""

import argparse
import cProfile
import gzip
import io
import os
import pstats
import re
import shutil
import sys
import tempfile
import time

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
_SRC = os.path.join(_ROOT, "src")
if os.path.isdir(_SRC) and _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from semlix import analysis, fields, index, qparser  # noqa: E402

REUTERS = os.path.join(_HERE, "reuters21578.txt.gz")
DOCS_SOURCE = os.path.join(_ROOT, "docs", "source")

QUERIES = [
    "oil", "trade", "bank", "government", "index search schema",
    "oil AND prices", "trade OR export", "analyzer stemming tokenizer",
    "query parser plugin", "vector semantic embedding", "bm25 scoring",
    '"full text"', "compan*", "dollar NOT yen", "highlight fragment results",
]


def _base_documents():
    """Yield (title, body) tuples of real text from reuters + docs/source."""
    if os.path.exists(REUTERS):
        with gzip.GzipFile(REUTERS) as f:
            for line in f:
                _id, text = line.decode("latin1").split("\t", 1)
                text = text.strip()
                if text:
                    yield (text[:70], text)

    if os.path.isdir(DOCS_SOURCE):
        for root, _dirs, files in os.walk(DOCS_SOURCE):
            for name in files:
                if not name.endswith(".rst"):
                    continue
                path = os.path.join(root, name)
                with open(path, encoding="utf-8", errors="replace") as fh:
                    raw = fh.read()
                # Split each rst into paragraph-ish chunks => more, smaller docs.
                for chunk in re.split(r"\n\s*\n", raw):
                    chunk = chunk.strip()
                    if len(chunk) > 40:
                        yield (chunk[:70].replace("\n", " "), chunk)


def build_corpus(target):
    """Return a list of `target` doc dicts, cycling the real text as needed."""
    base = list(_base_documents())
    if not base:
        raise SystemExit("No source text found (run from the repo root).")
    docs = []
    i = 0
    while len(docs) < target:
        title, body = base[i % len(base)]
        docs.append({"id": u"d%d" % i, "headline": title, "text": body})
        i += 1
    return docs


def make_index(indexdir):
    schema = fields.Schema(
        id=fields.ID(stored=True, unique=True),
        headline=fields.STORED,
        text=fields.TEXT(analyzer=analysis.StandardAnalyzer(), stored=True),
    )
    return index.create_in(indexdir, schema)


def do_index(ix, docs):
    writer = ix.writer()
    for doc in docs:
        writer.add_document(**doc)
    writer.commit()


def do_query(ix, runs):
    parser = qparser.QueryParser("text", schema=ix.schema)
    parsed = [parser.parse(q) for q in QUERIES]
    with ix.searcher() as searcher:
        for _ in range(runs):
            for q in parsed:
                results = searcher.search(q, limit=10)
                _ = [hit["id"] for hit in results]


def profile_block(label, fn):
    """Profile fn() and return (elapsed_seconds, pstats.Stats)."""
    pr = cProfile.Profile()
    start = time.perf_counter()
    pr.enable()
    fn()
    pr.disable()
    elapsed = time.perf_counter() - start
    stats = pstats.Stats(pr)
    return elapsed, stats


def top_table(stats, sort_key, top):
    """Render the top-N functions for a sort key as a markdown table."""
    buf = io.StringIO()
    stats.stream = buf
    stats.sort_stats(sort_key).print_stats(top)
    text = buf.getvalue()

    rows = []
    line_re = re.compile(
        r"^\s*(\S+)\s+(\S+)\s+(\S+)\s+(\S+)\s+(\S+)\s+(.+?):(\d+)\((.+)\)\s*$"
    )
    for line in text.splitlines():
        m = line_re.match(line)
        if not m:
            continue
        ncalls, tottime, _pc, cumtime, _pc2, filename, lineno, func = m.groups()
        loc = "%s:%s" % (os.path.basename(filename), lineno)
        rows.append((ncalls, tottime, cumtime, "%s (%s)" % (func, loc)))

    out = ["| ncalls | tottime | cumtime | function |", "|---|---|---|---|"]
    for ncalls, tottime, cumtime, func in rows:
        out.append("| %s | %s | %s | %s |" % (ncalls, tottime, cumtime, func))
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser(description="semlix core hot-loop profiler")
    ap.add_argument("--docs", type=int, default=20000, help="docs to index (default 20000)")
    ap.add_argument("--query-runs", type=int, default=20, help="times to run the query set")
    ap.add_argument("--top", type=int, default=25, help="rows per table")
    ap.add_argument("--out", default=None, help="write a markdown report here")
    args = ap.parse_args()

    import platform
    import semlix

    print("Building corpus (%d docs)..." % args.docs)
    docs = build_corpus(args.docs)

    indexdir = tempfile.mkdtemp(prefix="semlix_profile_")
    try:
        ix = make_index(indexdir)
        print("Profiling indexing...")
        idx_secs, idx_stats = profile_block("index", lambda: do_index(ix, docs))
        ix.close()

        ix = index.open_dir(indexdir)
        print("Profiling queries (%d runs x %d queries)..." % (args.query_runs, len(QUERIES)))
        q_secs, q_stats = profile_block("query", lambda: do_query(ix, args.query_runs))
        ix.close()

        n_queries = args.query_runs * len(QUERIES)
        header = [
            "# semlix core profile — %s" % time.strftime("%Y-%m-%d %H:%M:%S"),
            "",
            "- semlix %s, python %s" % (semlix.versionstring(), platform.python_version()),
            "- corpus: %d docs (reuters + docs/source, cycled)" % args.docs,
            "- index phase: %.2f s (%.0f docs/s)" % (idx_secs, args.docs / idx_secs),
            "- query phase: %.2f s for %d queries (%.3f ms/query)"
            % (q_secs, n_queries, q_secs * 1000.0 / n_queries),
            "",
            "## Indexing — top by own time (tottime)",
            "",
            top_table(idx_stats, "tottime", args.top),
            "",
            "## Querying — top by own time (tottime)",
            "",
            top_table(q_stats, "tottime", args.top),
            "",
            "## Querying — top by cumulative time (cumtime)",
            "",
            top_table(q_stats, "cumulative", args.top),
            "",
        ]
        report = "\n".join(header)
        print("\n" + report)

        if args.out:
            out_path = args.out if os.path.isabs(args.out) else os.path.join(_HERE, args.out)
            with open(out_path, "w") as fh:
                fh.write(report + "\n")
            print("Wrote profile report to %s" % out_path)
    finally:
        shutil.rmtree(indexdir, ignore_errors=True)


if __name__ == "__main__":
    main()
