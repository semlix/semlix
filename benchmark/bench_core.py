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
Standalone, repeatable performance baseline for the semlix core (Whoosh) engine.

Measures the three things PERFORMANCE.md Phase 0 needs before any optimization:
  * indexing throughput   (docs/sec)
  * query latency         (p50 / p95 / p99, milliseconds)
  * peak memory           (RSS, MiB; requires psutil)

It is intentionally self-contained: it depends only on the pure-Python core
(no external search engines, no optional extras), so it runs anywhere semlix
imports. Use it to produce benchmark/BASELINE.md and to re-measure after each
optimization phase.

Usage:
    python benchmark/bench_core.py                  # full reuters dataset
    python benchmark/bench_core.py --limit 5000     # cap docs (quick run)
    python benchmark/bench_core.py --out BASELINE.md # append a markdown report
    python benchmark/bench_core.py --runs 3          # repeat query phase N times

Run it from the repo root so it can find the dataset and the src/ layout.
"""

import argparse
import gzip
import os
import shutil
import statistics
import sys
import tempfile
import time

# Allow running straight from the repo without installing.
_HERE = os.path.dirname(os.path.abspath(__file__))
_SRC = os.path.join(os.path.dirname(_HERE), "src")
if os.path.isdir(_SRC) and _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from semlix import analysis, fields, index, qparser  # noqa: E402

DATASET = os.path.join(_HERE, "reuters21578.txt.gz")

# A spread of query shapes so latency numbers aren't dominated by one pattern.
QUERIES = [
    "oil", "trade", "bank", "government",
    "oil AND prices", "trade OR export", "interest rate",
    "stock market shares", "federal reserve", "crude oil barrels",
    '"interest rates"', "compan*", "dollar NOT yen",
]


def read_documents(limit=None):
    """Yield {'id', 'headline', 'text'} dicts from the reuters dataset."""
    if not os.path.exists(DATASET):
        raise SystemExit(
            "Dataset not found: %s\n(run this from the repo root)" % DATASET
        )
    with gzip.GzipFile(DATASET) as f:
        for i, line in enumerate(f):
            if limit is not None and i >= limit:
                break
            doc_id, text = line.decode("latin1").split("\t", 1)
            yield {"id": doc_id, "headline": text[:70], "text": text}


def peak_rss_mib():
    """Return current process RSS in MiB, or None if psutil is unavailable."""
    try:
        import psutil
    except ImportError:
        return None
    return psutil.Process().memory_info().rss / (1024 * 1024)


def percentile(values, pct):
    """Nearest-rank percentile (pct in 0..100) of a list of floats."""
    if not values:
        return float("nan")
    ordered = sorted(values)
    k = max(0, min(len(ordered) - 1, int(round((pct / 100.0) * len(ordered) + 0.5)) - 1))
    return ordered[k]


def bench_index(indexdir, docs):
    """Index all docs in one writer; return (doc_count, elapsed_seconds)."""
    schema = fields.Schema(
        id=fields.ID(stored=True, unique=True),
        headline=fields.STORED,
        text=fields.TEXT(analyzer=analysis.StandardAnalyzer(), stored=True),
    )
    ix = index.create_in(indexdir, schema)
    writer = ix.writer()
    n = 0
    start = time.perf_counter()
    for doc in docs:
        writer.add_document(**doc)
        n += 1
    writer.commit()
    elapsed = time.perf_counter() - start
    ix.close()
    return n, elapsed


def bench_query(indexdir, runs):
    """Run the query set `runs` times; return per-query latencies in ms."""
    ix = index.open_dir(indexdir)
    parser = qparser.QueryParser("text", schema=ix.schema)
    parsed = [parser.parse(q) for q in QUERIES]
    latencies_ms = []
    with ix.searcher() as searcher:
        for _ in range(runs):
            for q in parsed:
                start = time.perf_counter()
                results = searcher.search(q, limit=10)
                _ = [hit["id"] for hit in results]  # force result materialization
                latencies_ms.append((time.perf_counter() - start) * 1000.0)
    ix.close()
    return latencies_ms


def format_report(meta, idx, qlat):
    n, idx_secs = idx
    dps = n / idx_secs if idx_secs else float("nan")
    lines = [
        "## semlix core baseline — %s" % meta["when"],
        "",
        "| metric | value |",
        "|---|---|",
        "| semlix version | %s |" % meta["version"],
        "| python | %s |" % meta["python"],
        "| documents indexed | %d |" % n,
        "| index time | %.2f s |" % idx_secs,
        "| **indexing throughput** | **%.0f docs/s** |" % dps,
        "| queries run | %d |" % len(qlat),
        "| query latency p50 | %.3f ms |" % percentile(qlat, 50),
        "| query latency p95 | %.3f ms |" % percentile(qlat, 95),
        "| query latency p99 | %.3f ms |" % percentile(qlat, 99),
        "| query latency mean | %.3f ms |" % statistics.fmean(qlat),
    ]
    if meta["rss"] is not None:
        lines.append("| peak RSS | %.1f MiB |" % meta["rss"])
    lines.append("")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description="semlix core performance baseline")
    ap.add_argument("--limit", type=int, default=None,
                    help="max documents to index (default: all)")
    ap.add_argument("--runs", type=int, default=3,
                    help="times to repeat the query set (default: 3)")
    ap.add_argument("--out", default=None,
                    help="append the markdown report to this file (e.g. BASELINE.md)")
    args = ap.parse_args()

    import platform
    import semlix

    indexdir = tempfile.mkdtemp(prefix="semlix_bench_")
    try:
        docs = list(read_documents(args.limit))
        print("Indexing %d documents..." % len(docs))
        idx = bench_index(indexdir, docs)
        print("Running queries (%d runs x %d queries)..." % (args.runs, len(QUERIES)))
        qlat = bench_query(indexdir, args.runs)

        meta = {
            "when": time.strftime("%Y-%m-%d %H:%M:%S"),
            "version": semlix.versionstring(),
            "python": platform.python_version(),
            "rss": peak_rss_mib(),
        }
        report = format_report(meta, idx, qlat)
        print("\n" + report)

        if args.out:
            out_path = args.out if os.path.isabs(args.out) else os.path.join(_HERE, args.out)
            with open(out_path, "a") as fh:
                fh.write(report + "\n")
            print("Appended report to %s" % out_path)
    finally:
        shutil.rmtree(indexdir, ignore_errors=True)


if __name__ == "__main__":
    main()
