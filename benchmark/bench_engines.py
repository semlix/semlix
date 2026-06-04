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

"""Head-to-head: the pure-Python Whoosh core engine vs the bm25s-backed engine.

Same corpus, same schema, measured on this machine. Reports indexing throughput
and query latency for both, so you can see when the bm25s engine's native
(numpy/Rust) scoring is worth it. The bm25s engine needs `pip install bm25s
PyStemmer`.

    python benchmark/bench_engines.py --docs 20000 --query-runs 50
"""

import argparse
import gzip
import os
import shutil
import statistics
import sys
import tempfile
import time

_HERE = os.path.dirname(os.path.abspath(__file__))
_SRC = os.path.join(os.path.dirname(_HERE), "src")
if os.path.isdir(_SRC) and _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from semlix import analysis, fields  # noqa: E402

REUTERS = os.path.join(_HERE, "reuters21578.txt.gz")
QUERIES = [
    "oil", "trade", "bank government", "oil prices", "interest rate",
    "stock market shares", "federal reserve", "crude oil barrels",
    "dollar yen", "export import grain",
]


def corpus(n):
    base = []
    with gzip.GzipFile(REUTERS) as f:
        for line in f:
            base.append(line.decode("latin1").split("\t", 1)[1])
    return [{"id": u"d%d" % i, "text": base[i % len(base)]} for i in range(n)]


def schema():
    return fields.Schema(id=fields.ID(stored=True, unique=True),
                         text=fields.TEXT(analyzer=analysis.StandardAnalyzer(),
                                          stored=True))


def pct(vals, p):
    s = sorted(vals)
    return s[min(len(s) - 1, int(p / 100.0 * len(s)))]


def bench_core(docs, runs):
    from semlix import index, qparser
    d = tempfile.mkdtemp(prefix="eng_core_")
    try:
        ix = index.create_in(d, schema())
        w = ix.writer()
        t = time.perf_counter()
        for doc in docs:
            w.add_document(**doc)
        w.commit()
        idx_s = time.perf_counter() - t

        qp = qparser.QueryParser("text", schema=ix.schema)
        parsed = [qp.parse(q) for q in QUERIES]
        lat = []
        with ix.searcher() as s:
            for _ in range(runs):
                for q in parsed:
                    t = time.perf_counter()
                    r = s.search(q, limit=10)
                    _ = [h["id"] for h in r]
                    lat.append((time.perf_counter() - t) * 1000)
        ix.close()
        return idx_s, lat
    finally:
        shutil.rmtree(d, ignore_errors=True)


def bench_bm25s(docs, runs):
    from semlix.bm25 import create_bm25_index
    d = tempfile.mkdtemp(prefix="eng_bm25s_")
    try:
        ix = create_bm25_index(d, schema())
        w = ix.writer()
        t = time.perf_counter()
        for doc in docs:
            w.add_document(**doc)
        w.commit()
        idx_s = time.perf_counter() - t

        s = ix.searcher()
        lat = []
        for _ in range(runs):
            for q in QUERIES:
                t = time.perf_counter()
                r = s.search(q, limit=10)
                _ = list(r)
                lat.append((time.perf_counter() - t) * 1000)
        ix.close()
        return idx_s, lat
    finally:
        shutil.rmtree(d, ignore_errors=True)


def row(name, n, idx_s, lat):
    return ("| %s | %.0f docs/s | %.3f | %.3f | %.3f |"
            % (name, n / idx_s, pct(lat, 50), pct(lat, 95),
               statistics.fmean(lat)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--docs", type=int, default=20000)
    ap.add_argument("--query-runs", type=int, default=50)
    args = ap.parse_args()

    docs = corpus(args.docs)
    print("Corpus: %d docs. Indexing + querying each engine...\n" % args.docs)

    core = bench_core(docs, args.query_runs)
    try:
        bm = bench_bm25s(docs, args.query_runs)
    except ImportError as e:
        bm = None
        print("bm25s engine unavailable (%s). Install: pip install bm25s PyStemmer\n" % e)

    print("| engine | index throughput | query p50 (ms) | p95 (ms) | mean (ms) |")
    print("|---|---|---|---|---|")
    print(row("Whoosh core", args.docs, *core))
    if bm:
        print(row("bm25s", args.docs, *bm))


if __name__ == "__main__":
    main()
