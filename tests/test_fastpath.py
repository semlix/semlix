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

"""Equivalence gate for the StandardAnalyzer indexing fast path.

The fast path in formats.py must produce byte-for-byte identical postings to the
generic token pipeline. These tests force the generic path with a trivial filter
subclass (which defeats the exact-type detection) and compare the full
word_values output for both the Frequency and Positions formats.
"""

import gzip
import os

from semlix import formats
from semlix.analysis import StandardAnalyzer, RegexTokenizer, LowercaseFilter, StopFilter


class _LowerSub(LowercaseFilter):
    """Behaves exactly like LowercaseFilter but, being a subclass, makes the
    fast-path detector (which uses exact type checks) fall back to generic."""


def _generic_equivalent():
    # Same chain as StandardAnalyzer(), but the subclassed filter blocks the
    # fast path so this exercises the original token pipeline.
    return RegexTokenizer() | _LowerSub() | StopFilter()


def _wv(fmt, value, analyzer):
    return sorted(
        (w, freq, round(weight, 6), val)
        for w, freq, weight, val in fmt.word_values(value, analyzer)
    )


EDGE_CASES = [
    u"",
    u"the a an of to",                       # all stop / sub-minsize
    u"a b cd e fgh",                          # 1-char tokens dropped by minsize
    u"the cat sat on the mat",                # stopwords interleaved
    u"test test test repeated repeated",      # repeats -> positions
    u"oil 3.141 v2.0 crude-oil under_score",  # numbers, dots, dash split, underscore
    u"Hello WORLD Hello world",               # case folding + dup
    u"café Ünïcode naïve RÉSUMÉ",             # non-ascii
    u"trailing stop the the the",            # stopwords at the end shift positions
]


def _corpus(limit=300):
    path = os.path.join(os.path.dirname(__file__), os.pardir,
                        "benchmark", "reuters21578.txt.gz")
    path = os.path.abspath(path)
    docs = list(EDGE_CASES)
    if os.path.exists(path):
        with gzip.GzipFile(path) as f:
            for i, line in enumerate(f):
                if i >= limit:
                    break
                docs.append(line.decode("latin1").split("\t", 1)[1])
    return docs


def test_fastpath_is_active_for_standard_analyzer():
    from semlix.analysis import fastpath
    std = StandardAnalyzer()
    assert fastpath.standard_spec(std) is not None
    assert fastpath.standard_spec(_generic_equivalent()) is None


def test_positions_fastpath_matches_generic():
    fmt = formats.Positions()
    std, gen = StandardAnalyzer(), _generic_equivalent()
    for text in _corpus():
        assert _wv(fmt, text, std) == _wv(fmt, text, gen), repr(text[:60])


def test_frequency_fastpath_matches_generic():
    fmt = formats.Frequency()
    std, gen = StandardAnalyzer(), _generic_equivalent()
    for text in _corpus():
        assert _wv(fmt, text, std) == _wv(fmt, text, gen), repr(text[:60])


def test_minsize_and_maxsize_respected():
    # A non-default StopFilter must still match between fast and generic paths.
    fmt = formats.Positions()
    std = RegexTokenizer() | LowercaseFilter() | StopFilter(minsize=3, maxsize=6)
    gen = RegexTokenizer() | _LowerSub() | StopFilter(minsize=3, maxsize=6)
    for text in _corpus(100):
        assert _wv(fmt, text, std) == _wv(fmt, text, gen), repr(text[:60])
