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

"""Fast path for the most common indexing case.

When a field uses a plain ``StandardAnalyzer`` (the default
``RegexTokenizer | LowercaseFilter | StopFilter`` chain), tokenizing a document
spends most of its time creating one ``Token`` object per word and threading it
through a chain of generators. This module collapses that into a single loop
that returns ``{word: [positions]}`` (or ``{word: freq}``) directly — the exact
data ``Positions.word_values`` / ``Frequency.word_values`` need.

It is used only when the analyzer is *exactly* the standard chain and the call
uses default options (no char offsets, no kept-originals, index mode). Anything
else — stemming, custom filters, char offsets, pre-tokenized list values —
falls back to the normal token pipeline, so behaviour is unchanged. The output
is asserted bit-for-bit identical to the generic pipeline in the test suite.

A mypyc/Cython build can drop in a faster char-scanning implementation; if the
compiled module isn't present, the pure-Python versions here are used (they are
already ~1.8x faster than the generic pipeline).
"""

from semlix.analysis.tokenizers import RegexTokenizer, default_pattern
from semlix.analysis.filters import LowercaseFilter, StopFilter

_DEFAULT_FINDITER = default_pattern.finditer


def standard_spec(analyzer):
    """If ``analyzer`` is exactly ``RegexTokenizer(default, gaps=False) |
    LowercaseFilter | StopFilter(renumber=True)``, return
    ``(stops, minsize, maxsize)``; otherwise ``None``.

    Uses exact type checks (not isinstance) so a custom subclass that overrides
    behaviour never silently takes the fast path.
    """
    items = getattr(analyzer, "items", None)
    if items is None or len(items) != 3:
        return None
    tok, low, stop = items
    if type(tok) is not RegexTokenizer or tok.gaps:
        return None
    if tok.expression.pattern != default_pattern.pattern:
        return None
    if type(low) is not LowercaseFilter:
        return None
    if type(stop) is not StopFilter or not stop.renumber:
        return None
    return stop.stops, stop.min, stop.max


def _simple_kwargs(kwargs):
    # The fast path produces neither char offsets nor kept-originals, and starts
    # positions at 0. Bail out if any of those are requested. ``mode`` is fine:
    # the standard chain ignores it (only MultiFilter, absent here, uses it), and
    # indexing always passes mode="index".
    return not (kwargs.get("chars") or kwargs.get("keeporiginal")
                or kwargs.get("start_char") or kwargs.get("start_pos"))


def _py_position_terms(text, stops, minsize, maxsize):
    out = {}
    kept = 0
    first = None
    for orig, m in enumerate(_DEFAULT_FINDITER(text)):
        w = m.group(0).lower()
        ln = len(w)
        if ln < minsize or (maxsize is not None and ln > maxsize) or w in stops:
            continue
        if first is None:
            first = orig
        # StopFilter(renumber=True): first kept token keeps its original
        # position, each subsequent kept token is the previous + 1.
        p = first + kept
        lst = out.get(w)
        if lst is None:
            out[w] = [p]
        else:
            lst.append(p)
        kept += 1
    return out


def _py_count_terms(text, stops, minsize, maxsize):
    out = {}
    get = out.get
    for m in _DEFAULT_FINDITER(text):
        w = m.group(0).lower()
        ln = len(w)
        if ln >= minsize and (maxsize is None or ln <= maxsize) and w not in stops:
            out[w] = get(w, 0) + 1
    return out


# Drop in the compiled char-scanning implementation if it was built.
try:
    from semlix.analysis._cfast import position_terms as _position_terms
    from semlix.analysis._cfast import count_terms as _count_terms
    COMPILED = True
except ImportError:  # pragma: no cover - pure-Python fallback
    _position_terms = _py_position_terms
    _count_terms = _py_count_terms
    COMPILED = False


def position_terms(analyzer, value, kwargs):
    """Return ``{word: [positions]}`` for a standard-analyzer/text value, or
    ``None`` to signal the caller to use the generic pipeline."""
    if not isinstance(value, str) or not _simple_kwargs(kwargs):
        return None
    spec = standard_spec(analyzer)
    if spec is None:
        return None
    stops, minsize, maxsize = spec
    return _position_terms(value, stops, minsize, maxsize)


def count_terms(analyzer, value, kwargs):
    """Return ``{word: freq}`` for a standard-analyzer/text value, or ``None``."""
    if not isinstance(value, str) or not _simple_kwargs(kwargs):
        return None
    spec = standard_spec(analyzer)
    if spec is None:
        return None
    stops, minsize, maxsize = spec
    return _count_terms(value, stops, minsize, maxsize)
