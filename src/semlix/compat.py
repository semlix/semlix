"""Python 3 compatibility aliases.

semlix targets Python 3.9+. This module used to bridge Python 2 and 3; the
Python 2 branch and the 2.5-era backfills have been removed. The names are kept
(as thin Python-3 definitions) so the ~70 modules that import from here keep
working unchanged. Prefer the plain stdlib equivalents in new code; these
aliases are slated to be inlined and this module removed (see PERFORMANCE.md
Phase 1 / 3.5).
"""

import io
import pickle  # noqa: F401  (kept for back-compat imports)
from html import escape as htmlescape
from itertools import permutations  # noqa: F401  (kept for back-compat imports)
from operator import methodcaller  # noqa: F401
from abc import abstractmethod  # noqa: F401
from pickle import dumps, loads, dump, load  # noqa: F401
from urllib.request import urlretrieve  # noqa: F401
import queue  # noqa: F401

PY3 = True

BytesIO = io.BytesIO
StringIO = io.StringIO

callable = callable
exec_ = exec
integer_types = (int,)
long_type = int
string_type = str
text_type = str
bytes_type = bytes
unichr = chr
xrange = range
next = next
izip = zip
izip_longest = __import__("itertools").zip_longest


def iteritems(o):
    return o.items()


def itervalues(o):
    return o.values()


def iterkeys(o):
    return iter(o.keys())


def b(s):
    return s.encode("latin-1")


def u(s):
    if isinstance(s, bytes):
        return s.decode("ascii")
    return s


def byte(num):
    return bytes((num,))


def zip_(*args):
    return list(zip(*args))


def with_metaclass(meta, base=object):
    return meta("_SemlixBase", (base,), {})


def memoryview_(source, offset=None, length=None):
    mv = memoryview(source)
    if offset or length:
        return mv[offset:offset + length]
    return mv


def array_tobytes(arry):
    return arry.tobytes()


def array_frombytes(arry, bs):
    return arry.frombytes(bs)
