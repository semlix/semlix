# Optional native acceleration (mypyc)

semlix is **pure-Python by default** — it installs and runs with no compiler.
For extra speed you can compile a curated set of hot, type-clean modules to C
extensions with [mypyc](https://mypyc.readthedocs.io/). This is the
"optional-native, pure-Python core" model: if the compiled `.so` files aren't
built, the `.py` modules are imported exactly as before, so the library always
works.

## Building the fast extras

Needs a C compiler and `mypy` (which ships mypyc):

```bash
pip install "semlix[fast]"          # pulls mypy (build-time dep)
SEMLIX_COMPILE=1 pip install .      # compile NATIVE_MODULES into .so

# or, for local dev against a checkout:
SEMLIX_COMPILE=1 python setup.py build_ext --inplace
```

When `SEMLIX_COMPILE` is unset (the default), `setup.py` builds no extensions
and you get the normal pure-Python package.

Verify which modules are compiled:

```python
import semlix.util.varints as v
print(v.__file__.endswith(".so"))   # True if the native build is active
```

## Which modules are compiled

See `NATIVE_MODULES` in `setup.py`. Current set (all verified to pass the full
test suite when compiled):

- `semlix/util/varints.py`
- `semlix/util/text.py`
- `semlix/automata/lev.py` (Levenshtein automaton — fuzzy search)
- `semlix/support/levenshtein.py` (edit distance — spelling/fuzzy)

Current gains are **modest** (~1.1–1.2× on these leaf operations); they are the
foundation. The large wins live in the hot indexing/query cluster
(`formats.py`, `codec/whoosh3.py`, the analysis pipeline) — see PERFORMANCE.md.

## Adding a module

mypyc is stricter than CPython: a module can compile cleanly yet **behave
differently** when compiled. So every addition must be validated against the
full suite, not just the compiler:

1. Add the path to `NATIVE_MODULES` in `setup.py`.
2. `SEMLIX_COMPILE=1 python setup.py build_ext --inplace`
3. `pytest tests/` — **must stay green with the `.so` present.**
4. If anything fails, remove it. Known offenders so far:
   - `idsets.py` — a Python-2 `__nonzero__` method and an `array` interaction.
   - `numeric.py` — a `math.ceil` interaction under mypyc.
   Both compile without type errors but change behavior when compiled.

Build artifacts (`*.so`, `build/`, generated `*.c`) are gitignored — never
commit them.
```
