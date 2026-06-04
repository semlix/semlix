# Releasing semlix

Releases are **driven by a git tag**. Pushing a version tag runs
`.github/workflows/publish.yml`, which validates the tag against the package
version, builds, publishes to PyPI (via trusted publishing / OIDC — no token),
and creates the matching GitHub Release from the changelog.

## Versioning

The single source of truth is `__version__` in `src/semlix/__init__.py`
(a tuple, e.g. `(3, 2, 0)`); `versionstring()` renders it as `"3.2.0"`.
`setup.py` reads it. Tags are the full `MAJOR.MINOR.PATCH` string (e.g. `3.2.0`).

## Steps

1. **Bump the version** in `src/semlix/__init__.py` (`__version__`).
2. **Update the changelog**: add a section to `CHANGELOG.md` and a release-notes
   page under `docs/source/releases/` (add it to `releases/index.rst`).
3. Commit to `main`:
   ```bash
   git add -A && git commit -m "Release 3.2.0"
   git push origin main
   ```
4. **Tag and push** — this triggers the release:
   ```bash
   git tag 3.2.0
   git push origin 3.2.0
   ```
5. CI (`publish.yml`) then:
   - fails fast if the tag != `versionstring()` (catches a forgotten bump),
   - builds the (pure-Python) wheel + sdist and runs `twine check`,
   - publishes to PyPI,
   - creates the GitHub Release with notes pulled from `CHANGELOG.md`.

`workflow_dispatch` is available for a manual run from the Actions tab.

## Notes

- The published wheel is **pure-Python (universal)**. The optional native build
  (`SEMLIX_COMPILE=1`, see `docs/source/native.rst`) is build-from-source only;
  no per-platform wheels are produced.
- PyPI **trusted publishing** must be configured for this repo with workflow
  file `publish.yml` and environment `pypi` (already set up for 3.0/3.1).
- Don't reuse a version number — PyPI rejects re-uploads. Bump, tag, push.
