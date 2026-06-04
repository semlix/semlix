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
Public API surface lock.

semlix is consumed by another project as an imported library, so its public
surface must not drift accidentally. These tests pin the import paths and
exported names that downstream code depends on. If you intentionally change the
public API, update this test in the same commit (and note it in a release).

See PERFORMANCE.md (Phase 0) and CLAUDE.md for the rationale.
"""

import pytest


# --- Core engine -----------------------------------------------------------

def test_core_index_imports():
    from semlix.index import create_in, open_dir, exists_in  # noqa: F401


def test_core_field_imports():
    from semlix.fields import Schema, TEXT, ID, KEYWORD, STORED, NUMERIC, DATETIME  # noqa: F401


def test_core_query_and_parser_imports():
    from semlix.qparser import QueryParser  # noqa: F401
    from semlix.query import Term, And, Or, Phrase  # noqa: F401


def test_scoring_default_is_bm25f():
    from semlix import scoring
    assert hasattr(scoring, "BM25F")


def test_versionstring():
    import semlix
    assert isinstance(semlix.versionstring(), str)
    assert semlix.__version__[:1] == (3,)


# --- Semantic / hybrid layer (needs numpy; skip if unavailable) ------------

semantic = pytest.importorskip("semlix.semantic", reason="numpy not installed")

# The exact public surface downstream imports. Keep in sync deliberately.
EXPECTED_SEMANTIC_EXPORTS = {
    "HybridSearcher",
    "HybridSearchResult",
    "HybridIndexWriter",
    "build_vector_store_from_index",
    "EmbeddingProvider",
    "SentenceTransformerProvider",
    "OpenAIProvider",
    "CohereProvider",
    "HuggingFaceInferenceProvider",
    "VectorStore",
    "VectorSearchResult",
    "NumpyVectorStore",
    "FusionMethod",
    "FusedResult",
}


def test_semantic_all_exports_present():
    missing = EXPECTED_SEMANTIC_EXPORTS - set(semantic.__all__)
    assert not missing, "semlix.semantic dropped public exports: %s" % missing


def test_semantic_exports_are_importable():
    for name in EXPECTED_SEMANTIC_EXPORTS:
        assert getattr(semantic, name) is not None


def test_fusion_methods_stable():
    names = {m.name for m in semantic.FusionMethod}
    assert {"RRF", "LINEAR", "DBSF", "RELATIVE_SCORE"} <= names


def test_numpy_vector_store_implements_protocol():
    vs = semantic.NumpyVectorStore(dimension=8)
    for method in ("add", "search", "delete", "save", "load"):
        assert hasattr(vs, method), "NumpyVectorStore missing %r" % method
    assert vs.dimension == 8
    assert vs.count == 0


def test_provider_classes_are_lazy():
    # Importing the provider class must NOT require its heavy optional dep;
    # the dep is only needed at instantiation time.
    assert semantic.SentenceTransformerProvider.__name__ == "SentenceTransformerProvider"
    assert semantic.OpenAIProvider.__name__ == "OpenAIProvider"


# --- Optional-dependency engines (bm25s / pgvector) ------------------------
# These currently raise ImportError at import time when their dep is missing.
# That is a known leaky seam tracked in PERFORMANCE.md Phase 7; for now we just
# document the contract: import succeeds iff the optional dep is installed.

def test_bm25_engine_import_contract():
    bm25s = pytest.importorskip("bm25s", reason="bm25s not installed")
    from semlix.bm25 import BM25Index  # noqa: F401


def test_unified_engine_import_contract():
    pytest.importorskip("bm25s", reason="bm25s not installed")
    pytest.importorskip("psycopg2", reason="psycopg2 not installed")
    from semlix.unified import UnifiedIndex  # noqa: F401
