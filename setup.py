#!python

import os.path, sys
from setuptools import setup, find_packages
from setuptools.command.test import test as TestCommand

try:
    import pytest
except ImportError:
    pytest = None

sys.path.insert(0, os.path.abspath("src"))
from semlix import versionstring


# --- Optional native acceleration ------------------------------------------
# semlix stays pure-Python by default. Set SEMLIX_COMPILE=1 at build time to
# compile a curated set of hot, mypyc-clean modules into C extensions:
#
#     SEMLIX_COMPILE=1 pip install semlix          # needs a C compiler + mypy
#     pip install "semlix[fast]"                   # pulls mypy, then set the env var
#
# If the extensions aren't built, the .py modules are imported as usual, so the
# library always works without a compiler. Keep this list to modules that pass
# mypyc cleanly (see docs/source/native.rst).
# Only modules that both compile cleanly AND pass the full test suite when
# compiled belong here. Validate any addition with a SEMLIX_COMPILE=1 build +
# the full pytest run (compiling cleanly is necessary but not sufficient — see
# docs/source/native.rst). idsets.py and numeric.py were made mypyc-safe (dropped the py2
# __nonzero__, replaced math.ceil with integer arithmetic).
NATIVE_MODULES = [
    "src/semlix/util/varints.py",
    "src/semlix/util/numeric.py",
    "src/semlix/util/text.py",
    "src/semlix/idsets.py",
    "src/semlix/automata/lev.py",
    "src/semlix/support/levenshtein.py",
]
# NOTE: the hot OO cluster (analysis/*, codec/whoosh3, matching/*) is NOT here.
# Those modules compile, but their classes are subclassed by interpreted code
# (every analyzer/tokenizer/filter in lang/, user-defined analyzers, etc.), and
# mypyc forbids "interpreted classes inheriting from compiled". Unlocking them
# needs @mypyc_attr(allow_interpreted_subclasses=True) throughout (with its own
# dispatch cost) or compiling the whole subclass tree — a larger effort tracked
# in PERFORMANCE.md. formats.py is mypyc-ready (see its __eq__) but excluded for
# now: compiled alone it shows no gain because word_values() calls back into the
# interpreted analyzer.


def _build_ext_modules():
    if os.environ.get("SEMLIX_COMPILE") != "1":
        return []
    from mypyc.build import mypycify
    return mypycify(NATIVE_MODULES, opt_level="3")


class PyTest(TestCommand):
    def finalize_options(self):
        TestCommand.finalize_options(self)
        self.test_args = []
        self.test_suite = True

    def run_tests(self):
        #import here, cause outside the eggs aren't loaded
        import pytest
        pytest.main(self.test_args)


if __name__ == "__main__":
    setup(
        name="semlix",
        version=versionstring(),
        package_dir={'': 'src'},
        packages=find_packages("src"),

        author="Alberto Ferrer",
        author_email="albertof@barrahome.org",

        description="Fast, pure-Python full text indexing, search, and spell checking library with semantic search capabilities.",
        long_description=open("README.md").read(),
        long_description_content_type="text/markdown",

        license="Two-clause BSD license",
        keywords="index search text spell semantic",
        url="https://github.com/semlix/semlix",

        zip_safe=True,
        python_requires=">=3.9",
        install_requires=[],  # pure stdlib core (functools.cached_property since 3.8)
        tests_require=['pytest'],
        extras_require={
            'semantic': [
                'numpy',  # Required for semantic search
            ],
            'semantic-full': [
                'numpy',
                'sentence-transformers',  # For SentenceTransformerProvider
                'openai',  # For OpenAIProvider
                'cohere',  # For CohereProvider
                'huggingface_hub',  # For HuggingFaceInferenceProvider
                'faiss-cpu',  # For FaissVectorStore (or faiss-gpu for GPU)
            ],
            'fast': [
                'mypy>=1.0',  # build-time: compile NATIVE_MODULES (SEMLIX_COMPILE=1)
            ],
        },
        ext_modules=_build_ext_modules(),
        cmdclass={'test': PyTest},

        classifiers=[
        "Development Status :: 5 - Production/Stable",
        "Intended Audience :: Developers",
        "License :: OSI Approved :: BSD License",
        "Natural Language :: English",
        "Operating System :: OS Independent",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",
        "Programming Language :: Python :: 3.13",
        "Topic :: Software Development :: Libraries :: Python Modules",
        "Topic :: Text Processing :: Indexing",
        ],
    )
