"""Sphinx configuration for scitex-nn."""

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

project = "scitex-nn"
copyright = "2026, SciTeX Contributors"
author = "SciTeX Contributors"
release = re.search(
    r'^version = "([^"]+)"', (ROOT / "pyproject.toml").read_text(encoding="utf-8"), re.M
).group(1)

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
    "sphinx.ext.intersphinx",
    "sphinx_rtd_theme",
    "myst_parser",
    "sphinx_copybutton",
    "sphinx_autodoc_typehints",
]

autodoc_default_options = {
    "members": True,
    "member-order": "bysource",
    "undoc-members": False,
    "private-members": False,
    "imported-members": False,
    "exclude-members": "__weakref__,__init__,__dict__,__module__",
}

# Heavy/optional deps mocked so the docs build without importing the real
# (slow / GPU) libraries. ``scitex_nn`` lazily imports torch on first attribute
# access (PEP 562); mocking it keeps autodoc cheap and deterministic.
autodoc_mock_imports = [
    "torch",
    "torchvision",
    "torchaudio",
    "numpy",
    "scipy",
    "matplotlib",
    "pandas",
    "einops",
    "scitex_decorators",
    "scitex_math",
]

# Public symbols are re-exported into the ``scitex_nn`` package namespace and
# documented once there via ``automodule`` in ``api.rst``. We therefore do not
# autosummary-recurse into the private ``_*`` implementation submodules, which
# would document every class a second time and trigger duplicate-object
# warnings (fatal under ``sphinx-build -W``).
autosummary_generate = False

napoleon_google_docstring = True
napoleon_numpy_docstring = True

templates_path = ["_templates"]
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]

source_suffix = {".rst": "restructuredtext", ".md": "markdown"}

html_theme = "sphinx_rtd_theme"
html_copy_source = False
html_show_sourcelink = False
html_static_path = ["_static"]

intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable/", None),
    "scipy": ("https://docs.scipy.org/doc/scipy/", None),
    "torch": ("https://pytorch.org/docs/stable/", None),
}
