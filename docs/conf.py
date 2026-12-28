"""Sphinx configuration. Build with: python -m sphinx -W -b html docs docs/_build"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import irrephon  # noqa: E402

project = "irrephon"
author = "Wei Xie"
copyright = "2026, Wei Xie and the irrephon contributors"
version = release = irrephon.__version__
repository = "https://github.com/ai4mater/irrephon"

extensions = [
    "myst_parser",
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.napoleon",
    "sphinx.ext.mathjax",
    "sphinx.ext.viewcode",
    "docstring_math",
]
exclude_patterns = ["_build", "pypi.md"]  # pypi.md is the package description on PyPI
html_theme = "sphinx_rtd_theme"
html_theme_options = {"logo_only": True}
html_logo = "_static/irrephon-logo-dark.svg"
html_favicon = "_static/irrephon.png"
html_static_path = ["_static"]
html_css_files = ["custom.css"]
# Before MathJax (priority 500), so that the labels of the figures are typeset together with the page.
html_js_files = [("labs.js", {"defer": "defer", "priority": 400})]

myst_enable_extensions = ["dollarmath"]
myst_heading_anchors = 3

# Docstrings mark code with single backticks.
default_role = "code"
napoleon_google_docstring = False
napoleon_use_ivar = True
autodoc_member_order = "bysource"
autodoc_typehints = "none"
autodoc_default_options = {"members": True, "undoc-members": False}
autosummary_generate = True
autosummary_ignore_module_all = False
# Exported classes appear under the package and under their module.
suppress_warnings = ["ref.python"]


def link_repository(app, name, source):
    """Point links that leave docs/ to the repository, where those files are shown."""
    root = "../" * (name.count("/") + 1)
    source[0] = source[0].replace(f"]({root}", f"]({repository}/blob/main/")


def setup(app):
    app.connect("source-read", link_repository)
