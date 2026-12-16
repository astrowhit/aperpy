"""Sphinx configuration. Build with: sphinx-build -W -b html docs docs/_build/html"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

project = 'aperpy'
author = 'John Weaver, Sam Cutler, Kate Whitaker, and contributors'
copyright = '2022-2026, John Weaver'

extensions = [
    'myst_parser',
    'sphinx.ext.autodoc',
    'sphinx.ext.napoleon',
    'sphinx.ext.mathjax',
    'sphinx.ext.viewcode',
    'sphinx_copybutton',
]
exclude_patterns = ['_build', 'requirements.txt']

myst_enable_extensions = ['dollarmath', 'amsmath', 'deflist', 'colon_fence']
myst_heading_anchors = 3

# The helper modules are imported to read their docstrings. They use numpy and astropy while being imported; their other
# dependencies are replaced by stand-ins, so the build does not need them. The pipeline scripts read sys.argv and the
# user's config: never document those with autodoc.
autodoc_mock_imports = [
    'abckron', 'alive_progress', 'astroquery', 'config', 'cv2', 'eazy', 'matplotlib', 'photutils', 'regions', 'scipy',
    'sedpy', 'sep', 'shapely', 'skimage', 'tqdm',
]
autodoc_typehints = 'none'
autodoc_member_order = 'bysource'

html_theme = 'furo'
html_title = 'aperpy'
html_theme_options = {
    'source_repository': 'https://github.com/astrowhit/aperpy/',
    'source_branch': 'main',
    'source_directory': 'docs/',
}
