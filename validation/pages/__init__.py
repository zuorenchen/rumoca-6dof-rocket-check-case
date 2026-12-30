"""Static GitHub Pages validation website generator."""

from validation.pages.build_site import build_site
from validation.pages.html_utils import DEFAULT_REPO_URL, STYLE_CSS

__all__ = ["DEFAULT_REPO_URL", "STYLE_CSS", "build_site"]
