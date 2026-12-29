"""Changes to the documentation's pages while MkDocs builds them (``hooks`` in ``mkdocs.yml``)."""

import re


def on_page_content(html: str, **_: object) -> str:
    """Drop the Sphinx roles of the docstrings (``:func:``, ``:class:``, ``:data:``), which MkDocs prints as text."""
    return re.sub(r":(?:func|class|data|meth|mod|attr):(?=<code>)", "", html)
