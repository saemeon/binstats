"""The example report (``examples/viz_demo/report.py``): a Word file of both pages with an image per tile; skipped without dash-cockpit's extra report or kaleido."""

import io
import sys
from pathlib import Path

import pytest

pytest.importorskip("dash_cockpit.report")
pytest.importorskip("docx")
pytest.importorskip("kaleido")
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "examples" / "viz_demo"))

import cockpit
import docx
import report


def test_the_report_has_both_pages_and_an_image_per_tile(tmp_path):
    doc = docx.Document(io.BytesIO(report.write(tmp_path / "demo.docx").read_bytes()))
    headings = [
        (p.style.name, p.text)
        for p in doc.paragraphs
        if p.style.name.startswith("Heading")
    ]
    tiles = [n for n in cockpit.START["nodes"] if "view" in n]
    assert [t for s, t in headings if s == "Heading 1"] == [
        report.TITLE,
        "Bike rides",
        "Train delays",
    ]
    assert len([h for h in headings if h[0] == "Heading 2"]) == len(tiles)
    assert len(doc.inline_shapes) == len(tiles)
    assert "Notes" not in [t for _, t in headings]
