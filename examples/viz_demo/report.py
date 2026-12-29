"""A Word report of the demo cockpit's two pages, written from a script: no app runs.

Needs dash-cockpit with its extra ``report``, whose package dash-reportbuilder is not on
PyPI; with a checkout of it next to this one:
``uv pip install -e ../dash-reportbuilder "dash-cockpit[report]"``. Run
``uv run python examples/viz_demo/report.py [out.docx]`` (default: ``viz_demo_report.docx``
in the current folder). Each tile of the cockpit's start state is run for export, in
reading order; kaleido draws the figures.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # cockpit, pages, synthetic

import cockpit
from dash_cockpit import report

TITLE = "binstats.viz in a cockpit"


def write(path: Path) -> Path:
    """Write the report of both pages to ``path``."""
    backends = report.as_backends(cockpit.BACKENDS)
    recipe = report.recipe(cockpit.START, backends, title=TITLE)
    path.write_bytes(report.build_report(recipe, backends, fmt="docx"))
    return path


if __name__ == "__main__":
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("viz_demo_report.docx")
    print(write(out))
