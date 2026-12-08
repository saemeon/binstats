"""The demo viewer: the synthetic pages of ``pages.py`` in ``binstats.viz``.

Run ``uv run python examples/viz_demo/app.py [arrangement] [port]`` (``sidebar``,
``cockpit``, ``cockpit-docked``; 8050), then open http://127.0.0.1:8050. The environment
sets the rest: ``DEMO_HOST`` (127.0.0.1; 0.0.0.0 to serve beyond this machine),
``DEMO_PORT`` (when no port is given), ``DEMO_DEBUG`` (1: reload on changes and show
errors in the page; 0: off).
"""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # pages, synthetic, saving

import pages
import saving

from binstats.viz import build

if __name__ == "__main__":
    arrangement = sys.argv[1] if len(sys.argv) > 1 else "sidebar"
    port = (
        int(sys.argv[2])
        if len(sys.argv) > 2
        else int(os.environ.get("DEMO_PORT", "8050"))
    )
    host = os.environ.get("DEMO_HOST", "127.0.0.1")
    debug = os.environ.get("DEMO_DEBUG", "1") == "1"
    app = build(
        pages.PAGES,
        title="binstats.viz demo",
        thousands_separator="'",
        arrangement=arrangement,
        renderers=saving.renderers(),
    )
    # one request at a time: plotly builds figures with state that is not thread-safe
    app.run(host=host, port=port, debug=debug, threaded=False)
