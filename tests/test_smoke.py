import importlib.metadata
import subprocess
import sys

import binstats


def test_import():
    assert binstats.__version__ != "unknown"


def test_importing_binstats_imports_neither_the_viewer_nor_dash():
    code = "import sys; import binstats; print('binstats.viz' in sys.modules, 'dash' in sys.modules)"
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert result.stdout.strip().splitlines()[-1] == "False False"


def test_the_viz_extra_installs_pyarrow():
    # the viewer turns a pandas histogram into a Polars frame, which needs pyarrow for text columns
    needed = importlib.metadata.requires("binstats") or []
    assert any(r.startswith("pyarrow") and "viz" in r for r in needed)
