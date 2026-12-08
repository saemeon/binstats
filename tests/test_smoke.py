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
