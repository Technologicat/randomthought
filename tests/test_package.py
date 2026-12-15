"""The package as a whole."""

import subprocess
import sys

import randomthought

def test_version():
    assert isinstance(randomthought.__version__, str) and randomthought.__version__

def test_imports_without_tensorflow():
    # In a fresh interpreter, since this one's test session may have imported anything by now.
    code = "import sys, randomthought; print('tensorflow' in sys.modules)"
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert result.stdout.strip() == "False"
