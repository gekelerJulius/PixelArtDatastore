"""Every Markdown file follows docs/rules/docs.md."""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_docs_check():
    r = subprocess.run([sys.executable, str(ROOT / "docs-check.py")], check=False, capture_output=True,
                       text=True)
    assert r.returncode == 0, r.stderr
