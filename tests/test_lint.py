import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_no_dead_names():
    # the 2026-10-17 sweep found eight unused names by hand that this lists in
    # a second (todo/done/149); probes/ stays out - its F821s are exec-built
    r = subprocess.run([sys.executable, "-m", "ruff", "check", "--select", "F401,F811,F841",
                        "--output-format", "concise", "pad", "tests"],
                       cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
