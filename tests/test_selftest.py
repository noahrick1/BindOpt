"""pytest entry point for the regression gate: `pytest tests/` (or run pipeline/selftest.py directly).

selftest.py is the real test suite (mock end-to-end loop + unit checks); it needs only Python + PyYAML.
"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_selftest_passes():
    r = subprocess.run([sys.executable, str(ROOT / "pipeline" / "selftest.py")],
                       cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-2000:]
    assert "SELFTEST PASS" in r.stdout
