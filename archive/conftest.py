"""Make the archived modules importable as `qspec_archive` when running `pytest archive/tests`."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
for path in (HERE, HERE.parent, HERE.parent / "tests"):   # some archived tests reuse helpers from tests/
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
