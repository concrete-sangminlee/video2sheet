import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
for folder in (ROOT / "benchmarks", ROOT / "tests"):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))
