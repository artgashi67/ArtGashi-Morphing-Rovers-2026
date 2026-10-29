"""Shared paths so scripts work from VS Code, a terminal, or Kaggle."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
BASELINES = ROOT / "baselines"
RESULTS = ROOT / "results"

# Allow scripts in this folder to import the simulator from the project root.
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

