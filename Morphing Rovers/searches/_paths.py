"""Shared paths so scripts work from VS Code, a terminal, or Kaggle."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
BASELINES = ROOT / "baselines"
RESULTS = ROOT / "results"
OUTPUT_RESULTS = RESULTS / "output"
HIDDEN_RESULTS = RESULTS / "hidden"
MASK_RESULTS = RESULTS / "masks"
PREDICTIVE_RESULTS = RESULTS / "predictive"
TEACHER_RESULTS = RESULTS / "teacher"

# Allow scripts in this folder to import the simulator from the project root.
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

