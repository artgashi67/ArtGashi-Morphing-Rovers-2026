from pathlib import Path
from datetime import datetime, timezone
import shutil
import subprocess
import sys
import zipfile

inputs = Path("/kaggle/input")
scripts = list(inputs.rglob("train_predictive_own_journeys.py"))

if len(scripts) > 1:
    raise RuntimeError("Attach only one dataset containing the own-journey script.")
elif scripts:
    script = scripts[0]
else:
    archives = list(inputs.rglob("rover_own_journey_round2.zip"))
    if len(archives) != 1:
        raise FileNotFoundError(
            "Attach the dataset containing rover_own_journey_round2.zip "
            "before saving and running this notebook."
        )
    project = Path("/kaggle/working/own_journey_round2_project")
    project.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archives[0]) as archive:
        archive.extractall(project)
    script = project / "searches/output/train_predictive_own_journeys.py"

checkpoint = script.parents[2] / "checkpoint"
run_id = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%fZ")
output = Path("/kaggle/working") / f"own_journey_round2_{run_id}"

print("Script:", script, flush=True)
print("Starting checkpoint:", checkpoint, flush=True)
print("Results:", output, flush=True)

subprocess.run([
    sys.executable, "-u", str(script),
    "--input", str(checkpoint),
    "--output", str(output),
    "--epochs", "1000",
    "--learning-rate", "0.001",
], check=True)

archive_path = shutil.make_archive(str(output), "zip", output)
print("Finished. Download results:", archive_path, flush=True)
