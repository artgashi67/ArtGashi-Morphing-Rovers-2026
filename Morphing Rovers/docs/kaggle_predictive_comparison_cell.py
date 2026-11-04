from pathlib import Path
from datetime import datetime, timezone
import shutil
import subprocess
import sys
import zipfile

inputs = Path("/kaggle/input")
scripts = list(inputs.rglob("compare_predictive_training.py"))

if len(scripts) > 1:
    raise RuntimeError("Attach only one predictive-comparison dataset.")
elif scripts:
    script = scripts[0]
else:
    archives = list(inputs.rglob("rover_predictive_comparison.zip"))
    if len(archives) != 1:
        raise FileNotFoundError("Attach the dataset containing rover_predictive_comparison.zip.")
    project = Path("/kaggle/working/predictive_comparison_project")
    project.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archives[0]) as archive:
        archive.extractall(project)
    script = project / "searches/output/compare_predictive_training.py"

checkpoint = script.parents[2] / "checkpoint"
run_id = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%fZ")
output = Path("/kaggle/working") / f"predictive_comparison_{run_id}"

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
print("Download results:", archive_path, flush=True)
