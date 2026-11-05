from pathlib import Path
from datetime import datetime, timezone
import shutil
import subprocess
import sys
import zipfile

inputs = Path("/kaggle/input")
scripts = list(inputs.rglob("compare_predictive_learning_rates.py"))

if len(scripts) > 1:
    raise RuntimeError("Attach only one learning-rate comparison dataset.")
elif scripts:
    script = scripts[0]
else:
    archives = list(inputs.rglob("rover_learning_rate_comparison.zip"))
    if len(archives) != 1:
        raise FileNotFoundError(
            "Attach the dataset containing rover_learning_rate_comparison.zip "
            "before saving and running this notebook."
        )
    project = Path("/kaggle/working/learning_rate_project")
    project.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archives[0]) as archive:
        archive.extractall(project)
    script = project / "searches/output/compare_predictive_learning_rates.py"

checkpoint = script.parents[2] / "checkpoint"
run_id = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%fZ")
output = Path("/kaggle/working") / f"learning_rate_comparison_{run_id}"

print("Script:", script, flush=True)
print("Starting checkpoint:", checkpoint, flush=True)
print("Rates: 0.0001, 0.0003, 0.003", flush=True)
print("Results:", output, flush=True)

subprocess.run([
    sys.executable, "-u", str(script),
    "--input", str(checkpoint),
    "--output", str(output),
    "--epochs", "1000",
    "--learning-rates", "0.0001", "0.0003", "0.003",
], check=True)

archive_path = shutil.make_archive(str(output), "zip", output)
print("Finished. Download results:", archive_path, flush=True)
