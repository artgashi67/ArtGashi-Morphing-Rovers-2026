from datetime import datetime, timezone
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile

inputs = Path("/kaggle/input")
scripts = list(inputs.rglob("compare_waypoint_teachers.py"))
if len(scripts) > 1:
    raise RuntimeError("Attach only one waypoint-teacher dataset.")
if scripts:
    script = scripts[0]
else:
    archives = list(inputs.rglob("rover_waypoint_teacher.zip"))
    if len(archives) != 1:
        raise FileNotFoundError("Attach the dataset containing rover_waypoint_teacher.zip.")
    project = Path("/kaggle/working/waypoint_project")
    project.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archives[0]) as archive:
        archive.extractall(project)
    script = next(project.rglob("compare_waypoint_teachers.py"))

run_id = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%fZ")
output = Path("/kaggle/working") / ("waypoint_comparison_" + run_id)
print("Script:", script, flush=True)
print("Results:", output, flush=True)
print("Comparing both teachers on all 30 scenarios. CPU implementation; no training.", flush=True)
subprocess.run(
    [sys.executable, "-u", str(script),
     "--fresh-reference", "--scenario-limit", "30",
     "--replan-steps", "6", "--output", str(output)],
    check=True,
)
archive = shutil.make_archive(str(output), "zip", output)
print("Download:", archive, flush=True)
