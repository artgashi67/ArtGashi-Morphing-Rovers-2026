from pathlib import Path
import hashlib
import importlib.util
import json
import shutil
import subprocess
import sys
import zipfile

# Upload rover_steering_mission_de.zip as a Kaggle Dataset and attach it.
# Both ZIP-preserving and automatically unpacked datasets are supported.
inputs = Path("/kaggle/input")
work = Path("/kaggle/working/steering_mission_project")
if not work.exists():
    markers = list(inputs.rglob("mission_steering_inputs/inputs.json"))
    archives = list(inputs.rglob("rover_steering_mission_de.zip"))
    if len(markers) == 1:
        shutil.copytree(markers[0].parent.parent, work)
    elif not markers and len(archives) == 1:
        work.mkdir()
        with zipfile.ZipFile(archives[0]) as archive:
            archive.extractall(work)
    else:
        raise FileNotFoundError("Attach exactly one rover-steering-mission-de dataset. Expected mission_steering_inputs/inputs.json or rover_steering_mission_de.zip.")

manifest = json.loads((work / "package_manifest.json").read_text())
for relative, expected in manifest.items():
    path = work / relative
    if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise RuntimeError(f"Uploaded snapshot differs from the prepared package: {relative}")

if importlib.util.find_spec("scipy") is None:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "scipy>=1.15"])
else:
    import scipy
    if tuple(map(int, scipy.__version__.split(".")[:2])) < (1, 15):
        subprocess.check_call([sys.executable, "-m", "pip", "install", "scipy>=1.15"])

script = work / "searches/predictive/search_steering_mission_de.py"
output = Path("/kaggle/working/steering_mission_de_seed_44")
command = [sys.executable, "-u", str(script), "--bundle", str(work / "mission_steering_inputs"), "--seed", "44"]
command += ["--resume" if (output / "settings.json").exists() else "--output", str(output)]
print("CPU run: 32 objective calls maximum, plus reference tests and at most two winner confirmations.", flush=True)
try:
    subprocess.run(command, check=True)
finally:
    if output.exists():
        archive = shutil.make_archive(str(output), "zip", output)
        print("Download:", archive, flush=True)
