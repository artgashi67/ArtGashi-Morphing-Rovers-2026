from pathlib import Path
import hashlib
import json
import shutil
import subprocess
import sys
import zipfile

# Works whether Kaggle unpacks the uploaded dataset or keeps the ZIP.
inputs = Path("/kaggle/input")
work = Path("/kaggle/working/all_mask_blends_project")
if not work.exists():
    sources = list(inputs.rglob("mask_blend_inputs/inputs.json"))
    archives = list(inputs.rglob("rover_all_mask_blends.zip"))
    if len(sources) == 1:
        shutil.copytree(sources[0].parent.parent, work)
    elif not sources and len(archives) == 1:
        work.mkdir()
        with zipfile.ZipFile(archives[0]) as archive:
            archive.extractall(work)
    else:
        raise FileNotFoundError("Attach exactly one rover-all-mask-blends dataset containing the new package.")

# Verify the uploaded snapshot before running any simulations.
manifest = json.loads((work / "package_manifest.json").read_text())
for relative, expected in manifest.items():
    if hashlib.sha256((work / relative).read_bytes()).hexdigest() != expected:
        raise RuntimeError(f"Uploaded file differs from the package: {relative}")

output = Path("/kaggle/working/all_mask_blends_results")
script = work / "searches/masks/compare_all_mask_blends.py"

# Repair the older uploaded package in its writable working copy.
# Restore routes into Record's defaultdicts so new scenarios accept x/y.
old = '        record.data = progress["routes"]'
fixed = '''        for map_index, map_routes in enumerate(progress["routes"]):
            for scenario_index, saved_route in enumerate(map_routes):
                record.data[map_index][scenario_index].update(saved_route)'''
code = script.read_text(encoding="utf-8")
if old in code:
    if code.count(old) != 1:
        raise RuntimeError("Unexpected checkpoint loader; do not apply this repair.")
    code = code.replace(old, fixed)
    script.write_text(code, encoding="utf-8")
    relative = script.relative_to(work).as_posix()
    manifest[relative] = hashlib.sha256(script.read_bytes()).hexdigest()
    (work / "package_manifest.json").write_text(json.dumps(manifest, indent=2))
    print("Fixed checkpoint route loading; saved scenarios preserved.", flush=True)
elif fixed not in code:
    raise RuntimeError("Checkpoint loader is not a recognized version.")

print("Continuing individual mask blends. CPU, one worker.", flush=True)
try:
    subprocess.run([sys.executable, "-u", str(script), "--bundle", str(work / "mask_blend_inputs"),
                    "--output", str(output)], check=True)
finally:
    # Retain downloadable checkpoints even if the run raises an exception.
    if output.exists():
        archive = shutil.make_archive(str(output), "zip", output)
        print("Download:", archive, flush=True)
