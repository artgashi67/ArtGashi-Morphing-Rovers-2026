from pathlib import Path
import hashlib
import json
import shutil
import subprocess
import sys
import zipfile

EXPECTED_MANIFEST = "42c84299ae629c57055abcba5ce91f7c7982d8e6b713d19be996b79587fc4e85"


def locate_inputs(inputs):
    manifests = [p for p in inputs.rglob("joint_package_manifest.json")
                 if hashlib.sha256(p.read_bytes()).hexdigest() == EXPECTED_MANIFEST]
    if len(manifests) == 1:
        return manifests[0].parent, None
    if len(manifests) > 1:
        raise RuntimeError("Attach only one copy of the joint-target Dataset.")
    archives = []
    for path in inputs.rglob("*.zip"):
        try:
            with zipfile.ZipFile(path) as archive:
                manifest = archive.read("joint_package_manifest.json")
                if hashlib.sha256(manifest).hexdigest() == EXPECTED_MANIFEST:
                    archives.append(path)
        except (KeyError, zipfile.BadZipFile):
            continue
    if len(archives) != 1:
        raise FileNotFoundError("Attach the Dataset containing rover_joint_target30.zip (this exact package version).")
    return None, archives[0]


def run_notebook():
    inputs = Path("/kaggle/input")
    project = Path("/kaggle/working/joint_target30_project")
    source, archive_path = locate_inputs(inputs)
    if not project.exists():
        if source:
            shutil.copytree(source, project)
        else:
            project.mkdir(parents=True)
            with zipfile.ZipFile(archive_path) as archive:
                for member in archive.infolist():
                    (project / member.filename).resolve().relative_to(project.resolve())
                archive.extractall(project)
    manifest_file = project / "joint_package_manifest.json"
    if hashlib.sha256(manifest_file.read_bytes()).hexdigest() != EXPECTED_MANIFEST:
        raise RuntimeError("The existing working project belongs to another package version.")
    manifest = json.loads(manifest_file.read_text())
    for name, expected in manifest.items():
        if hashlib.sha256((project / name).read_bytes()).hexdigest() != expected:
            raise RuntimeError(f"Package file changed: {name}")
    output = project / "results/predictive/joint_cnn_kaggle"
    script = project / "searches/predictive/joint_cnn_kaggle.py"
    print("Target: 30/30 samples and native mean fitness <= 2.10", flush=True)
    print("Results:", output, flush=True)
    try:
        subprocess.run([sys.executable, "-u", str(script), "--run-output", str(output)], check=True)
    finally:
        if output.exists():
            saved = shutil.make_archive("/kaggle/working/joint_rover_results", "zip", output)
            print("Download:", saved, flush=True)


run_notebook()
