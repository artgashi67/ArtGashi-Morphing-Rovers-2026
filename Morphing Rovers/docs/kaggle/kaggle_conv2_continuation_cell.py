from pathlib import Path
import json
import shutil
import subprocess
import sys
import zipfile

# Upload rover_conv2_300_to_1000.zip as a Dataset and attach it to this notebook.
# Kaggle may unpack the ZIP automatically; both layouts work.
inputs = Path("/kaggle/input")
markers = [p for p in inputs.rglob("inputs.json") if p.parent.name == "conv2_resume_inputs"]
archives = list(inputs.rglob("rover_conv2_300_to_1000.zip"))

if len(markers) == 1:
    project = markers[0].parent.parent
elif not markers and len(archives) == 1:
    project = Path("/tmp/conv2_continuation_project")
    project.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archives[0]) as archive:
        for entry in archive.infolist():
            if not (project / entry.filename).resolve().is_relative_to(project.resolve()):
                raise ValueError("Archive contains a path outside the project.")
        archive.extractall(project)
else:
    raise FileNotFoundError(
        "Attach exactly one Dataset containing rover_conv2_300_to_1000.zip. "
        "An extracted conv2_resume_inputs folder also works. "
        f"Found {len(markers)} extracted copies and {len(archives)} ZIPs."
    )

script = project / "searches/predictive/continue_conv2_kaggle.py"
bundle = project / "conv2_resume_inputs"
output = Path("/kaggle/working/conv2_300_to_1000")

# These are TOTAL updates, continuing from 300. Keep both arms comparable.
checkpoints = [500, 750, 1000]
command = [sys.executable, "-u", str(script), "--bundle", str(bundle)]
command += ["--resume" if (output / "settings.json").exists() else "--output", str(output)]
command += ["--checkpoints", *map(str, checkpoints)]

print("Project:", project, flush=True)
print("CPU continuation from 300 to", checkpoints, flush=True)
print("Both saved Adam states are restored. Fresh starting-rover evaluations run first.", flush=True)
print("Results:", output, flush=True)
try:
    subprocess.run(command, check=True)
finally:
    # Retain an easy download even if the run stops after partial progress.
    if output.exists():
        summary_file = output / "summary.json"
        if summary_file.exists():
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            summary = json.loads(summary_file.read_text())
            fig, axes = plt.subplots(1, 2, figsize=(13, 5), layout="constrained")
            for method, label in (("fixed_cnn", "Frozen CNN control"), ("learn_conv2", "Learn conv2")):
                rows = sorted(
                    [r for r in summary["results"] if r["method"].startswith(method + "_")],
                    key=lambda r: int(r["method"].rsplit("_", 1)[1]),
                )
                steps = [int(r["method"].rsplit("_", 1)[1]) for r in rows]
                axes[0].plot(steps, [r["fitness"] for r in rows], "o-", label=label)
                axes[1].plot(steps, [r["collected"] for r in rows], "o-", label=label)
            axes[0].set(title="Fresh native-runtime fitness", xlabel="Total updates", ylabel="Fitness (lower is better)")
            axes[1].set(title="Actual sample collections", xlabel="Total updates", ylabel="Collected / 30", ylim=(0, 31))
            for axis in axes:
                axis.legend()
            fig.savefig(output / "conv2_kaggle_comparison.png", dpi=140)
            plt.close(fig)
        archive = shutil.make_archive(str(output), "zip", output)
        print("Download:", archive, flush=True)
