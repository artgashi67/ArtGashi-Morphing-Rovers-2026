import json, zipfile
from pathlib import Path
root = Path.cwd()
project = root / "Morphing Rovers"
cell_path = project / "docs/kaggle_predictive_comparison_cell.py"
cell = cell_path.read_text(encoding="utf-8")
notebook = {
    "cells": [
        {"cell_type":"markdown","metadata":{},"source":[
            "# Compare longer training with own-journey training\n",
            "Attach the dataset containing rover_predictive_comparison.zip. Use CPU.\n",
            "Both methods start independently from the saved 1,000-epoch student.\n",
            "A: 1,000 additional epochs on its existing examples.\n",
            "B: 1,000 additional epochs on existing examples plus its own journey examples.\n",
            "The teacher labels examples; the student drives during collection.\n",
            "One background run executes both methods sequentially and compares fresh journeys.\n",
            "The winner may be the starting student if neither method improves fitness.\n",
            "Use Save Version -> Save & Run All, then download the results ZIP.\n"
        ]},
        {"cell_type":"code","execution_count":None,"metadata":{},"outputs":[],
         "source":cell.splitlines(keepends=True)}
    ],
    "metadata":{"kernelspec":{"display_name":"Python 3","language":"python","name":"python3"},
                "language_info":{"name":"python"}},
    "nbformat":4,"nbformat_minor":5,
}
notebook_path = project / "docs/kaggle_predictive_comparison.ipynb"
notebook_path.write_text(json.dumps(notebook,indent=2),encoding="utf-8")
checkpoint = project / "results/kaggle/predictive_all_20261104_163141_181959"
assert (checkpoint/"best_candidate.npy").read_bytes() == (checkpoint/"trained_candidate.npy").read_bytes()
files = [
    project/"morphing_udp.py",
    project/"searches/_paths.py",
    project/"searches/output/train_predictive_all_scenarios.py",
    project/"searches/output/compare_predictive_training.py",
]
files += [p for p in (project/"data").rglob("*") if p.is_file()]
archive_path = root/"kaggle/rover_predictive_comparison.zip"
with zipfile.ZipFile(archive_path,"w",zipfile.ZIP_DEFLATED) as archive:
    for path in files:
        archive.write(path,path.relative_to(project))
    for filename in ["best_candidate.npy","training_examples.npz","summary.json"]:
        archive.write(checkpoint/filename,Path("checkpoint")/filename)
with zipfile.ZipFile(archive_path) as archive:
    assert archive.testzip() is None
    assert archive.read("searches/output/compare_predictive_training.py") == files[3].read_bytes()
compile(cell, str(cell_path), "exec")
print("Created notebook:", notebook_path)
print("Created Kaggle upload:", archive_path)
print("Archive files:",len(files)+3)
