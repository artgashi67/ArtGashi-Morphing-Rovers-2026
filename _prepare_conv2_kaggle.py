import copy
import json
import shutil
import sys
import zipfile
from pathlib import Path

root = Path(__file__).resolve().parent/"Morphing Rovers"
package = root.parent/"kaggle/packages/rover_conv2_300_to_1000.zip"
setup = root/"results/predictive/conv2_kaggle_setup_20261116"
setup.mkdir(parents=True,exist_ok=False)
project = setup/"extracted_project";project.mkdir()
with zipfile.ZipFile(package) as archive:
    for entry in archive.infolist():
        assert (project/entry.filename).resolve().is_relative_to(project.resolve())
    archive.extractall(project)
sys.path.insert(0,str(project/"searches/predictive"))
import continue_conv2_kaggle as run
import numpy as np
import torch
torch.set_num_threads(1)
bundle = project/"conv2_resume_inputs"
info,source,data,views,checks = run.validate_bundle(bundle,setup/"cache")
schedule = run.pilot.make_schedule(data,302,16,8)
assert json.loads(json.dumps(schedule[:300]))==json.loads((bundle/"schedule_300.json").read_text())

# Exercise real gradient updates and interruption recovery without new journeys.
real_evaluate = run.evaluate
calls = []
def observe_export(name,candidate,folder,output):
    assert np.array_equal(candidate,np.asarray(run.pilot.Rover(candidate.copy()).chromosome))
    calls.append(name)
    return {"method":name}
run.evaluate = observe_export
try:
    for method in run.METHODS:
        run.train(method,bundle,source,data,views,schedule,[301,302],setup/"smoke",False)
        checkpoint = setup/"smoke/cnn"/method/"update_302"
        before = (checkpoint/"candidate.npy").read_bytes()
        (checkpoint/"candidate.npy").unlink()
        run.train(method,bundle,source,data,views,schedule,[301,302],setup/"smoke",True)
        assert (checkpoint/"candidate.npy").read_bytes()==before
finally:
    run.evaluate = real_evaluate
proof = {"package_sha256":run.sha(package),"package_megabytes":package.stat().st_size/1e6,
         "all_package_manifest_hashes_passed":True,"terrain_reconstruction_bit_exact_for_all_20859_views":True,
         "saved_300_update_models_and_adam_verified":checks,"batch_schedule_prefix_matches":True,
         "two_actual_optimizer_updates_per_arm_passed":True,"interrupted_checkpoint_recovery_passed":True,
         "new_simulator_journeys":0,"scope":"Local portable-package and resume verification; Kaggle job has not run"}
run.save_json(setup/"verification.json",proof)

cell = root/"docs/kaggle/kaggle_conv2_continuation_cell.py"
compile(cell.read_text(encoding="utf-8"),str(cell),"exec")
notebook = {"cells":[{"cell_type":"markdown","metadata":{},"source":[
    "# Conv2 training continuation\n","Attach the Dataset containing `rover_conv2_300_to_1000.zip`.\n",
    "Continue both saved model/Adam states from 300 updates to 500, 750 and 1,000.\n",
    "Use CPU and Save Version → Save & Run All. Fresh runtime controls run first.\n",
    "Download `conv2_300_to_1000.zip` from notebook outputs after completion.\n"]},
    {"cell_type":"code","execution_count":None,"metadata":{},"outputs":[],"source":cell.read_text(encoding="utf-8").splitlines(keepends=True)}],
    "metadata":{"kernelspec":{"display_name":"Python 3","language":"python","name":"python3"},"language_info":{"name":"python"}},
    "nbformat":4,"nbformat_minor":5}
notebook_path = cell.with_name("kaggle_conv2_continuation.ipynb")
notebook_path.write_text(json.dumps(notebook,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
assert "".join(json.loads(notebook_path.read_text(encoding="utf-8"))["cells"][1]["source"])==cell.read_text(encoding="utf-8")

vault = root/"docs/Obsidian - Morphing Rovers"
title = "56 - Continue conv2 on Kaggle"
note = f"""---
type: experiment
tags: [rovers/experiment]
method: Background continuation of saved conv2 and matched control
platform: Kaggle CPU
status: prepared
outcome: Package verified locally; Kaggle results pending.
---

# {title}

[[00 - Start here|Project home]] · [[55 - Continue conv2 training with saved Adam state]]

## Starting point

Our verified local saved-NN record remains **2.307824 fitness / 27 collections**.
This note describes the next prepared experiment. It has not run on Kaggle yet.

Both the frozen-CNN control and conv2 model resume from their own **300-update
network and Adam states**. The original seeded batch schedule continues at 301.
Checkpoints are **500, 750 and 1,000 total updates**. Learning rate is unchanged
at 0.0001. The same examples, labels and 16-step windows are used.

The package is **{proof['package_megabytes']:.1f} MB**. It contains the maps,
recorded training data, both model/optimizer states, simulator and source code.
Terrain views are rebuilt from the maps and recorded positions using a float32
lookup table. Complete hashes verify exact reconstruction of all **20,859**
original 89-by-89 views, so hundreds of megabytes need not be uploaded.

## Fair comparison in a different runtime

Fresh native evaluations of the original 27-collection reference and both
300-update starting models run first. Local scores are retained as history and
excluded from winner selection. Each new checkpoint drives all 30 native
scenarios. The selected fitness and collection winners receive independent
save/load repeats. At most **330 scenario journeys** run in total.

Every checkpoint is kept. The best candidate files update after each completed
evaluation. A rolling model/Adam state is also saved every 50 updates. Resume
requires the same package, runtime and settings. This is optimization on the
30 known scenarios, not a test on unseen terrain.

## Run it

1. Upload `kaggle/packages/rover_conv2_300_to_1000.zip` as a Dataset named
   **rover-conv2-continuation** and attach it to a notebook.
2. Import `docs/kaggle/kaggle_conv2_continuation.ipynb`, or paste the companion
   `kaggle_conv2_continuation_cell.py` into one code cell.
3. Choose CPU / no accelerator, then **Save Version → Save & Run All**.
4. Download **conv2_300_to_1000.zip** from the completed notebook's outputs.

The launcher accepts either the uploaded ZIP or Kaggle's automatically extracted
folders. It writes scores, plots, candidates and all optimizer checkpoints to
`/kaggle/working/conv2_300_to_1000/` and creates a result ZIP.

## Local checks already completed

- All upload-manifest hashes and saved model/optimizer identities pass.
- All reconstructed terrain arrays match the original complete hashes.
- Both models perform two real optimizer updates from 300, retaining counters.
- An interrupted checkpoint is recovered exactly from the rolling Adam state.
- Notebook JSON and the pasteable launcher contain identical Python code.
- No full simulator journeys were rerun for package preparation.

[[conv2_kaggle_setup.json|Package verification]]

## Results

Pending Kaggle execution. Keep the verified local **2.307824 / 27** rover.
"""
(vault/"Experiments"/(title+".md")).write_text(note,encoding="utf-8")
shutil.copyfile(setup/"verification.json",vault/"Attachments/conv2_kaggle_setup.json")
home_path = vault/"00 - Start here.md"
home = home_path.read_text(encoding="utf-8")
start,end = home.index("## Right now"),home.index("## Experiment register")
home = home[:start]+f"## Right now\n\n[[{title}|Kaggle continuation prepared and verified locally]].\nCheckpoints: 500, 750 and 1,000 total updates. Kaggle results are pending.\nThe verified local record remains **2.307824 / 27**; see [[55 - Continue conv2 training with saved Adam state]].\n\n"+home[end:]
home = home.replace("## Understand the pieces",f"| Kaggle conv2 continuation | Package verified; 500/750/1000-update results pending | [[{title}]] |\n\n## Understand the pieces",1)
home_path.write_text(home,encoding="utf-8")
path = vault/"Project map.canvas"
canvas = json.loads(path.read_text(encoding="utf-8"));before=copy.deepcopy(canvas)
bottom = max(n["y"]+n["height"] for n in canvas["nodes"])
assert not any(n["id"]=="conv2_kaggle_pending" for n in canvas["nodes"])
canvas["nodes"].append({"id":"conv2_kaggle_pending","type":"file","file":f"Experiments/{title}.md","x":110,"y":bottom+150,"width":1800,"height":750,"color":"3"})
canvas["edges"].append({"id":"conv2_continuation_to_kaggle","fromNode":"conv2_continuation","fromSide":"bottom","toNode":"conv2_kaggle_pending","toSide":"top","label":"Continue saved Adam states to 500/750/1000; Kaggle results pending"})
next(n for n in canvas["nodes"] if n["id"]=="current_decision")["text"] = "Verified local NN: 2.307824 / 27.\nKaggle continuation package prepared and checked.\nContinue both saved Adam states from 300 to 500/750/1000 updates.\nKaggle results pending; current record is unchanged.\nSee experiments 55 and 56."
for old in before["nodes"]:
    new=next(n for n in canvas["nodes"] if n["id"]==old["id"])
    assert all(new[k]==old[k] for k in ("x","y","width","height"))
    assert new==old or old["id"]=="current_decision"
assert canvas["edges"][:len(before["edges"])]==before["edges"]
compact=lambda items:",\n\t\t".join(json.dumps(item,ensure_ascii=False,separators=(",",":")) for item in items)
path.write_text('{\n\t"nodes":[\n\t\t'+compact(canvas["nodes"])+ '\n\t],\n\t"edges":[\n\t\t'+compact(canvas["edges"])+ '\n\t]\n}\n',encoding="utf-8")
for path,text in ((root/"searches/README.md","\n`predictive/continue_conv2_kaggle.py` builds a self-contained upload package and\ncontinues both 300-update model/Adam states to 500/750/1000 on CPU. Terrain arrays\nare rebuilt losslessly from maps/positions, with complete original hash checks.\nFresh runtime controls, saved checkpoints, rolling-state recovery, independent\nwinner repeats and best-candidate tracking are included. See\n`docs/guides/conv2_kaggle_continuation.md` and prepared experiment 56.\n"),
                  (root.parent/"kaggle/README.md","\nConv2 continuation: upload `packages/rover_conv2_300_to_1000.zip` as Dataset\n`rover-conv2-continuation`, then import\n`Morphing Rovers/docs/kaggle/kaggle_conv2_continuation.ipynb`.\nCPU; Save Version > Save & Run All. Saved Adam states continue from 300 to\n500/750/1000 updates. Package checks pass locally; Kaggle results pending.\n")):
    with path.open("a",encoding="utf-8") as stream:
        stream.write(text)
readme_path=root/"README.md"
readme=readme_path.read_text(encoding="utf-8")
readme=readme.replace("| Continue saved conv2 and control models with Adam state", "| Continue conv2 on Kaggle from update 300 | `docs/guides/conv2_kaggle_continuation.md` |\n| Continue saved conv2 and control models with Adam state",1)
readme_path.write_text(readme,encoding="utf-8")
(setup/"prepare_snapshot.py").write_bytes(Path(__file__).read_bytes())
export=root/"docs/exports/Morphing Rovers Obsidian.zip"
with zipfile.ZipFile(export,"w",compression=zipfile.ZIP_DEFLATED) as archive:
    for path in sorted(vault.rglob("*")):
        if path.is_file():
            archive.write(path,Path(vault.name)/path.relative_to(vault))
with zipfile.ZipFile(export) as archive:
    assert archive.testzip() is None
print(json.dumps(proof,indent=2))
print("NOTEBOOK:",notebook_path)
