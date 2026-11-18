"""Import, verify and optionally locally evaluate a completed conv2 Kaggle ZIP.

Uploaded source snapshots are hashed as data; they are never executed. Route
scores and collection flags are independently reconstructed for every candidate.
Only a locally evaluated and independently repeated candidate can become a new
protected local record.
"""
import argparse
import hashlib
import json
import shutil
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"predictive"))
import continue_conv2_training as continuation

pilot = continuation.pilot
ROOT = pilot.base.ROOT
PACKAGE = ROOT.parent/"kaggle/packages/rover_conv2_300_to_1000.zip"
CURRENT = ROOT/"baselines/best_conv2_continued_2_307824.npy"
save_json = pilot.save_json


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def relative(path):
    return path.relative_to(ROOT).as_posix()


def verify(folder):
    summary = json.loads((folder/"summary.json").read_text())
    settings = json.loads((folder/"settings.json").read_text())
    assert summary["complete"]
    assert all(summary[key]==value for key,value in settings.items())
    assert sha(folder/"runner_snapshot.py")==settings["runner_sha256"]
    with zipfile.ZipFile(PACKAGE) as package:
        manifest_bytes = package.read("package_manifest.json")
        assert hashlib.sha256(manifest_bytes).hexdigest()==settings["package_manifest_sha256"]
        assert hashlib.sha256(package.read("conv2_resume_inputs/inputs.json")).hexdigest()==settings["inputs_sha256"]
        manifest = json.loads(manifest_bytes)
        assert manifest["searches/predictive/continue_conv2_kaggle.py"]==settings["runner_sha256"]
        package_info = json.loads(package.read("conv2_resume_inputs/inputs.json"))
    source = np.load(pilot.SOURCE,allow_pickle=False)
    identity = pilot.base.original.identity(source)
    assert identity["source_hashes"]==package_info["source_identity"]["source_hashes"]
    checks,case_rows = {},[]
    expected = {"original_27_reference","fixed_cnn_300","learn_conv2_300"}
    expected.update(f"{method}_{update}" for method in ("fixed_cnn","learn_conv2") for update in settings["checkpoints"])
    assert {r["method"] for r in summary["results"]}==expected
    assert len(summary["results"])==len(expected)==9
    for result in summary["results"]:
        name = result["method"]
        assert all((folder/result[key]).resolve().is_relative_to(folder.resolve()) for key in ("candidate","scores","routes"))
        candidate_path = folder/result["candidate"]
        assert candidate_path.resolve().is_relative_to(folder.resolve())
        candidate = np.load(candidate_path,allow_pickle=False)
        assert candidate.shape==(19133,) and pilot.fingerprint(candidate)==result["candidate_fingerprint"]
        allowed = set(pilot.base.MODULES)
        if name.startswith("learn_conv2_"):
            allowed.add("conv2")
        if name=="original_27_reference":
            allowed=set()
        changed = pilot.validate(candidate,source,allowed)
        rows = pilot.read_scores(folder/result["scores"])
        check = pilot.verify_routes(rows,folder/result["routes"])
        assert abs(np.mean([r["fitness"] for r in rows])-result["fitness"])<1e-12
        assert sum(r["collected"] for r in rows)==result["collected"]
        if name!="original_27_reference":
            method,update = name.rsplit("_",1)
            state_path = candidate_path.parent/"training_state.pt"
            if state_path.exists():
                continuation.restore(source,method,state_path,candidate,int(update))
        checks[name] = {"routes":check,"scope_and_roundtrip_passed":True,"changed_parameters":changed}
        case_rows.extend({"method":name,**row} for row in rows)
    winner = min(summary["results"],key=lambda r:r["fitness"])
    collection = max(summary["results"],key=lambda r:(r["collected"],-r["fitness"]))
    assert winner["method"]==summary["fitness_winner"]
    assert collection["method"]==summary["collection_winner"]
    for role,selected in (("fitness",winner),("collection",collection)):
        metadata = json.loads((folder/f"best_{role}.json").read_text())
        assert metadata["method"]==selected["method"] and metadata["independent_repeat_confirmed"]
        assert np.array_equal(np.load(folder/f"best_{role}_candidate.npy",allow_pickle=False),np.load(folder/selected["candidate"],allow_pickle=False))
        assert json.loads((folder/metadata["confirmation_routes"]).read_text())==json.loads((folder/selected["routes"]).read_text())
        assert pilot.read_scores(folder/metadata["confirmation_routes"].replace("_routes.json",".csv"))==pilot.read_scores(folder/selected["scores"])
    reference = next(r for r in summary["results"] if r["method"]=="learn_conv2_300")
    before = pilot.read_scores(folder/reference["scores"])
    after = pilot.read_scores(folder/winner["scores"])
    gained = [{"map":b["map"],"scenario":b["scenario"]} for a,b in zip(before,after) if not a["collected"] and b["collected"]]
    lost = [{"map":b["map"],"scenario":b["scenario"]} for a,b in zip(before,after) if a["collected"] and not b["collected"]]
    report = {"complete":True,"kaggle_torch_version":summary["torch_version"],"kaggle_numpy_version":summary["numpy_version"],
              "results":summary["results"],"kaggle_fitness_winner":winner,"kaggle_collection_winner":collection,
              "fitness_difference_from_same_runtime_300":winner["fitness"]-reference["fitness"],
              "fitness_improvement_percent":100*(reference["fitness"]-winner["fitness"])/reference["fitness"],
              "gained_collections":gained,"lost_collections":lost,"checks":checks,
              "kaggle_evaluation_journeys":summary["new_evaluation_journeys"],
              "kaggle_confirmation_journeys":summary["confirmation_journeys"],"kaggle_minutes":summary["minutes"]}
    if (folder/"import_verification.json").exists():
        previous = json.loads((folder/"import_verification.json").read_text())
        local = previous.get("local_verification")
        if local and local["candidate_fingerprint"]==winner["candidate_fingerprint"]:
            report["local_verification"] = local
    save_json(folder/"import_verification.json",report)
    pilot.base.original.write_csv(folder/"scenario_comparison.csv",case_rows)
    return report


def local_check(folder,report):
    candidate = np.load(folder/report["kaggle_fitness_winner"]["candidate"],allow_pickle=False)
    old = np.load(CURRENT,allow_pickle=False)
    metadata = json.loads(CURRENT.with_suffix(".json").read_text())
    assert sha(CURRENT)==metadata["file_sha256"]
    previous = json.loads((ROOT/metadata["source"]).parents[3].joinpath("settings.json").read_text())
    assert pilot.base.original.identity(np.load(pilot.SOURCE,allow_pickle=False))==previous["source_identity"]
    old_rows = pilot.read_scores(ROOT/metadata["scores"])
    pilot.verify_routes(old_rows,ROOT/metadata["routes"])
    local = folder/"local_verification"
    local.mkdir(parents=True,exist_ok=True)
    identity = {"candidate_fingerprint":pilot.fingerprint(candidate),"torch_version":str(torch.__version__),
                "numpy_version":np.__version__,"source_hashes":previous["source_identity"]["source_hashes"]}
    guard = local/"settings.json"
    if guard.exists():
        assert json.loads(guard.read_text())==identity,"Local cache belongs to a different runtime"
    else:
        if (local/"first/progress.json").exists():
            verified = report.get("local_verification",{})
            assert verified.get("independent_repeat_exact")
            assert all(verified.get(key)==identity[key] for key in ("candidate_fingerprint","torch_version","numpy_version"))
        save_json(guard,identity)
    result = pilot.evaluate("kaggle_conv2_500_locally",candidate,local/"first",folder)
    repeated = pilot.evaluate("kaggle_conv2_500_locally",np.load(local/"first/candidate.npy",allow_pickle=False),local/"repeat",folder)
    assert pilot.read_scores(ROOT/result["scores"])==pilot.read_scores(ROOT/repeated["scores"])
    assert json.loads((ROOT/result["routes"]).read_text())==json.loads((ROOT/repeated["routes"]).read_text())
    result.update(torch_version=str(torch.__version__),numpy_version=np.__version__,
                  independent_repeat_exact=True,local_reference_fitness=metadata["mean_scenario_fitness"],
                  local_reference_collected=metadata["collected"])
    better_fitness = result["fitness"]<metadata["mean_scenario_fitness"]
    better_collection = (result["collected"],-result["fitness"])>(metadata["collected"],-metadata["mean_scenario_fitness"])
    if better_fitness or better_collection:
        saved = ROOT/"baselines"/(f"best_conv2_kaggle_{result['fitness']:.6f}".replace(".","_")+".npy")
        payload = (local/"first/candidate.npy").read_bytes()
        if saved.exists():
            assert saved.read_bytes()==payload
        else:
            saved.write_bytes(payload)
        save_json(saved.with_suffix(".json"),{"role":"Locally verified Kaggle-trained conv2 candidate",
                  "roles":[role for role,passed in (("fitness",better_fitness),("collection",better_collection)) if passed],
                  "source":relative(local/"first/candidate.npy"),"scores":result["scores"],"routes":result["routes"],
                  "confirmation":repeated["routes"],"candidate_fingerprint":result["candidate_fingerprint"],
                  "file_sha256":sha(saved),"mean_scenario_fitness":result["fitness"],"collected":result["collected"],
                  "confirmation_passed":True,"torch_version":str(torch.__version__),"numpy_version":np.__version__,
                  "kaggle_source":relative(folder/report["kaggle_fitness_winner"]["candidate"]),
                  "kaggle_fitness":report["kaggle_fitness_winner"]["fitness"],"known_scenarios_only":True})
        result["protected_candidate"] = relative(saved)
    assert sha(CURRENT)==metadata["file_sha256"] and np.array_equal(np.load(CURRENT,allow_pickle=False),old)
    report["local_verification"] = result
    save_json(folder/"import_verification.json",report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive",type=Path)
    parser.add_argument("--output",type=Path)
    parser.add_argument("--local-check",action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    folder = args.output or ROOT/"results/kaggle"/("conv2_300_to_1000_"+datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%fZ"))
    if folder.exists():
        assert json.loads((folder/"import_source.json").read_text())["archive_sha256"]==sha(args.archive)
    else:
        folder.mkdir(parents=True,exist_ok=False)
        with zipfile.ZipFile(args.archive) as archive:
            assert archive.testzip() is None
            for entry in archive.infolist():
                assert (folder/entry.filename).resolve().is_relative_to(folder.resolve())
            archive.extractall(folder)
        save_json(folder/"import_source.json",{"archive":str(args.archive),"archive_sha256":sha(args.archive)})
    print("Imported results:",folder,flush=True)
    report = verify(folder)
    print("Verified Kaggle winner:",report["kaggle_fitness_winner"]["fitness"],report["kaggle_fitness_winner"]["collected"],flush=True)
    if args.local_check:
        report = local_check(folder,report)
    print(json.dumps({k:v for k,v in report.items() if k in ("gained_collections","lost_collections","fitness_improvement_percent","local_verification")},indent=2),flush=True)


if __name__=="__main__":
    main()
