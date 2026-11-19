"""Portable joint-mask / CNN-steering comparison with fresh runtime references."""
import argparse
import hashlib
import io
import json
import sys
import zipfile
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]


def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def save_json(path,value):path.write_text(json.dumps(value,indent=2)+"\n",encoding="utf-8")


def make_package(args):
    import numpy as np
    source_path=args.source.resolve()
    source=np.load(source_path,allow_pickle=False)
    assert source.shape==(19133,)
    payload={}
    for path in [ROOT/"morphing_udp.py",ROOT/"docs/project_target.json",*sorted((ROOT/"data").rglob("*")),*sorted((ROOT/"searches").rglob("*.py"))]:
        if path.is_file():payload[path.relative_to(ROOT).as_posix()]=path.read_bytes()
    payload["joint_inputs/source.npy"]=source_path.read_bytes()
    candidates=[]
    for i,path in enumerate(args.mask_candidates,1):
        path=path.resolve();candidate=np.load(path,allow_pickle=False)
        assert np.array_equal(candidate[484:],source[484:])
        assert np.isfinite(candidate).all() and np.all(abs(candidate[:-7])<=100)
        assert np.all(candidate[[60,181,302,423]]>0)
        name=f"joint_inputs/masks_{i}.npy";payload[name]=path.read_bytes()
        candidates.append({"file":name,"local_source":path.relative_to(ROOT).as_posix()})
    references=[]
    for i,path in enumerate(args.references,1):
        path=path.resolve();name=f"joint_inputs/reference_{i}.npy";payload[name]=path.read_bytes()
        references.append({"file":name,"local_source":path.relative_to(ROOT).as_posix()})
    info={"schema":1,"source":"joint_inputs/source.npy","source_local_path":source_path.relative_to(ROOT).as_posix(),
          "masks":candidates,"references":references,"checkpoints":[100,300,500],"learn_conv2":True,
          "target":json.loads((ROOT/"docs/project_target.json").read_text()),
          "note":"Fresh baseline and examples in execution runtime. No local score caches or credentials included."}
    payload["joint_inputs/info.json"]=json.dumps(info,indent=2).encode()
    manifest={name:hashlib.sha256(value).hexdigest() for name,value in payload.items()}
    destination=args.make_package.resolve()
    assert not destination.exists(),"Existing snapshot preserved; choose another package name"
    destination.parent.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(destination,"w",zipfile.ZIP_DEFLATED) as archive:
        for name,value in payload.items():archive.writestr(name,value)
        archive.writestr("joint_package_manifest.json",json.dumps(manifest,indent=2))
    with zipfile.ZipFile(destination) as archive:assert archive.testzip() is None
    print(json.dumps({"package":str(destination),"bytes":destination.stat().st_size,
                      "sha256":digest(destination),"manifest_sha256":hashlib.sha256(json.dumps(manifest,indent=2).encode()).hexdigest()},indent=2))


def run(args):
    import numpy as np
    import torch
    torch.set_num_threads(1)
    sys.path[:0]=[str(ROOT/"searches"),str(ROOT/"searches/masks"),str(ROOT/"searches/predictive")]
    import adapt_steering_to_masks as adapt
    import compare_convolutions_and_morph_requests as pilot
    from compare_all_mask_blends import fingerprint,read_scores
    from morphing_udp import Rover,udp
    manifest=json.loads((ROOT/"joint_package_manifest.json").read_text())
    assert all(digest(ROOT/name)==expected for name,expected in manifest.items()),"Package changed"
    info=json.loads((ROOT/"joint_inputs/info.json").read_text())
    source_path=ROOT/info["source"];source=np.load(source_path,allow_pickle=False)
    masks=[(ROOT/row["file"],np.load(ROOT/row["file"],allow_pickle=False)) for row in info["masks"]]
    for _,candidate in masks:
        assert np.array_equal(candidate[484:],source[484:])
        assert np.array_equal(candidate,np.asarray(Rover(candidate.copy()).chromosome))
    output=(args.run_output or ROOT/"results/predictive/joint_cnn_kaggle").resolve()
    output.relative_to(ROOT)  # Native result helpers store paths relative to this project.
    output.mkdir(parents=True,exist_ok=True)
    identity={"manifest_sha256":digest(ROOT/"joint_package_manifest.json"),"torch_version":str(torch.__version__),
              "numpy_version":np.__version__,"source_fingerprint":fingerprint(source)}
    guard=output/"execution_identity.json"
    if guard.exists():assert json.loads(guard.read_text())==identity,"Resume runtime or package changed"
    else:save_json(guard,identity)
    if args.check_only:
        checks=[]
        if not args.audit_data:raise ValueError("--check-only requires an existing native training_examples.npz for the mechanics audit")
        data_path=args.audit_data.resolve()
        with np.load(data_path,allow_pickle=False) as saved:data={k:saved[k].copy() for k in saved.files}
        audit_candidate=np.load(data_path.parent/"candidate.npy",allow_pickle=False)
        assert np.array_equal(audit_candidate[484:],source[484:]),"Audit observations use another NN"
        rng=np.random.default_rng(44)
        design=[(int(rng.integers(30)),float(rng.random())) for _ in range(8)]
        for name,candidate in [("source",source)]+[(f"mask_{i+1}",c) for i,(_,c) in enumerate(masks)]:
            model=pilot.Student(Rover(candidate.copy()).Control,"learn_conv2")
            folder=output/f"audit_{name}";folder.mkdir(exist_ok=True)
            adapt.training_audit(candidate,data,model,folder)
            batch=adapt.batch_at(data,design,images=True)
            optimizer=torch.optim.Adam(model.trainable(),lr=.0001)
            before=model.conv2.weight.detach().clone()
            norms=None
            for _ in range(2):
                raw=adapt.predictions(model,batch);loss=((raw-batch[3]).square()*batch[4]).sum()
                optimizer.zero_grad();loss.backward()
                assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.trainable())
                norms=float(model.conv2.weight.grad.norm());assert norms>0
                torch.nn.utils.clip_grad_norm_(model.trainable(),1.,error_if_nonfinite=True);optimizer.step()
                with torch.no_grad():
                    for p in model.trainable():p.clamp_(-100,100)
            assert not torch.equal(before,model.conv2.weight)
            exported,changes=pilot.export(candidate,model)
            restored=pilot.Student(Rover(exported.copy()).Control,"learn_conv2")
            with torch.no_grad():assert torch.equal(adapt.predictions(model,batch),adapt.predictions(restored,batch))
            checks.append({"arm":name,"real_optimizer_updates":2,"conv2_gradient_norm":norms,
                           "changed_parameters":changes,"exported_predictions_exact":True})
        save_json(output/"setup_check.json",{"checks":checks,"no_new_mission_journeys":True,
                  "audit_data":str(data_path),"note":"Mechanics audit uses native observations of the same NN. No performance claim for new forms."})
        print("CNN reconstruction, gradients, two real updates, scope and exact exported predictions passed.",flush=True)
        return
    study=output/"study"
    # This observation pass also becomes the original-mask control's data, avoiding a duplicate replay.
    rows,_=adapt.collect(source,output/"fresh_reference")
    reference=adapt.result_from_collection("fresh_source_reference",source,output/"fresh_reference",rows)
    save_json(source_path.with_suffix(".json"),{"role":"Fresh reference in execution runtime","source":info["source"],
              "candidate_fingerprint":fingerprint(source),"file_sha256":digest(source_path),"scores":reference["scores"],
              "routes":reference["routes"],"mean_scenario_fitness":reference["fitness"],"collected":reference["collected"],
              "torch_version":str(torch.__version__),"numpy_version":np.__version__})
    external=[]
    proposed={fingerprint(source),*(fingerprint(c) for _,c in masks)}
    for i,row in enumerate(info["references"],1):
        candidate=np.load(ROOT/row["file"],allow_pickle=False)
        if fingerprint(candidate) not in proposed:
            external.append(pilot.evaluate(f"previous_reference_{i}",candidate,output/f"previous_reference_{i}",output))
    argv=[str(Path(adapt.__file__)),"--source",str(source_path),"--mask-candidates",*[str(p) for p,_ in masks],
          "--learn-conv2","--checkpoints",*[str(n) for n in info["checkpoints"]],
          "--control-observations",str(output/"fresh_reference"),
          "--resume" if (study/"settings.json").exists() else "--output",str(study)]
    original_argv=sys.argv;sys.argv=argv
    try:adapt.main()
    finally:sys.argv=original_argv
    summary=json.loads((study/"summary.json").read_text())
    results=summary["results"]+external
    collection=max(results,key=lambda r:(r["collected"],-r["fitness"]))
    fitness=min(results,key=lambda r:r["fitness"])
    confirmations={}
    for role,row in (("collection",collection),("fitness",fitness)):
        key=row["candidate_fingerprint"]
        candidate=np.load(ROOT/row["candidate"],allow_pickle=False)
        repeated=summary["confirmations"].get(key) or confirmations.get(key)
        if repeated is None:repeated=pilot.evaluate(row["method"],candidate,output/"confirmations"/row["method"],output)
        assert read_scores(ROOT/row["scores"])==read_scores(ROOT/repeated["scores"])
        assert json.loads((ROOT/row["routes"]).read_text())==json.loads((ROOT/repeated["routes"]).read_text())
        confirmations[key]=repeated
        np.save(output/f"best_{role}_candidate.npy",candidate)
    met=collection["collected"]==30 and collection["fitness"]<=info["target"]["maximum_mean_fitness"]
    public=None
    if met:
        public=float(udp.fitness(np.load(output/"best_collection_candidate.npy",allow_pickle=False))[0])
        assert public<=info["target"]["maximum_mean_fitness"] and abs(public-collection["fitness"])<2e-5
    save_json(output/"summary.json",{"complete":True,"target_met":met,"target":info["target"],"identity":identity,
              "results":results,"collection_winner":collection,"fitness_winner":fitness,"confirmations":confirmations,
              "public_fitness_if_target_met":public,"note":"Fresh runtime references; source and proposed-mask models also learn conv2. Native exported NNs only. Known cases."})
    (output/"joint_package_manifest.json").write_bytes((ROOT/"joint_package_manifest.json").read_bytes())
    print(json.dumps({"target_met":met,"collection_winner":collection,"fitness_winner":fitness},indent=2),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--make-package",type=Path)
    parser.add_argument("--source",type=Path,default=ROOT/"baselines/best_conv2_kaggle_2_300927.npy")
    parser.add_argument("--mask-candidates",type=Path,nargs="+",default=[])
    parser.add_argument("--references",type=Path,nargs="*",default=[])
    parser.add_argument("--run-output",type=Path)
    parser.add_argument("--check-only",action="store_true")
    parser.add_argument("--audit-data",type=Path)
    args=parser.parse_args()
    if args.make_package:
        if not args.mask_candidates:parser.error("Specify --mask-candidates")
        make_package(args)
    else:run(args)


if __name__=="__main__":main()
