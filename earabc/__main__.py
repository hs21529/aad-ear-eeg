"""Development-only diagnostics and paired ablations. Run from aad-ear-eeg."""
import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import platform
import shutil
import sys
import time
import numpy as np
import pandas as pd
import scipy
from threadpoolctl import threadpool_limits

from .data import (manifest,require,prepare,subject_data,check_speech,TRIALS,
                   SUBJECTS,SECONDS,LAYOUTS)
from .models import oof,PENALTY,SHRINK,SHIFTS
from .controls import smoke,run_controls,control_report
from .report import report,evaluate

ROOT = Path("results/earabc")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fingerprint(split):
    files = list(Path(__file__).parent.glob("*.py"))+[split]
    for name in ("dataset_utils","linear_aad","montage_preprocessing"):
        p = Path("src")/(name+".py")
        if p.exists():
            files.append(p)
    return {p.name:sha(p) for p in files}


def store(file,inner,outer):
    np.savez_compressed(file,**{"i_"+k:v for k,v in inner.items()},
                         **{"o_"+k:v for k,v in outer.items()})


def read(file,digest,tr,sec):
    require(sha(file)==digest, f"Cache changed: {file}")
    with np.load(file,allow_pickle=False) as a:
        inn,out = [{k[2:]:a[k] for k in a if k.startswith(pre)} for pre in ("i_","o_")]
    require(set(inn["trial"])<=set(tr) and len(np.unique(inn["trial"]))>=2 and
            len(out["y"])==596//sec,"Invalid cache split or schedule")
    return inn,out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="mode",required=True)
    sub.add_parser("smoke",help="synthetic tests, no recordings needed")
    a = sub.add_parser("a",help="4-channel and scalp controls")
    a.add_argument("--skip-scalp",action="store_true",help="Explicitly omit scalp if unavailable")
    b = sub.add_parser("b",help="ridge and fixed-weight CCA curves, save held-out features")
    b.add_argument("--channels",nargs="+",type=int,choices=list(LAYOUTS),default=[4,8])
    b.add_argument("--pilot",action="store_true",help="Only subject 3, validation trial 2")
    sub.add_parser("c",help="reuse phase B predictions, add shrinkage LDA and logistic heads")
    for s in sub.choices.values():
        if s is not sub.choices["smoke"]:
            s.add_argument("--run",default="dev01",help="unique series name under results/earabc")
    args = p.parse_args()
    if args.mode=="smoke":
        smoke()
        return
    require(args.run.replace("_","").replace("-","").isalnum(),"Use a simple run name")
    groups,folds,split = manifest()
    series = ROOT/args.run
    root = series/args.mode
    config = dict(phase=args.mode,run=args.run,command=sys.argv[1:],version=1,
                  created=datetime.now().isoformat(),python=platform.python_version(),
                  numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__,
                  sha256=fingerprint(split),penalty=PENALTY,shrinkage=SHRINK,shifts_s=SHIFTS)
    cache = series/"b"/"cache"
    ref = {}
    if args.mode=="c":
        require((series/"b"/"complete.json").exists(),"Complete phase B with this --run name first")
        ref = json.loads((series/"b"/"complete.json").read_text())
        require(ref["sha256"]==config["sha256"],"Code or split changed since B. Use a fresh run for B and C.")
        config["b_run"] = ref["created"]
        channels,pilot = ref["channels"],ref["pilot"]
    elif args.mode=="b":
        channels,pilot = args.channels,args.pilot
    else:
        channels,pilot = [4] if args.skip_scalp else [4,"scalp"],False
    require(len(set(channels))==len(channels),"Duplicate channels")
    subjects = [3] if pilot else SUBJECTS
    valid = [2] if pilot else TRIALS
    config.update(channels=channels,pilot=pilot,subjects=subjects,validation=valid,seconds=SECONDS)
    require(not root.exists(),f"{root} exists. Use --run dev02 or another new name to avoid mixing data.")
    root.mkdir(parents=True)
    (root/"config.json").write_text(json.dumps(config,indent=2))
    print("Output",root,flush=True)
    if args.mode=="b":
        cache.mkdir()
        config["cache"] = {}
    audit,speech,diag,perms,mismatch = [],{},[],[],[]
    rows,pairs,decisions = [],[],[]
    start = time.monotonic()
    for s in subjects:
        data = None if args.mode=="c" else subject_data(s)
        for c in channels:
            if data is not None:
                trials = prepare(data,s,c,groups,audit,speech)
                pd.DataFrame(audit).to_csv(root/"quality.csv",index=False)
                require(all(t.valid.any() for t in trials.values()),
                        f"Entire trial unusable S{s} layout {c}. Inspect quality.csv.")
            if args.mode=="a":
                run_controls(trials,s,c,folds,diag,perms,mismatch)
            else:
                for v in valid:
                    tr = folds[s,v]
                    if args.mode=="b":
                        for sec,inn,out in oof(trials,tr,v,SECONDS):
                            file = cache/f"s{s}_c{c}_v{v}_w{sec}.npz"
                            store(file,inn,out)
                            config["cache"][file.name] = sha(file)
                    for sec in SECONDS:
                        file = cache/f"s{s}_c{c}_v{v}_w{sec}.npz"
                        digest = (config if args.mode=="b" else ref)["cache"][file.name]
                        inn,out = read(file,digest,tr,sec)
                        evaluate(dict(subject=s,channels=c,validation=v,seconds=sec),
                                 inn,out,args.mode,rows,pairs,decisions)
            print(f"S{s} layout {c} complete, {time.monotonic()-start:.1f} s elapsed",flush=True)
    if args.mode!="c" and not pilot:
        check_speech(speech,root)
    if args.mode=="a":
        control_report(root,diag,perms,mismatch)
    else:
        require(len(rows)==len(subjects)*len(valid)*len(channels)*len(SECONDS)*
                (8 if args.mode=="b" else 16),"Incomplete development grid")
        report(root,rows,pairs,decisions)
        if args.mode=="c":
            prev = pd.read_csv(series/"b"/"folds.csv")
            now = pd.read_csv(root/"folds.csv")
            keys = ["subject","validation","channels","seconds","model"]
            a = prev.set_index(keys)
            b = now.set_index(keys).loc[a.index]
            for m in ["strict_pct","half_pct","bits","shifted_pct"]:
                require(np.allclose(a[m],b[m],rtol=0,atol=1e-12),"Baseline mismatch with B")
            print("PASS all phase B baselines reproduced from the same held-out predictions")
            shutil.copyfile(series/"b"/"quality.csv",root/"quality.csv")
    (root/"complete.json").write_text(json.dumps(config,indent=2))
    from zipfile import ZipFile,ZIP_DEFLATED
    zip_path = series/(args.run+"_"+args.mode+".zip")
    with ZipFile(zip_path,"x",compression=ZIP_DEFLATED) as z:
        for f in sorted(root.iterdir()):
            if f.is_file():
                z.write(f,f.name)
    print("Complete. Results archive",zip_path.resolve())


if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()
