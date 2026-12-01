"""Extend sealed Mero 8 shards up to a bounded budget; fit only an eligible corpus."""
import argparse
import fcntl
import json
import math
from pathlib import Path
import shutil
import sys

from scripts.frontier_rating import digest, powered
from training.frontier_batch import batch, guarded
from training.frontier_mix import build, InsufficientTeacherRows, MIN_TEACHER
from training.frontier_train import production_split, qualifies, run as train


def read(path):
    return json.loads(path.read_text())


def completed(root):
    # Preserve slot identities and reject duplicate attempts or unexpected seeds. Never
    # mistake a crashed worker's partial database for a training source.
    sources=[]
    for slot in sorted(root.glob("shard-*")):
        seals=list(slot.glob("attempt-*/labels/COMPLETE.json"))
        if not seals: continue
        index=int(slot.name.removeprefix("shard-"))
        if len(seals)!=1 or read(seals[0])["shard"]["seed"]!=31009000+index:
            raise ValueError(f"ambiguous source or unexpected seed: {slot}")
        sources.append((index,seals[0].parent))
    return sources


def export(old,root,output):
    sources=completed(root)
    if [i for i,_ in sources]!=list(range(len(sources))):
        raise ValueError("missing completed shard before export")
    try:
        build([p for _,p in sources],old,output)
    except InsufficientTeacherRows as err:
        # Distinct count after cross-shard validation priority, holdout exclusions
        # and color reflection. Only this specific result authorizes more data.
        (output/"SHORT.json").write_text(json.dumps(dict(distinct=err.rows,shards=len(sources))))


def next_size(slots,raw,needed,cap,workers):
    if slots>=cap: raise ValueError("shard budget exhausted before an eligible corpus")
    if slots<4 or raw<=0: raise ValueError("need four completed pilot shards with training labels")
    per_shard=raw/slots
    extra=max(workers,math.ceil((needed-raw)/per_shard))
    return min(cap,slots+min(64,math.ceil(extra/workers)*workers))


def prior_result(fit,mix):
    result=read(fit/"qualification.json")
    data=production_split(mix)["groups"]
    if (result["train_sha256"]!=data["train"]["sha256"] or result["valid_sha256"]!=data["valid"]["sha256"] or
            result["binary_sha256"]!=digest(fit/"native/mwahaha-engine") or
            result["weights_sha256"]!=digest(fit/"selected/weights.bin") or
            result["passed"]!=qualifies(result["original"],result["supplementary"])):
        raise ValueError("changed qualified model, gate or corpus")
    return result["passed"]


def verify_starter(report,sources):
    records=[read(p/"COMPLETE.json") for i,p in sources if i<4]
    if (len(records)!=4 or report["seeds"]!=list(range(31009000,31009004)) or
            report["sample_hashes"]!=[m["labels_sha256"] for m in records] or report["games"]!=1024 or
            report["teacher_spot_checks"]!=32 or report["rust_oracle_full_shard_records"]!=records[0]["shard"]["positions"]
            or report["release_search_replays"]<=0 or report["smoke_mix"]["strong_teacher_rows"]<=0):
        raise ValueError("first four source shards did not pass the independent audit")


def run(research,root,work,cap,workers,first_audit):
    powered()
    if not 4<=cap<=20000 or not 1<=workers<=10: raise ValueError("invalid campaign budget")
    if not (root/"campaign.json").is_file(): raise ValueError("run the initial four shards first")
    build_dir=research/"build"
    host_lock=build_dir/"mero20m-01/.generator.lock"
    producer=build_dir/"campaign-calibrated384/native/mwahaha-engine"
    teacher=build_dir/"opponents/stockfish/stockfish-macos-m1-apple-silicon"
    work.mkdir(parents=True,exist_ok=True)
    with (root/".controller.lock").open("a") as owner:
        fcntl.flock(owner,fcntl.LOCK_EX|fcntl.LOCK_NB)
        verify_starter(read(first_audit),completed(root))
        identity=dict(source=str(root.resolve()),settings=digest(root/"campaign.json"),
                      research=str(research.resolve()),first_audit_sha256=digest(first_audit))
        plan=work/"source.json"
        if not plan.exists():
            with plan.open("x") as f: json.dump(identity,f)
        if read(plan)!=identity: raise ValueError("different source for this campaign output")
        needed=MIN_TEACHER
        while True:
            powered()
            if shutil.disk_usage(root).free<15*1024**3: raise RuntimeError("less than 15 GiB free; stopped")
            sources=completed(root)
            ids=[i for i,_ in sources]
            if len(ids)<4 or ids[:4]!=[0,1,2,3]: raise ValueError("first four production shards must be sealed")
            count=len(sources)
            if max(ids)>=cap: raise ValueError("existing shards exceed the declared budget")
            if max(ids)+1!=count:
                batch(producer,teacher,host_lock,root,max(ids)+1,workers)
                continue
            raw=sum(read(p/"COMPLETE.json")["counts"]["train"] for _,p in sources)
            print(f"{count} sealed shards / {raw} train labels before global deduplication",flush=True)
            # Preserve failed attempts; a durable seal (or SHORT marker) can be
            # resumed, but an unsealed partial export must never enter the trainer.
            rounds=sorted(work.glob(f"mix-{count:05d}-*"))
            sealed=[r for r in rounds if (r/"COMPLETE.json").exists()]
            shorts=[r for r in rounds if (r/"SHORT.json").exists()]
            if len(sealed)>1 or (sealed and shorts): raise ValueError("inconsistent mix records")
            if not sealed and not shorts and raw>=needed:
                dest=work/f"mix-{count:05d}-{len(rounds):04d}"
                with host_lock.open("r") as lock:
                    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                    guarded([sys.executable,"-m","training.frontier_campaign","export",
                             build_dir/"mero20m-split",root,dest],work/(dest.name+".log"))
                if (dest/"COMPLETE.json").exists(): sealed=[dest]
                elif (dest/"SHORT.json").exists(): shorts=[dest]
                else: raise ValueError("export exited without a decision")
            if sealed:
                prior=sorted(work.glob("training-*"))
                finished=[p for p in prior if (p/"qualification.json").exists()]
                if len(finished)>1:raise ValueError("ambiguous completed fits")
                if finished:return prior_result(finished[0],sealed[0])
                return train(research,sealed[0],work/f"training-{len(prior):04d}")
            if shorts:
                record=read(shorts[-1]/"SHORT.json")
                if record["shards"]!=count or not 0<record["distinct"]<MIN_TEACHER:
                    raise ValueError("invalid shortfall record")
                needed=max(needed,math.ceil(raw*MIN_TEACHER/record["distinct"]*1.01))
            total=next_size(count,raw,needed,cap,workers)
            batch(producer,teacher,host_lock,root,total,workers)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    subs=p.add_subparsers(dest="stage",required=True)
    exp=subs.add_parser("export")
    for key in ("old","root","output"):exp.add_argument(key,type=Path)
    fit=subs.add_parser("run")
    for key in ("research","root","work"):fit.add_argument(key,type=Path)
    fit.add_argument("--max-shards",type=int,required=True)
    fit.add_argument("--workers",type=int,default=4)
    fit.add_argument("--first-audit",type=Path,required=True)
    a=p.parse_args()
    if a.stage=="export":export(a.old.resolve(),a.root.resolve(),a.output.resolve())
    else:raise SystemExit(0 if run(a.research.resolve(),a.root.resolve(),a.work.resolve(),
                                  a.max_shards,a.workers,a.first_audit.resolve()) else 3)
