"""Fit the preregistered production mix on Metal; verify its deployed scores before any match."""
import argparse
import fcntl
import json
from pathlib import Path

from scripts.frontier_rating import ROOT, digest, powered
from training.frontier_batch import MERO8, guarded
from training.frontier_holdout import NEW_NET_BOOK, ROOT_COUNT
from training.frontier_mix import MIN_TEACHER, OLD_TRAIN, OLD_VALID, PROBES, TEMPERATURE

TRAINER="ca9d88d329019d4770d149a5d1f246a808619d4aecc30b5c808cbb9eea9dbd71"
PANEL="2e2a7a2d208eddb1a89d0c5f7ca34022a39795b5d696b86bdd319bc6cc6e9d8e"
SUPPLEMENT="f0dda38ddeb8c8ce6810f60496e4dd76e3c8887f79be7fe52d5125476cab4259"
BENCH="201195960d17bb03745e0bbdcd45c35b0434a8b0fb7f7152af9a7ebf924da46e"
HISTORICAL_SPLIT="2a220110506a036234265c2f6ada6b9b34a5180cc4d32881d3b2c33c04b06fd2"


def read(p):
    return json.loads(p.read_text())


def production_split(folder):
    seal=read(folder/"COMPLETE.json")
    if seal["scope"]!="production training data": raise ValueError("smoke/pilot output is not production data")
    split=read(folder/"split.json")
    n=seal["strong_teacher_rows"]
    if (n<MIN_TEACHER or seal["replay_rows"]!=3*n or not 16<=seal["valid"]<=32768 or
            (seal["previous_train"],seal["previous_holdout"],seal["queen_layouts_sha256"])!=(OLD_TRAIN,OLD_VALID,PROBES) or
            (split["schema"],split["scope"],split["protected_search_book"],split["reserved_roots"])!=
            ("frontier-mixed-v1",seal["scope"],NEW_NET_BOOK,ROOT_COUNT)):
        raise ValueError("different corpus, size or holdout policy")
    for group,count in (("train",4*n),("valid",seal["valid"])):
        path=folder/(group+".bullet")
        if (path.stat().st_size!=32*count or split["groups"][group]!={
                "positions":count,"sha256":seal[group+"_sha256"]} or digest(path)!=seal[group+"_sha256"]):
            raise ValueError(f"changed {group} data")
    return split


def qualifies(original,extra):
    return (original["n"]==248 and extra["n"]==274 and extra["passed"] and
            all(850<=r["median_cp"]<=1000 and r["nonpositive"]==0 for r in (original,extra)))


def historical_split(folder):
    """The label-weight ablation can use only Mero 8's exact full-size corpus."""
    if digest(folder/"split.json")!=HISTORICAL_SPLIT:raise ValueError("not the frozen Mero 8 split")
    split=read(folder/"split.json")
    for name,n,sig in (("train",19_626_685,OLD_TRAIN),("valid",16_318,OLD_VALID)):
        path=folder/(name+".bullet")
        if (split["groups"][name]["positions"]!=n or split["groups"][name]["sha256"]!=sig
                or path.stat().st_size!=32*n or digest(path)!=sig):
            raise ValueError("different historical training/validation data")
    return split


def run(research,folder,work,*,outcome_ablation=False):
    powered()
    build=research/"build"
    with (build/"mero20m-01/.generator.lock").open("r") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        split=historical_split(folder) if outcome_ablation else production_split(folder)
        wdl=0.65 if outcome_ablation else 0.5
        trainer=build/"bullet-calibrated-fit/release/mero-bullet-fit"
        panel=research/"training/data/selfplay-pilot-v1/positions.bullet"
        supplement=build/"scale-tools/second-queen-panel.json"
        baseline=build/"campaign-calibrated384/native/mwahaha-engine"
        bench=research/"scripts/paired_speed.py"
        if (digest(trainer),digest(panel),digest(supplement),digest(baseline),digest(bench))!=(TRAINER,PANEL,SUPPLEMENT,MERO8,BENCH):
            raise ValueError("changed trainer, material probe, speed benchmark or control")
        work.mkdir(parents=True,exist_ok=False)
        python=build/"torch-env/bin/python"
        fit,selected=work/"fit",work/"selected"
        def stage(name,args,cwd=research):
            guarded(args,work/(name+".log"),cwd=cwd)
        stage("fit",[trainer,folder/"train.bullet",fit,"12",research/"training/bullet-probes.fen",
                     "384",str(wdl),str(TEMPERATURE)])
        stage("select",[python,"-m","training.import_bullet",fit,folder,selected,"--backend","Metal"])
        selection=read(selected/"report.json"); recipe=selection["recipe"]
        weights=selected/"weights.bin"
        if (selection["split"]!=split or selection["net_sha256"]!=digest(weights) or
                (recipe["width"],recipe["superbatches"],recipe["wdl_weight"],recipe["train_rows"])!=
                (384,12,wdl,split["groups"]["train"]["positions"]) or
                abs(recipe["wdl_temperature_cp"]-TEMPERATURE)>0.0001):
            raise ValueError("selected checkpoint does not belong to this production recipe")
        for kernel,flags in (("native",[]),("scalar",["--scalar-only"])):
            stage(kernel,[python,ROOT/"scripts/build_native.py","--screlu",weights,"--output-dir",
                          work/kernel,*flags],ROOT)
        exe=work/"native/mwahaha-engine"
        stage("parity",[python,"-m","training.audit_screlu",weights,exe,work/"scalar/mwahaha-engine","--report",work/"parity.json"])
        p=read(work/"parity.json")
        if (p["weights_sha256"]!=digest(weights) or p["binary_sha256"]!=digest(exe) or
                (p["kernels"],p["integer_mismatches"],p["material_buckets"],p["unique_fens"],p["trace_scores"])!=
                (2,0,8,555,1001)):
            raise ValueError("integer parity gate failed")
        stage("queen",[python,"-m","training.probe_material",panel,work/"queen.json","--engine","candidate",exe])
        # Use the same frozen independent panel and checker as the Mero 8 release.
        stage("supplement",[python,"-c",
            "import json,sys;from pathlib import Path;from training.blind_queen_panel import assess;"
            "print(json.dumps(assess(Path(sys.argv[1]),sys.argv[2],Path(sys.argv[3]))))",
            supplement,SUPPLEMENT,exe])
        probe=read(work/"queen.json")
        if probe["dataset_sha256"]!=PANEL or probe["engines"]["candidate"]["sha256"]!=digest(exe):
            raise ValueError("different original probe or executable")
        original=probe["engines"]["candidate"]["by_piece"]["Q"]
        extra=read(work/"supplement.log")
        if extra["binary_sha256"]!=digest(exe) or extra["panel_sha256"]!=SUPPLEMENT:
            raise ValueError("different supplementary probe or executable")
        stage("speed",[python,bench,baseline,exe,work/"nps.json"])
        speed=read(work/"nps.json")
        if speed["binary_sha256"]!={"baseline":MERO8,"candidate":digest(exe)}:
            raise ValueError("throughput benchmark used different binaries")
        # Time the new weights against the OLD weights on identical sources and
        # compiler flags, too. The speedup over the wider Mero 8 kernel is not a
        # training gain. Refuse to compare if the known control will not rebuild.
        stage("control",[python,ROOT/"scripts/build_native.py","--output-dir",work/"control"],ROOT)
        control=work/"control/mwahaha-engine"
        lab=read(ROOT/"backtests/frontier-compact384.json")["binary_sha256"]["candidate"]
        if digest(control)!=lab: raise ValueError("identical-source frozen-weight control failed to reproduce")
        stage("net_speed",[python,bench,control,exe,work/"net-nps.json"])
        net_speed=read(work/"net-nps.json")
        if net_speed["binary_sha256"]!={"baseline":lab,"candidate":digest(exe)}:
            raise ValueError("different binary for the weights-only benchmark")
        report=dict(passed=qualifies(original,extra),binary_sha256=digest(exe),weights_sha256=digest(weights),
                    recipe="historical outcome-weight ablation" if outcome_ablation else "strong-teacher production",
                    wdl_weight=wdl,
                    train_sha256=split["groups"]["train"]["sha256"],valid_sha256=split["groups"]["valid"]["sha256"],
                    original=original,supplementary=extra,aggregate_nps=speed["aggregate_nps"],
                    median_paired_nps_ratio=speed["median_paired_ratio"],same_source_control_sha256=lab,
                    same_source_nps_ratio=net_speed["median_paired_ratio"],scope="qualification only; not Elo")
        (work/"qualification.json").write_text(json.dumps(report,indent=2)+"\n")
        return report["passed"]


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for arg in ("research","split","new_output"): parser.add_argument(arg,type=Path)
    parser.add_argument("--outcome-ablation",action="store_true",help="only on the separately pinned 19.6M-row release split")
    a=parser.parse_args()
    raise SystemExit(0 if run(*(p.resolve() for p in (a.research,a.split,a.new_output)),outcome_ablation=a.outcome_ablation) else 3)
