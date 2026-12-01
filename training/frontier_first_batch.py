"""Check the real first four production shards end to end before scaling the run."""
import argparse
import fcntl
import json
from pathlib import Path

from scripts.frontier_rating import ROOT, SF18, digest, powered
from training.frontier_batch import MERO8, guarded
from training.frontier_campaign import completed
from training.frontier_sample_audit import ORACLE
from training.frontier_train import BENCH


def check(research,root,out):
    powered()
    paths=[p for i,p in completed(root) if i<4]
    if len(paths)!=4:raise ValueError("wait for the first four completed shards")
    build=research/"build"
    sf=build/"opponents/stockfish/stockfish-macos-m1-apple-silicon"
    oracle=build/"bullet-oracle/release/mero-bullet-oracle"
    baseline=build/"campaign-calibrated384/native/mwahaha-engine"
    python=build/"torch-env/bin/python"
    bench=research/"scripts/paired_speed.py";candidate=ROOT/"build/lab-neon384/mwahaha-engine"
    if (digest(sf),digest(oracle),digest(baseline),digest(bench))!=(SF18,ORACLE,MERO8,BENCH):
        raise ValueError("unexpected audit, teacher or speed tools")
    with (build/"mero20m-01/.generator.lock").open("r") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        out.mkdir(parents=True,exist_ok=False)
        def stage(tag,args,cwd=ROOT):guarded([python,*args],out/(tag+".log"),cwd=cwd)
        def read(p):return json.loads(p.read_text())
        records=[read(p/"COMPLETE.json") for p in paths]
        timings=[read(p.parent/"timing.json") for p in paths]
        wall=max(r["end_utc_seconds"] for r in timings)-min(r["start_utc_seconds"] for r in timings)
        if wall<=0:raise ValueError("invalid measured production interval")
        for i,p in enumerate(paths):
            stage(f"labels-{i}",["-m","training.frontier_sample_audit",p.parent,sf,oracle,out/f"labels-{i}.json"])
        games=paths[0].parent/"games"
        stage("replay",["-m","training.audit_selfplay",games,"--oracle",oracle,"--report",out/"replay.json"],research)
        stage("m8",["-m","training.replay_teacher",games,baseline,out/"m8.json","--first","17","--games","4"],research)
        stage("mixed",["-m","training.frontier_mix",build/"mero20m-split",out/"smoke",*paths,"--smoke"])
        stage("speed",[bench,baseline,candidate,out/"speed.json"])
        replay=read(out/"replay.json");moves=read(out/"m8.json");mix=read(out/"smoke/COMPLETE.json")
        speed=read(out/"speed.json")
        if (not replay["upstream_byte_parity"] or replay["positions_sha256"]!=records[0]["producer"]["records_sha256"]
                or not moves["all_moves_and_scores_equal"] or moves["release_sha256"]!=MERO8
                or moves["ledger_sha256"]!=records[0]["ledger_sha256"] or mix["replay_rows"]!=3*mix["strong_teacher_rows"]
                or not mix["scope"].startswith("smoke") or speed["binary_sha256"]!=
                read(ROOT/"backtests/frontier-compact384.json")["binary_sha256"]):
            raise ValueError("first production batch failed audit")
        report=dict(seeds=[m["shard"]["seed"] for m in records],games=sum(m["shard"]["games"] for m in records),
                    quiet_selfplay_positions=sum(m["shard"]["positions"] for m in records),
                    teacher_train_before_global_dedup=sum(m["counts"]["train"] for m in records),
                    teacher_validation_before_global_dedup=sum(m["counts"]["valid"] for m in records),
                    teacher_spot_checks=sum(read(out/f"labels-{i}.json")["rows"] for i in range(4)),
                    rust_oracle_full_shard_records=replay["positions"],release_search_replays=moves["searches"],
                    sample_hashes=[m["labels_sha256"] for m in records],smoke_mix=mix,
                    elapsed_seconds=wall,net_new_train_rows_per_second=mix["strong_teacher_rows"]/wall,
                    paired_speed=speed,scope="production pilot audit; not a new network or Elo result")
        with (out/"COMPLETE.json").open("x") as f:json.dump(report,f,indent=2)
        return report


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ("research","root","new_output"):p.add_argument(arg,type=Path)
    a=p.parse_args()
    report=check(*(p.resolve() for p in (a.research,a.root,a.new_output)))
    print({k:report[k] for k in ("games","quiet_selfplay_positions","teacher_spot_checks","release_search_replays")})
