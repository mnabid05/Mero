"""Publish a completed audited compact-kernel trial, with its original replayable log."""
import argparse
import gzip
import json
from pathlib import Path
import re

from scripts.frontier_compact_match import RESERVATIONS
from scripts.frontier_pair_audit import audit, paired_results
from scripts.frontier_rating import digest
from scripts.frontier_sprt_status import summarize


def archive(trial,book,report_path):
    verified=audit(trial,book)
    data=(trial/"match.log").read_bytes()
    lines=data.decode().splitlines()
    record=summarize(lines)
    elo=re.compile(r"^Elo: (-?[\d.]+) \+/- ([\d.]+), nElo: (-?[\d.]+) \+/- ([\d.]+)$")
    values=[m.groups() for line in lines if (m:=elo.fullmatch(line.strip()))]
    if not values or any(s in data for s in (b"/Users/",b"/home/")):
        raise ValueError("missing final statistics or machine-specific path in raw log")
    config=json.loads((trial/"config.json").read_text())
    a,b,c,d=map(float,values[-1])
    log_path=report_path.with_suffix(".log.gz")
    if report_path.suffix!=".json" or report_path.exists() or log_path.exists():
        raise ValueError("expected unused JSON and compressed log paths")
    report=dict(experiment="Mero 8 compact ARM NNUE kernel vs released Mero 8; identical weights",
                scope="relative Fastchess Elo at this time control; not an absolute rating",
                seed=RESERVATIONS[book][0],reservation=book,weights_sha256=
                "2764a12afc0179e39c4292f560cb761f69f390ee99258ca76275d3c5aabb4134",
                tc="8+0.08",threads_each=1,hash_mib_each=16,concurrency=config["concurrency"],
                rounds_cap=config["rounds"],sprt=config["sprt"],status=record,
                fastchess_estimate=dict(relative_elo=a,plus_minus=b,normalized_elo=c,normalized_plus_minus=d),
                audit=verified,log=log_path.name)
    compressed=gzip.compress(data,compresslevel=9,mtime=0)
    replay=gzip.decompress(compressed).decode().splitlines()
    if summarize(replay)!=record or any(verified[k]!=v for k,v in paired_results(replay).items()):
        raise ValueError("archive replay failed")
    with log_path.open("xb") as f:f.write(compressed)
    report["log_gz_sha256"]=digest(log_path)
    with report_path.open("x") as f:json.dump(report,f,indent=2);f.write("\n")
    return report


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("trial",type=Path);p.add_argument("book",choices=RESERVATIONS);p.add_argument("report",type=Path)
    args=p.parse_args();print(json.dumps(archive(args.trial,args.book,args.report),indent=2))
