"""Generate and relabel independent Mero 8 shards on AC, sharing the match host lock."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from scripts.frontier_rating import ROOT, SF18, digest, powered
from training.frontier_holdout import NEW_NET_BOOK

MERO8="175f5bef17bb427bd5b9770a3bea65503d0ccc32606db6a558a736a73fb17a16"


def guarded(args,logfile,*,cwd=ROOT):
    powered()
    with logfile.open("x") as log:
        p=subprocess.Popen(args,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,cwd=cwd)
        try:
            while p.poll() is None:
                try: p.wait(timeout=3)
                except subprocess.TimeoutExpired: pass
                powered()
            if p.returncode: raise RuntimeError(f"stage exited {p.returncode}: {logfile}")
        finally:
            if p.poll() is None:
                os.killpg(p.pid,signal.SIGKILL);p.wait()


def batch(producer,teacher,host_lock,output,shards,workers):
    if (not 1<=shards<=20000 or not 1<=workers<=min(10,os.cpu_count() or 1)
            or not host_lock.is_file() or host_lock.name!=".generator.lock"):
        raise ValueError("expected an existing research host lock and valid shard/thread budgets")
    if digest(producer)!=MERO8 or digest(teacher)!=SF18: raise ValueError("unexpected producer or teacher")
    powered()  # fail before creating any files or consuming a seed
    with host_lock.open("r") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        output.mkdir(parents=True,exist_ok=True)
        config=dict(producer=MERO8,teacher=SF18,seed_base=31009000,games=256,
                    search_nodes=5000,teacher_nodes=16384,sampling_stride=4,
                    protected_search_book=NEW_NET_BOOK,protected_openings=2512)
        plan=output/"campaign.json"
        if not plan.exists():
            with plan.open("x") as f: json.dump(config,f,indent=2)
        if json.loads(plan.read_text())!=config: raise ValueError("changed campaign settings")

        def one(i):
            slot=output/f"shard-{i:05d}"
            slot.mkdir(exist_ok=True)
            seed=config["seed_base"]+i
            # Interrupted partial work is preserved; never append to a partial label DB.
            attempts=sorted(slot.glob("attempt-*"))
            for attempt in attempts:
                seal=attempt/"labels/COMPLETE.json"
                if seal.exists():
                    m=json.loads(seal.read_text())
                    if (m["teacher"]!=SF18 or m["nodes"]!=16384 or m["stride"]!=4 or
                            m.get("protected_search_book")!=NEW_NET_BOOK or m.get("reserved_roots")!=2512 or
                            not m.get("producer") or m["producer"]["binary_sha256"]!=MERO8 or
                            m["producer"]["ledger_sha256"]!=m["ledger_sha256"] or
                            digest(attempt/"games/positions.bullet")!=m["producer"]["records_sha256"] or
                            m["shard"]["seed"]!=seed or m["shard"]["nodes"]!=5000 or
                            m["shard"]["games"]!=256 or m["shard"]["mode"]!="active" or
                            digest(attempt/"games/games.tsv")!=m["ledger_sha256"] or
                            digest(attempt/"labels/labels.db")!=m["labels_sha256"]):
                        raise ValueError(f"changed completed shard: {seal}")
                    return
            attempt=slot/f"attempt-{len(attempts):04d}"
            attempt.mkdir()
            games,labels=attempt/"games",attempt/"labels"
            wall_start=time.time()
            start=time.monotonic()
            guarded([producer,"datagen",games,"256","5000","1",str(seed),"active"],attempt/"selfplay.log")
            generated=time.monotonic()
            # Bind the executable to the native manifest's generated records.
            provenance=dict(binary_sha256=MERO8,ledger_sha256=digest(games/"games.tsv"),
                            records_sha256=digest(games/"positions.bullet"))
            with (games/"producer.json").open("x") as f: json.dump(provenance,f,indent=2)
            guarded([sys.executable,"-m","training.frontier_labels",games,teacher,labels],
                    attempt/"teacher.log")
            timing=dict(start_utc_seconds=wall_start,end_utc_seconds=time.time(),
                        selfplay_seconds=generated-start,labelling_seconds=time.monotonic()-generated)
            with (attempt/"timing.json").open("x") as f: json.dump(timing,f,indent=2)
            print(f"Sealed {labels}",flush=True)
        for start in range(0,shards,workers):
            powered()
            with ThreadPoolExecutor(max_workers=workers) as pool:
                list(pool.map(one,range(start,min(shards,start+workers))))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("producer","teacher","host_lock","output"):p.add_argument(n,type=Path)
    p.add_argument("--shards",type=int,required=True,help="total shard count, including verified completed shards")
    p.add_argument("--workers",type=int,default=4)
    a=p.parse_args();batch(*(v.resolve() for v in (a.producer,a.teacher,a.host_lock,a.output)),a.shards,a.workers)
