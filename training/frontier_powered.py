"""Resume only untimed production data/fit stages after temporary AC interruptions."""
import argparse
import json
from pathlib import Path
import time

from scripts.frontier_rating import PowerUnavailable, powered
from training.frontier_campaign import run


def supervise(operation,log,*,max_interrupts=12,wait_hours=12,check=powered,now=time.monotonic,sleep=time.sleep):
    def event(name,**data):
        with log.open("a") as f:
            f.write(json.dumps(dict(event=name,utc=time.time(),**data))+"\n")
    interruptions=0
    while True:
        try:
            check()
            result=operation()
        except PowerUnavailable:
            interruptions+=1;event("power_interrupted",number=interruptions)
            if interruptions>max_interrupts:raise RuntimeError("power retry budget exhausted")
        else:
            event("qualification",passed=result)
            return result
        # Never hold the host lock while waiting. Do not apply this policy
        # to clocked matches, and do not mask data, process or lock failures.
        deadline=now()+wait_hours*3600
        since=None
        while now()<deadline:
            sleep(10)
            try:check()
            except PowerUnavailable:since=None
            else:
                if since is None:since=now()
                if now()-since>=60:break
        else:raise RuntimeError("stable AC did not return within the waiting budget")
        event("power_restored",number=interruptions)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("research","root","work","first_audit"):p.add_argument(k,type=Path)
    p.add_argument("--max-shards",type=int,required=True)
    p.add_argument("--workers",type=int,required=True)
    a=p.parse_args()
    research,root,work,audit=(p.resolve() for p in (a.research,a.root,a.work,a.first_audit))
    work.mkdir(parents=True,exist_ok=True)
    result=supervise(lambda:run(research,root,work,a.max_shards,a.workers,audit),work/"power-history.jsonl")
    raise SystemExit(0 if result else 3)
