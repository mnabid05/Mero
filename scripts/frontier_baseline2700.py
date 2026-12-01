"""Small fixed Mero 8 calibration sample; never a 2700 acceptance test."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
import math
from pathlib import Path
import shlex
import sys

from chess_ai.opening_book import load_book
from chess_ai.statistics import paired_interval
from scripts.frontier_rating import ROOT,SF18,burn_book,digest,powered
from scripts.verify_match import verify_report
from training.frontier_batch import MERO8,guarded

BOOK=ROOT/"training/frontier-books/dev2700-baseline.openings"
BOOK_SHA="11230f26d3528077dc62241fe3f9dfa403de266cd70926c1b718422e279e322e"


def run(research,out):
    b=research/"build"
    old=b/"campaign-calibrated384/native/mwahaha-engine"
    sf=b/"opponents/stockfish/stockfish-macos-m1-apple-silicon"
    lock=b/"mero20m-01/.generator.lock"
    if (digest(old),digest(sf),digest(BOOK))!=(MERO8,SF18,BOOK_SHA):raise ValueError("unexpected baseline, opponent or sample")
    book=load_book(BOOK)
    if len(book)!=16:raise ValueError("registered 16-pair sample required")
    with lock.open("r") as host:
        fcntl.flock(host,fcntl.LOCK_EX|fcntl.LOCK_NB)
        powered()
        out.mkdir(parents=True,exist_ok=False)
        burn_book(lock.parent,BOOK_SHA,MERO8)
        def play(i):
            subset=book[4*i:4*i+4]
            path=out/f"part-{i}.openings"
            path.write_text("".join(name+" | "+" ".join(moves)+"\n" for name,moves in subset))
            report=out/f"part-{i}.json"
            guarded([sys.executable,"-u","-m","chess_ai.gauntlet","--candidate",shlex.quote(str(old)),
                     "--opponent",shlex.quote(str(sf)),"--opponent-elo","2700","--games-per-level","8",
                     "--move-time","100","--candidate-threads","1","--opponent-threads","1",
                     "--max-plies","400","--opening-book",path,"--json-out",report],out/f"part-{i}.log",clocked=True)
            r=json.loads(report.read_text())
            if (verify_report(r)!=8 or (r["opponent"],r["candidate_threads"],r["opponent_threads"],r["move_time_ms"],
                    r["max_plies"],r["provenance"]["hash_mb_per_engine"])!=("Stockfish 18",1,1,100,400,64) or
                    [r["provenance"][s]["executable_sha256"] for s in ("candidate","opponent")]!=[MERO8,SF18]):
                raise ValueError("unexpected calibration conditions")
            for j,g in enumerate(r["games"]):
                name,moves=subset[j//2]
                if (g["game"],g["opening"],g["opponent_elo"],g["candidate_color"],g["moves"][:8])!=(
                        j+1,name,2700,("white","black")[j%2],list(moves)):
                    raise ValueError("different calibration opening, side or setting")
            return [g["candidate_score"] for g in r["games"]]
        with ThreadPoolExecutor(max_workers=4) as pool:
            scores=[x for games in pool.map(play,range(4)) for x in games]
        counts=Counter(scores);score=sum(scores)/len(scores)
        summary=dict(scope="development baseline, not certification or human Elo",candidate=MERO8,
                     opponent=SF18,setting=2700,book_sha256=BOOK_SHA,threads_each=1,hash_mib=64,
                     movetime_ms=100,pairs=16,verified_games=len(scores),wins=counts[1],draws=counts[.5],
                     losses=counts[0],score=score,paired=paired_interval(scores),
                     setting_relative_estimate=round(2700+400*math.log10(score/(1-score))) if 0<score<1 else None,
                     report_hashes=[digest(out/f"part-{i}.json") for i in range(4)])
        (out/"COMPLETE.json").write_text(json.dumps(summary,indent=2)+"\n")
        return summary


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("research",type=Path);p.add_argument("output",type=Path)
    a=p.parse_args();print(json.dumps(run(a.research.resolve(),a.output.resolve()),indent=2))
