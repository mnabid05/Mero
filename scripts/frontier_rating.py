"""Reserved final exam: a Stockfish 18 setting, never a human or ratings-list Elo."""
import argparse
from collections import Counter
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import re
import shlex
import signal
import subprocess
import sys
import time

from chess_ai.backtest import opening_board, repetition_key
from chess_ai.opening_book import load_book
from scripts.verify_match import verify_report

ROOT = Path(__file__).resolve().parents[1]
SF18 = "bc0cac905ecdf2147fe22055c733bcd999b1e3f7c399fbaf7fb9055786563590"
BOOKS = {"primary": "6b7e4cef0e49f60419dc32a7facf6fbda1bfd7726e1959244faad6cfbf6a1019",
         "confirmation": "00cd0a33123698e91a906b268431e30c3461716366d441cbf5d37c10998d94e3"}
SUITES = {3000: BOOKS, 2700: {
    "primary": "8b807a79f0dcad203f2975a43c487ab60a6260e4a95fccd2d351539f3fe922f4",
    "confirmation": "b559949a187167809cfb39ffd9da8b5a4aa20438b77bd9580cfa99e67374a0dd"}}


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def book_path(name, setting=3000):
    prefix="" if setting==3000 else f"{setting}-"
    return ROOT / "training/frontier-books" / (prefix + name + ".openings")


def books(setting=3000):
    seen, out = set(), {}
    for name, checksum in SUITES[setting].items():
        path = book_path(name, setting)
        if digest(path) != checksum:
            raise ValueError("reserved opening book changed")
        out[name] = load_book(path)
        if len(out[name]) != 256:
            raise ValueError("expected 256 pairs per book")
        for _, moves in out[name]:
            key = repetition_key(opening_board(moves))
            if len(moves) != 8 or key in seen:
                raise ValueError("duplicate or non-eight-ply opening")
            seen.add(key)
    return out


def lower_bound(scores):
    # Treat one opening, not one color, as an observation in [0,1].
    # One-sided Hoeffding, alpha=.025 per book, fixed sample, no early pass.
    return sum(scores) / len(scores) - math.sqrt(math.log(40) / (2 * len(scores)))


def assess(report, openings, candidate_hash, setting=3000):
    expected = (512, 100, 400, 1, 1, "Stockfish 18")
    if tuple(report[k] for k in ("total_games","move_time_ms","max_plies","candidate_threads",
                                 "opponent_threads","opponent")) != expected:
        raise ValueError("not the registered external match")
    p = report["provenance"]
    if (p["candidate"]["executable_sha256"],p["opponent"]["executable_sha256"],
            p["hash_mb_per_engine"],p["opening_count"]) != (candidate_hash,SF18,64,256):
        raise ValueError("different candidate, opponent or resource allocation")
    games = report["games"]
    if setting not in SUITES or len(openings) != 256 or len(games) != 512 or [v["opponent_elo"] for v in report["levels"]] != [setting]:
        raise ValueError("incomplete or different calibration level")
    scores = []
    for i,(name,moves) in enumerate(openings):
        pair = games[2*i:2*i+2]
        for j,g in enumerate(pair):
            if (g["game"],g["opening"],g["opponent_elo"],g["candidate_color"],g["moves"][:8]) != (
                    2*i+j+1,name,setting,("white","black")[j],list(moves)):
                raise ValueError("invalid pairing or opening replay")
            if g["plies"]>408 or (g["reason"]=="maximum plies" and g["plies"]!=408):
                raise ValueError("invalid ply cap")
        scores.append(sum(g["candidate_score"] for g in pair)/2)
    verify_report(report)
    lower = lower_bound(scores)
    return dict(pairs=len(scores),score=sum(scores)/len(scores),lower=lower,passed=lower>0.5,
                endings=dict(Counter(g["reason"] for g in games)))


class PowerUnavailable(RuntimeError):
    """Stable mains power was lost; not a model or test failure."""


def powered():
    if platform.system() == "Darwin":
        status = subprocess.check_output(["pmset","-g","batt"],text=True,timeout=5)
        percent=re.search(r"(\d+)%",status)
        if ("drawing from 'AC Power'" not in status or "discharging" in status.lower()
                or ("InternalBattery" in status and (not percent or int(percent[1])<20))):
            raise PowerUnavailable("stable, non-discharging AC is required for a sustained campaign")


def burn_book(host_dir, fingerprint, candidate_hash):
    registry=host_dir/"frontier-consumed-books"
    registry.mkdir(exist_ok=True)
    # Decide once per book across all local worktrees. Even a partial run burns it.
    with (registry/fingerprint).open("x") as record:
        record.write(candidate_hash+"\n")


def run(candidate, opponent, destination, host_lock, setting=3000):
    if not host_lock.is_file() or host_lock.name!=".generator.lock":
        raise ValueError("supply the existing shared match-host lock")
    powered()
    with host_lock.open("r") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        return run_exclusive(candidate,opponent,destination,host_lock.parent,setting)


def run_exclusive(candidate, opponent, destination, host_dir, setting=3000):
    suites = books(setting)
    candidate, opponent = candidate.resolve(), opponent.resolve()
    if digest(opponent) != SF18:
        raise ValueError("use the archived Stockfish 18 executable")
    powered()
    candidate_hash = digest(candidate)
    destination.mkdir(parents=True,exist_ok=False)
    manifest = dict(candidate=candidate_hash,stockfish=SF18,books=SUITES[setting],setting=setting,
                    move_time_ms=100,threads=[1,1],pairs_per_book=256)
    (destination/"protocol.json").write_text(json.dumps(manifest,indent=2)+"\n")
    for name,openings in suites.items():
        powered()
        if digest(candidate) != candidate_hash or digest(opponent) != SF18:
            raise ValueError("engine changed between books")
        out = (destination/(name+".json")).resolve()
        argv = [sys.executable,"-u","-m","chess_ai.gauntlet","--candidate",shlex.quote(str(candidate)),
                "--opponent",shlex.quote(str(opponent)),"--opponent-elo",str(setting),"--games-per-level","512",
                "--move-time","100","--candidate-threads","1","--opponent-threads","1",
                "--max-plies","400","--opening-book",str(book_path(name,setting)),"--json-out",str(out)]
        with (destination/(name+".log")).open("x") as log:
            burn_book(host_dir,SUITES[setting][name],candidate_hash)
            proc = subprocess.Popen(argv,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            try:
                previous = time.time()
                while proc.poll() is None:
                    try: proc.wait(timeout=3)
                    except subprocess.TimeoutExpired: pass
                    now = time.time()
                    if not 0 <= now-previous <= 12: raise RuntimeError("clock supervision interrupted")
                    previous = now
                    powered()
                if proc.returncode: raise RuntimeError("rating harness failed")
            except BaseException:
                if proc.poll() is None:
                    os.killpg(proc.pid,signal.SIGKILL)
                    proc.wait()
                raise
        verdict = assess(json.loads(out.read_text()),openings,candidate_hash,setting)
        (destination/(name+"-verdict.json")).write_text(json.dumps(verdict,indent=2)+"\n")
        if not verdict["passed"]: return False
    return True


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("candidate","opponent","new_directory","host_lock"): parser.add_argument(key,type=Path)
    parser.add_argument("--setting",type=int,choices=tuple(SUITES),default=3000)
    a=parser.parse_args()
    raise SystemExit(0 if run(a.candidate,a.opponent,a.new_directory,a.host_lock,a.setting) else 1)
