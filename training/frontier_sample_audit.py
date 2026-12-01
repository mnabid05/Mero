"""Re-search seeded, color-balanced samples from a sealed production teacher shard."""
import argparse
import csv
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import sqlite3
import struct
import subprocess

from chess_ai.backtest import opening_board, repetition_key
from chess_ai.board import Board
from chess_ai.gauntlet import UCIEngine
from scripts.frontier_rating import SF18, digest
from training.frontier_batch import MERO8
from training.frontier_labels import partition, quiet
from training.frontier_mix import pack

ORACLE="f58403ce1cb0b083c642a3febdb1a825000e07ecc785f4bd6b909a3dca6f79d5"


def sample(rows,salt,k):
    bins=defaultdict(list)
    for row in rows:
        layout,split,fen=row[0],row[1],row[4]
        group=(split,fen.split()[1])
        key=hashlib.sha256((salt+":"+layout).encode()).digest()
        items=bins[group]
        items.append((key,row))
        items.sort()
        del items[k:]
    if set(bins)!={(p,c) for p in ("train","valid") for c in ("w","b")} or any(len(b)!=k for b in bins.values()):
        raise ValueError("insufficient coverage of both splits and colors")
    return [r for group in sorted(bins) for _,r in bins[group]]


def expected_score(lines):
    principal=[line.split() for line in lines if line.startswith("info depth ") and " pv " in line
               and (" multipv " not in line or " multipv 1 " in line)][-1]
    best=lines[-1].split()[1]
    if (principal[principal.index("score")+1]!="cp" or {"lowerbound","upperbound"}.intersection(principal)
            or best!=principal[principal.index("pv")+1]):
        raise ValueError("teacher no longer returns an exact non-mate principal variation")
    i=principal.index("wdl")
    win,draw,loss=map(int,principal[i+1:i+4])
    if min(win,draw,loss)<0 or win+draw+loss!=1000:raise ValueError("malformed WDL")
    return best,1000+win-loss


def audit(attempt,teacher,oracle,k):
    if not 1<=k<=16 or (digest(teacher),digest(oracle))!=(SF18,ORACLE):raise ValueError("unexpected sample size or tool")
    labels=attempt/"labels";games=attempt/"games";ledger=games/"games.tsv"
    seal=json.loads((labels/"COMPLETE.json").read_text())
    if (seal["teacher"]!=SF18 or seal["producer"]["binary_sha256"]!=MERO8 or seal["nodes"]!=16384
            or seal["stride"]!=4 or digest(ledger)!=seal["ledger_sha256"] or digest(labels/"labels.db")!=seal["labels_sha256"]):
        raise ValueError("changed sealed data")
    with sqlite3.connect((labels/"labels.db").resolve().as_uri()+"?mode=ro",uri=True) as db:
        rows=sample(db.execute("SELECT layout,split,root,game,fen,teacher,outcome FROM labels"),seal["ledger_sha256"],k)
    with ledger.open() as f: records={int(r["game"]):r for r in csv.DictReader(f,delimiter="\t")}
    raw=bytearray(); examples=[];checks=[]
    with UCIEngine([str(teacher.resolve())],{"Hash":16,"Threads":1,"UCI_LimitStrength":False,"UCI_ShowWDL":True}) as sf:
        for _,group,root,g,fen,score,outcome in rows:
            record=records[g]; moves=record["uci_moves"].split(); wdl=int(record["white_wdl"])
            if repetition_key(opening_board(moves[:8]))!=root or group!=partition(root):
                raise ValueError("wrong game or partition")
            kept=[int(v) for v in record["kept_plies"].split(",") if v]
            board=Board.starting()
            for ply,uci in enumerate(moves):
                if board.to_fen()==fen:break
                board.play_uci(uci)
            else:raise ValueError("label FEN absent from its game")
            if (ply not in kept[g%4::4] or not quiet(board,board.find_legal_move(uci)) or
                    outcome!=(wdl if board.turn=="w" else 2-wdl)):
                raise ValueError("wrong sample stride, quietness or outcome")
            sf.new_game()
            sf._send("position startpos moves "+" ".join(moves[:ply]))
            sf._send("go nodes 16384")
            best,expected=expected_score(sf._read_until("bestmove",90))
            if expected!=score or not quiet(board,board.find_legal_move(best)):
                raise ValueError(f"teacher response did not reproduce: game {g}, ply {ply}")
            row=pack(fen,score,outcome)
            cp=struct.unpack_from("<h",row,24)[0]
            examples.append(f"{fen} | {cp if board.turn=='w' else -cp} | {wdl/2:.1f}")
            raw.extend(row);checks.append(dict(split=group,turn=board.turn,game=g,ply=ply,expected=expected))
    upstream=subprocess.run([oracle],input=("\n".join(examples)+"\n").encode(),capture_output=True,check=True,timeout=60)
    if upstream.stdout!=raw: raise ValueError("upstream Bullet record mismatch")
    return dict(seed=seal["shard"]["seed"],ledger_sha256=seal["ledger_sha256"],teacher=SF18,oracle=ORACLE,
                checks=checks,rows=len(checks),record_sha256=hashlib.sha256(raw).hexdigest())


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("attempt","teacher","oracle","report"):p.add_argument(key,type=Path)
    p.add_argument("--per-stratum",type=int,default=2)
    a=p.parse_args()
    report=audit(a.attempt,a.teacher,a.oracle,a.per_stratum)
    with a.report.open("x") as f:json.dump(report,f,indent=2)
