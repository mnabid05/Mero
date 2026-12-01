"""Distil an unrestricted fixed-node teacher on quiet, replayed self-play positions."""
import argparse
import csv
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import sqlite3

from chess_ai.backtest import opening_board, repetition_key
from chess_ai.board import Board
from chess_ai.gauntlet import UCIEngine
from chess_ai.model import GameStatus
from scripts.frontier_rating import SF18, digest
from training.frontier_holdout import NEW_NET_BOOK, reserved_roots
from training.features import indices, flip


def partition(root):
    return "valid" if int.from_bytes(hashlib.sha256(root.encode()).digest()[:4],"big") % 5 == 0 else "train"


def quiet(board, move):
    return not (board.is_in_check() or move.is_en_passant or move.promotion or board.squares[move.to_sq])


def verify_game(moves, wdl, reason):
    b=Board.starting()
    history=Counter([repetition_key(b)])
    for m in moves:
        b.play_uci(m)
        history[repetition_key(b)]+=1
    status=b.status()
    if reason=="checkmate":
        ok=status==GameStatus.CHECKMATE and wdl==(0 if b.turn=="w" else 2)
    else:
        ok=wdl==1 and {"stalemate":status==GameStatus.STALEMATE,
                        "material":status==GameStatus.DRAW_INSUFFICIENT_MATERIAL,
                        "rule50":b.halfmove_clock>=100,
                        "threefold":history[repetition_key(b)]>=3}.get(reason,False)
    if not ok: raise ValueError("game outcome does not match legal replay")


def parse_label(lines):
    best = lines[-1].split()
    if len(best)<2 or best[0] != "bestmove": raise ValueError("missing bestmove")
    for line in reversed(lines[:-1]):
        if not line.startswith("info depth ") or " pv " not in line: continue
        tokens=line.split()
        if "multipv" in tokens and tokens[tokens.index("multipv")+1] != "1": continue
        if not re.search(r"\bscore cp -?\d+\b",line) or any(v in tokens for v in ("upperbound","lowerbound")):
            return None
        found=re.search(r"\bwdl (\d+) (\d+) (\d+)\b",line)
        if not found or sum(map(int,found.groups()))!=1000: raise ValueError("invalid teacher WDL")
        if tokens[tokens.index("pv")+1] != best[1]: return None
        w,d,_=map(int,found.groups())
        return best[1],2*w+d  # mover's expected points in units of 1/2000
    return None


def collect(shard,teacher,output,nodes,stride):
    if nodes<64 or stride<1: raise ValueError("invalid node budget or sampling stride")
    if digest(teacher)!=SF18: raise ValueError("unexpected teacher executable")
    manifest=json.loads((shard/"COMPLETE.json").read_text())
    if manifest["mode"]!="active" or manifest["opening_plies"]!=8:
        raise ValueError("expected an active eight-ply self-play shard")
    provenance=None
    if (shard/"producer.json").exists():
        provenance=json.loads((shard/"producer.json").read_text())
        if (digest(shard/"games.tsv")!=provenance["ledger_sha256"] or
                digest(shard/"positions.bullet")!=provenance["records_sha256"]):
            raise ValueError("changed self-play output")
    reserved=reserved_roots()
    output.mkdir(parents=True,exist_ok=False)
    counts={"train":0,"valid":0,"reserved":0,"short":0,"checked_games":0,"skipped_teacher":0}
    with sqlite3.connect(output/"labels.db") as db, UCIEngine([str(teacher.resolve())],{"Threads":1,"Hash":16}) as sf:
        sf.set_option("UCI_LimitStrength",False)
        sf.set_option("UCI_ShowWDL",True)
        db.execute("CREATE TABLE labels (layout TEXT PRIMARY KEY, split TEXT, root TEXT, game INTEGER, fen TEXT, teacher INTEGER, outcome INTEGER)")
        with (shard/"games.tsv").open() as f:
            for row in csv.DictReader(f,delimiter="\t"):
                moves=row["uci_moves"].split()
                wdl=int(row["white_wdl"])
                if wdl==-1: continue
                verify_game(moves,wdl,row["termination"])
                counts["checked_games"]+=1
                if len(moves)<8:
                    if row["kept_plies"] or int(row["rows"]): raise ValueError("short game has labels")
                    counts["short"]+=1
                    continue
                root=repetition_key(opening_board(moves[:8]))
                if root in reserved:
                    counts["reserved"]+=1
                    continue
                group=partition(root)
                kept=[int(x) for x in row["kept_plies"].split(",") if x]
                if len(kept)!=int(row["rows"]) or sorted(set(kept))!=kept: raise ValueError("invalid ledger")
                selected=set(kept[int(row["game"])%stride::stride])
                board=Board.starting()
                for ply,notation in enumerate(moves):
                    move=board.find_legal_move(notation)
                    if ply in selected:
                        if not quiet(board,move): raise ValueError("nonquiet producer row")
                        ids=indices(board)
                        layout=",".join(map(str,min(sorted(ids),sorted(map(flip,ids)))))
                        if not db.execute("SELECT 1 FROM labels WHERE layout=?",(layout,)).fetchone():
                            sf.new_game()  # reset hash; labels do not depend on collection order
                            sf._send("position startpos moves "+" ".join(moves[:ply]))
                            sf._send(f"go nodes {nodes}")
                            lab=parse_label(sf._read_until("bestmove",timeout=90))
                            if lab and quiet(board,board.find_legal_move(lab[0])):
                                db.execute("INSERT INTO labels VALUES(?,?,?,?,?,?,?)",
                                           (layout,group,root,int(row["game"]),board.to_fen(),lab[1],
                                            wdl if board.turn=="w" else 2-wdl))
                                counts[group]+=1
                            else: counts["skipped_teacher"]+=1
                    board.push(move)
                db.commit()
    if counts["checked_games"]!=manifest["completed"]: raise ValueError("missing completed games")
    report=dict(schema=2,teacher=SF18,producer=provenance,shard=manifest,reserved_roots=len(reserved),
                protected_search_book=NEW_NET_BOOK,ledger_sha256=digest(shard/"games.tsv"),
                labels_sha256=digest(output/"labels.db"),nodes=nodes,stride=stride,counts=counts)
    (output/"COMPLETE.json").write_text(json.dumps(report,indent=2)+"\n")
    return report


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("shard","teacher","output"): p.add_argument(name,type=Path)
    p.add_argument("--nodes",type=int,default=16384)
    p.add_argument("--stride",type=int,default=4)
    a=p.parse_args(); print(collect(**vars(a)))
