"""Build a disk-backed, replay-mixed Bullet corpus. Tiny smoke exports are not trainable releases."""
import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path
import random
import sqlite3
import struct
import tempfile

from chess_ai.board import Board
from scripts.frontier_rating import ROOT, SF18, digest
from training.frontier_labels import partition
from training.frontier_holdout import NEW_NET_BOOK, reserved_roots
from training.frontier_batch import MERO8

TEMPERATURE=204.1159224622891
OLD_TRAIN="45408fcaeedff7cb798f2cdac6d6c27b1ec912b28cc24a426d10d419dc704c74"
OLD_VALID="339e241519b0d96d4e474902143ce9481ddddb5893664bc623fc9ae5848b3400"
PROBES="21bfa79548f30fd15a7e6e628abbeb586dd0a966413d4beaa155510db15f1111"
MIN_TEACHER=2_500_000


class InsufficientTeacherRows(ValueError):
    def __init__(self,n):
        super().__init__(f"production requires {MIN_TEACHER} distinct strong-teacher training positions; found {n}")
        self.rows=n


def layout(placement):
    occ=0; pcs=bytearray(16)
    for n,(sq,pc) in enumerate(sorted(placement)):
        occ|=1<<sq; pcs[n//2]|=pc<<(4*(n%2))
    return occ.to_bytes(8,"little")+pcs


def reflected_layout(raw):
    occ=int.from_bytes(raw[:8],"little")
    reflected=[]; n=0
    while occ:
        sq=(occ&-occ).bit_length()-1
        pc=(raw[8+n//2]>>(4*(n%2)))&15
        reflected.append((sq^56,pc^8)); n+=1; occ&=occ-1
    return layout(reflected)


def canonical(raw):
    return min(raw[:24],reflected_layout(raw))


def pack(fen,teacher,outcome):
    if not 0<=teacher<=2000 or outcome not in (0,1,2): raise ValueError("invalid teacher or outcome")
    b=Board.from_fen(fen); white=b.turn=="w"
    pieces=[(sq^(56 if white else 0),"pnbrqk".index(pc.lower())+8*(white!=pc.isupper()))
            for sq,pc in b.pieces()]
    kings={pc:sq for sq,pc in pieces if pc in (5,13)}
    # Invert the trainer's frozen logistic link, not Stockfish/Mero raw cp.
    # This conversion is never added to the engine or used for material gates.
    cp=(-30000 if teacher==0 else 30000 if teacher==2000 else
        round(TEMPERATURE*math.log(teacher/(2000-teacher))))
    return layout(pieces)+struct.pack("<hBBB3x",cp,outcome,kings[5],kings[13]^56)


def build(sources,old,dest,smoke=False):
    train,valid=old/"train.bullet",old/"valid.bullet"
    if digest(train)!=OLD_TRAIN or digest(valid)!=OLD_VALID: raise ValueError("unexpected historical split")
    excluded={canonical(r[0]) for r in struct.iter_unpack("32s",valid.read_bytes())}
    probes=gzip.decompress((ROOT/"training/frontier-books/probe-layouts.bin.gz").read_bytes())
    if hashlib.sha256(probes).hexdigest()!=PROBES: raise ValueError("changed queen probe layouts")
    excluded.update(canonical(r[0]) for r in struct.iter_unpack("24s",probes))
    roots=reserved_roots()
    for epd in roots:
        excluded.add(canonical(pack(epd+" 0 5",1000,1)))
    seals=[]; seeds=set()
    for p in sources:
        meta=json.loads((p/"COMPLETE.json").read_text()); seed=meta["shard"]["seed"]
        if (seed in seeds or meta["teacher"]!=SF18 or meta["nodes"]!=16384 or meta["shard"]["mode"]!="active"
                or meta["shard"]["nodes"]!=5000 or digest(p/"labels.db")!=meta["labels_sha256"]):
            raise ValueError("unexpected, unsealed, or repeated teacher shard")
        if not smoke and (meta.get("protected_search_book")!=NEW_NET_BOOK or meta.get("reserved_roots")!=len(roots)
                or not meta.get("producer") or meta["producer"]["binary_sha256"]!=MERO8
                or meta["producer"]["ledger_sha256"]!=meta["ledger_sha256"] or meta["stride"]!=4
                or meta["shard"]["games"]!=256 or meta["shard"]["opening_plies"]!=8):
            raise ValueError("unexpected production provenance or search-book holdout")
        seeds.add(seed);seals.append(meta["labels_sha256"])
    dest.mkdir(parents=True,exist_ok=False)
    with tempfile.TemporaryDirectory(dir=dest) as scratch, sqlite3.connect(Path(scratch)/"layouts.db") as db:
        db.execute("CREATE TABLE samples(k BLOB PRIMARY KEY, seq BLOB, v INTEGER, r BLOB) WITHOUT ROWID")
        for p in sources:
            with sqlite3.connect((p/"labels.db").resolve().as_uri()+"?mode=ro",uri=True) as src:
                for group,root,fen,t,o in src.execute("SELECT split,root,fen,teacher,outcome FROM labels ORDER BY layout"):
                    if group!=partition(root) or root in roots: raise ValueError("invalid opening partition")
                    raw=pack(fen,t,o); k=canonical(raw)
                    if k in excluded: continue
                    # A validation layout wins any conflict, including color-reversed duplicates.
                    db.execute("INSERT INTO samples VALUES(?,?,?,?) ON CONFLICT(k) DO UPDATE SET v=1,r=excluded.r WHERE samples.v=0 AND excluded.v=1",
                               (k,hashlib.sha256(k).digest(),int(group=="valid"),raw))
            db.commit()
        n=db.execute("SELECT count(*) FROM samples WHERE v=0").fetchone()[0]
        if not n or (not smoke and n<MIN_TEACHER): raise InsufficientTeacherRows(n)
        db.execute("CREATE INDEX mix_order ON samples(v,seq,k)")
        rng=random.Random(31008103); valid_count=0
        with (dest/"train.bullet").open("xb") as out,train.open("rb") as base:
            for (raw,) in db.execute("SELECT r FROM samples WHERE v=0 ORDER BY seq,k"):
                block=[raw]
                while len(block)<4:
                    r=base.read(32)
                    if len(r)!=32: raise ValueError("not enough independent replay data")
                    key=canonical(r)
                    if key not in excluded and not db.execute("SELECT 1 FROM samples WHERE k=?",(key,)).fetchone():
                        block.append(r)
                rng.shuffle(block);out.write(b"".join(block))
        with (dest/"valid.bullet").open("xb") as out:
            for (raw,) in db.execute("SELECT r FROM samples WHERE v=1 ORDER BY seq,k LIMIT 32768"):
                out.write(raw); valid_count+=1
        if valid_count<16: raise ValueError("insufficient validation positions")
    report=dict(scope="smoke; not eligible for production" if smoke else "production training data",
                strong_teacher_rows=n,replay_rows=3*n,valid=valid_count,teacher_sources=seals,
                previous_train=OLD_TRAIN,previous_holdout=OLD_VALID,queen_layouts_sha256=PROBES,
                train_sha256=digest(dest/"train.bullet"),valid_sha256=digest(dest/"valid.bullet"))
    # The pinned Bullet importer verifies these exact hashes and record counts
    # before selecting a quantized checkpoint. COMPLETE is published last.
    split=dict(schema="frontier-mixed-v1",scope=report["scope"],protected_search_book=NEW_NET_BOOK,
               reserved_roots=len(roots),groups={
                   "train":dict(positions=n*4,sha256=report["train_sha256"]),
                   "valid":dict(positions=valid_count,sha256=report["valid_sha256"])})
    (dest/"split.json").write_text(json.dumps(split,indent=2)+"\n")
    (dest/"COMPLETE.json").write_text(json.dumps(report,indent=2)+"\n")
    return report


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("old_split",type=Path);p.add_argument("new_dir",type=Path)
    p.add_argument("sources",type=Path,nargs="+");p.add_argument("--smoke",action="store_true")
    a=p.parse_args();print(build(a.sources,a.old_split,a.new_dir,a.smoke))
