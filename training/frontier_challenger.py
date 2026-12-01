"""Compare deployed nets on a common target; don't spend match books on failed fits."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import struct
import subprocess

from chess_ai.board import Board
from scripts.frontier_rating import digest, ROOT
from training.frontier_mix import OLD_TRAIN, OLD_VALID, TEMPERATURE, reflected_layout
from training.frontier_train import qualifies


def exclude_replay(records,training,expected_hash):
    wanted=set()
    for row in records:
        key=row[:24]
        wanted.update((key,reflected_layout(row)))
    collisions=set()
    h=hashlib.sha256()
    with training.open("rb") as f:
        while block:=f.read(32*32768):
            h.update(block)
            for (layout,) in struct.iter_unpack("24s8x",block):
                if layout in wanted:collisions.add(layout)
    if h.hexdigest()!=expected_hash:raise ValueError("historical corpus changed")
    return [r for r in records if r[:24] not in collisions and reflected_layout(r) not in collisions]


def fen(raw):
    occ=int.from_bytes(raw[:8],"little")
    b=Board(castling_rights=set())
    for i in range(occ.bit_count()):
        sq=(occ&-occ).bit_length()-1
        pc=(raw[8+i//2]>>(4*(i%2)))&15
        b.squares[sq^56]="PNBRQKpnbrqk"[(pc&7)+6*bool(pc&8)]
        occ&=occ-1
    return b.to_fen()


def probability(cp):
    return 1/(1+math.exp(-cp/TEMPERATURE))


def errors(engine,rows):
    fens="".join(fen(r)+"\n" for r in rows)
    scores=subprocess.run([engine,"--static-scores"],input=fens,text=True,capture_output=True,check=True,timeout=90)
    mixed=[];teacher=[];outcome=[]
    for row,cp in zip(rows,scores.stdout.splitlines(),strict=True):
        label,wdl=struct.unpack_from("<hB",row,24)
        p=probability(int(cp));q=probability(label);z=wdl/2
        mixed.append((p-(q+z)/2)**2);teacher.append((p-q)**2);outcome.append((p-z)**2)
    if not rows:raise ValueError("empty evaluation set")
    return dict(rows=len(rows),mixed_mse=math.fsum(mixed)/len(rows),
                teacher_mse=math.fsum(teacher)/len(rows),outcome_brier=math.fsum(outcome)/len(rows))


def readrows(path,sig):
    raw=path.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=sig:raise ValueError("changed validation data")
    return [r[0] for r in struct.iter_unpack("32s",raw)]


def compare(historical,audit,fit,dest):
    if dest.exists():raise FileExistsError(dest)
    q=json.loads((fit/"qualification.json").read_text())
    old=fit/"control/mwahaha-engine"; new=fit/"native/mwahaha-engine"
    expected=json.loads((ROOT/"backtests/frontier-compact384.json").read_text())["binary_sha256"]["candidate"]
    if (digest(old)!=expected or q["same_source_control_sha256"]!=expected or digest(new)!=q["binary_sha256"]
            or q["weights_sha256"]!=digest(fit/"selected/weights.bin") or
            (q["train_sha256"],q["valid_sha256"],q["wdl_weight"])!=(OLD_TRAIN,OLD_VALID,0.65) or
            q["passed"]!=qualifies(q["original"],q["supplementary"])):
        raise ValueError("different candidate, control, recipe or gates")
    first=json.loads((audit/"COMPLETE.json").read_text())
    if first["seeds"]!=list(range(31009000,31009004)) or first["teacher_spot_checks"]!=32:
        raise ValueError("first-batch audit required")
    fresh=readrows(audit/"smoke/valid.bullet",first["smoke_mix"]["valid_sha256"])
    honest=exclude_replay(fresh,historical/"train.bullet",OLD_TRAIN)
    if len(honest)<512:raise ValueError("not enough previously unseen teacher positions")
    out={}
    for name,rows in (("historical",readrows(historical/"valid.bullet",OLD_VALID)),("fresh",honest)):
        out[name]={k:errors(exe,rows) for k,exe in (("control",old),("candidate",new))}
    relative={k:v["candidate"]["mixed_mse"]/v["control"]["mixed_mse"] for k,v in out.items()}
    result=dict(match_eligible=q["passed"] and relative["historical"]<=1.01 and relative["fresh"]<1,
                weights_sha256=q["weights_sha256"],candidate=q["binary_sha256"],control=expected,
                queen_pass=q["passed"],fresh_removed_as_historical_collisions=len(fresh)-len(honest),
                comparison=out,mixed_loss_ratios=relative,scope="development screening only; not Elo")
    with dest.open("x") as f:json.dump(result,f,indent=2)
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("old","audit","fit","output"):p.add_argument(k,type=Path)
    a=p.parse_args()
    print(json.dumps(compare(a.old,a.audit,a.fit,a.output),indent=2))
