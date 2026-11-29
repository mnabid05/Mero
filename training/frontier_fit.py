"""Pilot: fine-tune only Mero 8's eight SCReLU heads from stronger WDL labels."""
import argparse
import json
import math
from pathlib import Path
import random
import sqlite3
import struct

import torch
from chess_ai.board import Board
from training.features import indices, flip, PADDING
from training.screlu_wire import pack, unpack, STANDALONE_MAGIC
from scripts.frontier_rating import digest, SF18
from scripts.build_native import RELEASE_WEIGHTS, RELEASE_SHA256

TEMPERATURE = 204.1159224622891  # frozen Mero 8 cp-to-outcome link
BASE_TRAIN = "45408fcaeedff7cb798f2cdac6d6c27b1ec912b28cc24a426d10d419dc704c74"


def tensors(rows, ft, bias):
    hidden, buckets, targets, teacher, outcomes = [],[],[],[],[]
    for fen,w,o in rows:
        b=Board.from_fen(fen); ids=indices(b)
        other=list(map(flip,ids))
        if b.turn=="b": ids,other=other,ids
        ids,other=(x+[PADDING]*(32-len(x)) for x in (ids,other))
        hidden.append((ids,other)); buckets.append(min(7,(sum(i!=PADDING for i in ids)-2)//4))
        teacher.append(w/2000); outcomes.append(o/2)
        targets.append(.75*w/2000+.25*o/2)
    acc=ft[torch.tensor(hidden)].sum(dim=2)+bias
    # These are exactly integral and representable in float32.
    x=acc.clamp(0,255).square().flatten(1)
    return x,torch.tensor(buckets),*(torch.tensor(a) for a in (targets,teacher,outcomes))


def replay_batch(path, count, seen, ft, bias):
    """Use the original shuffled training split only, never its validation rows."""
    if digest(path)!=BASE_TRAIN: raise ValueError("expected the frozen Mero 8 training split")
    n=path.stat().st_size//32
    rng=random.Random(28011102); chosen=set(); rows=[]
    with path.open("rb") as f:
        while len(rows)<count:
            i=rng.randrange(n)
            if i in chosen: continue
            chosen.add(i); f.seek(32*i)
            occ,pcs,score,result=struct.unpack("<Q16shB5x",f.read(32))
            ids=[]
            while occ:
                sq=(occ&-occ).bit_length()-1; j=len(ids)
                pc=(pcs[j//2]>>(4*(j%2)))&15
                ids.append(((pc&7)+(6 if pc&8 else 0))*64+(sq^56));occ&=occ-1
            reflected=list(map(flip,ids))
            key=",".join(map(str,min(sorted(ids),sorted(reflected))))
            if key in seen: continue
            seen.add(key)
            k=len(ids); pad=[PADDING]*(32-k)
            rows.append(([ids+pad,reflected+pad],min(7,(k-2)//4),score,result/2))
    blocks=[]
    for i in range(0,count,128):
        ids,bk,cp,out=map(torch.tensor,zip(*rows[i:i+128]))
        x=(ft[ids].sum(2)+bias).clamp(0,255).square().flatten(1)
        p=(cp/TEMPERATURE).sigmoid()
        blocks.append((x,bk,(p+out)/2,p,out))
    return tuple(torch.cat(a) for a in zip(*blocks,strict=True))


def metrics(x,buckets,targets,teacher,outcomes,head,out):
    # Integer evaluation, including truncation toward zero as deployed in C++.
    with torch.no_grad():
        a=head.detach().cpu().round().long(); b=out.detach().cpu().round().long()
        cp=torch.div(400*((x.long()*a[buckets]).sum(1)+b[buckets]*255),
                     255*255*64,rounding_mode="trunc")
        prob=(cp/TEMPERATURE).sigmoid()
        return {k:float((prob-y).square().mean()) for k,y in
                (("mixed_mse",targets),("teacher_mse",teacher),("outcome_brier",outcomes))}


def run(labels,dest,epochs=8,replay=None):
    if digest(RELEASE_WEIGHTS)!=RELEASE_SHA256 or not 1<=epochs<=32:
        raise ValueError("invalid starting weights or schedule")
    seal=json.loads((labels/"COMPLETE.json").read_text())
    if seal["teacher"]!=SF18 or digest(labels/"labels.db")!=seal["labels_sha256"]:
        raise ValueError("unsealed or changed teacher database")
    blob=RELEASE_WEIGHTS.read_bytes()
    if blob[:8]!=STANDALONE_MAGIC: raise ValueError("expected standalone release")
    ft0,bias0,h0,o0=unpack(blob); width=len(bias0)
    ft=torch.zeros((769,width)); ft[:768]=torch.tensor(ft0.tolist()).reshape(768,width)
    bias=torch.tensor(bias0.tolist()); groups={}
    torch.set_num_threads(1)
    with sqlite3.connect((labels/"labels.db").as_uri()+"?mode=ro",uri=True) as db:
        for k in ("train","valid"):
            n=db.execute("SELECT count(*) FROM labels WHERE split=?",(k,)).fetchone()[0]
            if not 16<=n<=32768: raise ValueError("head-only pilot expects 16–32768 positions per split")
            rows=db.execute("SELECT fen,teacher,outcome FROM labels WHERE split=? ORDER BY layout",(k,))
            chunks=[]
            while batch:=rows.fetchmany(128): chunks.append(tensors(batch,ft,bias))
            groups[k]=tuple(torch.cat(a) for a in zip(*chunks,strict=True))
        new_train=len(groups["train"][1])
        if replay:
            layouts={r[0] for r in db.execute("SELECT layout FROM labels")}
            old=replay_batch(replay,3*new_train,layouts,ft,bias)
            groups["train"]=tuple(torch.cat((a,b)) for a,b in zip(groups["train"],old,strict=True))
    # Optimize directly in serialized weight units. The transformer never moves.
    h=torch.nn.Parameter(torch.tensor(h0.tolist(),dtype=torch.float32).reshape(8,2*width))
    o=torch.nn.Parameter(torch.tensor(o0.tolist(),dtype=torch.float32))
    before=metrics(*groups["valid"],h,o)
    opt=torch.optim.AdamW([h,o],lr=.06,weight_decay=0.)
    rng=torch.Generator().manual_seed(28011101)
    x,b,y,_,_=groups["train"]; size=64
    steps=epochs*math.ceil(len(b)/size)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=steps,eta_min=.003)
    for _ in range(epochs):
        for idx in torch.randperm(len(b),generator=rng).split(size):
            q=lambda t:t+(t.round()-t).detach()
            cp=400*((x[idx]*q(h)[b[idx]]).sum(1)+255*q(o)[b[idx]])/(255*255*64)
            loss=((cp/TEMPERATURE).sigmoid()-y[idx]).square().mean()
            opt.zero_grad();loss.backward();opt.step();sched.step()
    after=metrics(*groups["valid"],h,o)
    quant=lambda row:row.detach().round().int().flatten().tolist()
    output=pack((ft0,bias0,quant(h),quant(o)),width=width);unpack(output)
    dest.mkdir(parents=True,exist_ok=False)
    (dest/"weights.bin").write_bytes(output)
    report=dict(scope="offline CPU pilot only; never an Elo test",initial=RELEASE_SHA256,
                trained=digest(dest/"weights.bin"),data=seal["labels_sha256"],
                train=len(b),distilled_rows=new_train,replay_rows=len(b)-new_train,
                replay_source=BASE_TRAIN if replay else None,valid=len(groups["valid"][1]),epochs=epochs,
                search_wdl_fraction=.75,actual_game_fraction=.25,before=before,after=after)
    (dest/"report.json").write_text(json.dumps(report,indent=2)+"\n")
    return report


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("labels","destination"): p.add_argument(key,type=Path)
    p.add_argument("--replay",type=Path,help="mix three frozen Mero 8 training rows per distilled row")
    a=p.parse_args();print(json.dumps(run(a.labels.resolve(),a.destination,replay=a.replay),indent=2))
