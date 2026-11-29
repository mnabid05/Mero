"""Run only the pinned M4 kernel candidate against the released Mero 8 binary."""
import argparse
import fcntl
import gzip
import json
from pathlib import Path
import subprocess
import sys

from scripts.frontier_rating import ROOT, burn_book, digest, powered


def run(research, baseline, candidate, output):
    powered()
    evidence=json.loads((ROOT/"backtests/frontier-compact384.json").read_text())
    if {k:digest(p) for k,p in (("baseline",baseline),("candidate",candidate))} != evidence["binary_sha256"]:
        raise ValueError("the compact-head SPRT is reserved for the pinned binaries")
    harness=research/"build/tools/fastchess/fastchess"
    if digest(harness)!="0baffd067ee2df163c18b3b6707decf8feb50e1767d540f13cf5c1a9fd5304dd":
        raise ValueError("unexpected harness")
    lock=research/"build/mero20m-01/.generator.lock"
    with lock.open("r") as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        output.mkdir(parents=True,exist_ok=False)
        for ext in ("epd","json"):
            p=ROOT/f"training/frontier-books/compact384.{ext}.gz"
            (output/f"compact384.{ext}").write_bytes(gzip.decompress(p.read_bytes()))
        book=output/"compact384.epd"
        manifest=json.loads((output/"compact384.json").read_text())
        if (digest(book)!="676ee2920938266667fc71cbefcc6251960f7836ee4937c546de041078642253" or
                manifest["seed"]!=31008101 or manifest["control_sha256"]!=digest(baseline)):
            raise ValueError("different search book or screening engine")
        args=[sys.executable,"-u","-m","scripts.run_sprt","--fastchess",harness,"--candidate",candidate,
              "--baseline",baseline,"--baseline-sha",digest(baseline),"--book",book,"--fresh",
              "--jobs","4","--output",output/"sprt"]
        burn_book(lock.parent,digest(book),digest(candidate))
        return subprocess.run(args,cwd=research,check=False).returncode


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("research","baseline","candidate","output"):p.add_argument(key,type=Path)
    a=p.parse_args()
    raise SystemExit(run(*(v.resolve() for v in (a.research,a.baseline,a.candidate,a.output))))
