"""Run only the pinned M4 kernel candidate against the released Mero 8 binary."""
import argparse
import fcntl
import gzip
import json
from pathlib import Path
import subprocess
import sys

from scripts.frontier_rating import ROOT, burn_book, digest, powered

RESERVATIONS = {
    "compact384-r1": (31008103, "38492b5b65f1613ea06b78880e4de51b69d4ba0c92eb51d7b3ec95e1e78852db"),
    "compact384-confirm": (31008104, "f707f7efa77361024bd56a1ea18c1e647b47047035e30fc635a1b49f38f741b2"),
    "compact384-confirm-r2": (31008105, "40b409703cfbd8ae75367c72bcece8ee9c37ecea3a5dffc17afabde43b0b37d3"),
}

def arguments(harness,candidate,baseline,book,destination,baseline_sha):
    # scripts.run_sprt has five positional paths. Do not pass Fastchess's CLI
    # or a similarly named wrapper's arguments to this entry point.
    return [sys.executable,"-u","-m","scripts.run_sprt",harness,candidate,baseline,book,destination,
            "--baseline-sha",baseline_sha,"--fresh","--jobs","4"]


def validate_cli(research,harness,candidate,baseline,book,output):
    # Deliberately wrong control fingerprint: the REAL parser, power guard
    # and opening replayer must reach the control check, before any game starts.
    dest=output/"preflight-no-tournament"
    args=arguments(harness,candidate,baseline,book,dest,"0"*64)
    check=subprocess.run(args,cwd=research,text=True,capture_output=True,timeout=90)
    if (check.returncode!=1 or dest.exists() or not check.stderr.rstrip().endswith(
            "ValueError: fresh strength tests require the pinned release executable")):
        raise RuntimeError("runner preflight failed; book not consumed: "+check.stderr[-500:])


def verify_interruption(path):
    incident=json.loads((ROOT/"backtests/frontier-confirm-power-interruption.json").read_text())
    if (not path.is_dir() or any(digest(path/key)!=sig for key,sig in incident["audit_sha256"].items())):
        raise ValueError("retry only the registered interrupted confirmation, never a clean negative test")
    result=json.loads((path/"result.json").read_text())
    if (result["interrupted"]!=incident["root_cause_reported_by_watchdog"] or result["games"]!=incident["games_discarded"]
            or result["status"]!="invalid: interrupted or failed"):
        raise ValueError("not the registered external power failure")


def run(research, baseline, candidate, output, primary=None, interrupted=None):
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
        name="compact384-r1" if primary is None else "compact384-confirm"
        if primary is not None:
            from scripts.frontier_pair_audit import audit
            if audit(primary/"sprt","compact384-r1")["decision"]!="H1":
                raise ValueError("a verified win on the primary book is required")
        if interrupted is not None:
            if primary is None:raise ValueError("a retry still requires the independently audited primary win")
            verify_interruption(interrupted/"sprt")
            name="compact384-confirm-r2"
        seed,book_sha=RESERVATIONS[name]
        output.mkdir(parents=True,exist_ok=False)
        for ext in ("epd","json"):
            p=ROOT/f"training/frontier-books/{name}.{ext}.gz"
            (output/f"{name}.{ext}").write_bytes(gzip.decompress(p.read_bytes()))
        book=output/f"{name}.epd"
        manifest=json.loads(book.with_suffix(".json").read_text())
        if (digest(book)!=book_sha or manifest["seed"]!=seed or
                manifest["control_sha256"]!=digest(baseline)):
            raise ValueError("different search book or screening engine")
        validate_cli(research,harness,candidate,baseline,book,output)
        powered()
        args=arguments(harness,candidate,baseline,book,output/"sprt",digest(baseline))
        burn_book(lock.parent,digest(book),digest(candidate))
        return subprocess.run(args,cwd=research,check=False).returncode


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("research","baseline","candidate","output"):p.add_argument(key,type=Path)
    p.add_argument("--confirm-primary",type=Path,help="independently audit this primary before confirming")
    p.add_argument("--retry-interrupted",type=Path,help="retired confirmation directory; requires --confirm-primary")
    a=p.parse_args()
    raise SystemExit(run(*(v.resolve() for v in (a.research,a.baseline,a.candidate,a.output)),
                         primary=a.confirm_primary.resolve() if a.confirm_primary else None,
                         interrupted=a.retry_interrupted.resolve() if a.retry_interrupted else None))
