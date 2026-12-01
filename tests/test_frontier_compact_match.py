import argparse
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from scripts.frontier_compact_match import RESERVATIONS, arguments, validate_cli, verify_interruption
from scripts.frontier_pair_audit import paired_results
from scripts.frontier_sprt_status import summarize


class CompactMatchTests(unittest.TestCase):
    def test_reserved_layout_uses_five_positional_paths(self):
        paths=list(map(Path,("fastchess","candidate","baseline","book.epd","output")))
        args=arguments(*paths,"control-sha")
        parser=argparse.ArgumentParser()
        for name in ("fastchess","candidate","baseline","book","output"):
            parser.add_argument(name,type=Path)
        parser.add_argument("--baseline-sha")
        parser.add_argument("--jobs",type=int)
        parser.add_argument("--fresh",action="store_true")
        parsed=parser.parse_args(list(map(str,args[4:])))
        self.assertEqual([getattr(parsed,key) for key in ("fastchess","candidate","baseline","book","output")],paths)
        self.assertEqual((parsed.baseline_sha,parsed.jobs,parsed.fresh),("control-sha",4,True))

    def test_ambiguous_preflight_is_not_success(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            for code,err in [(0,""),(2,"usage: runner"),(1,"different failure")]:
                with patch("scripts.frontier_compact_match.subprocess.run",
                           return_value=subprocess.CompletedProcess([],code,stderr=err)), self.assertRaises(RuntimeError):
                    validate_cli(root,root,root,root,root,root)

    def test_new_books_are_distinct_and_not_original_reservation(self):
        import gzip,hashlib
        folder=Path(__file__).resolve().parents[1]/"training/frontier-books"
        seen=set()
        for name in ("compact384","new-net",*RESERVATIONS):
            raw=gzip.decompress((folder/f"{name}.epd.gz").read_bytes())
            info=json.loads(gzip.decompress((folder/f"{name}.json.gz").read_bytes()))
            key=hashlib.sha256(raw).hexdigest()
            self.assertEqual(key,info["sha256"])
            if name in RESERVATIONS:self.assertEqual((info["seed"],key),RESERVATIONS[name])
            roots=set(raw.splitlines())
            self.assertEqual(len(roots),2000)
            self.assertTrue(seen.isdisjoint(roots))
            seen.update(roots)

    def test_independent_audit_rejects_missing_partner(self):
        with self.assertRaises(ValueError):
            paired_results(["Finished game 1 (New vs Main): 1-0 {White mates}","Ptnml(0-2): [0, 0, 0, 0, 1]"])

    def test_clean_negative_cannot_be_retried_as_a_power_failure(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)
            for name in ("match.log","result.json","config.json","inputs.json"):
                (p/name).write_text('{"status":"H0"}')
            with self.assertRaisesRegex(ValueError,"never a clean negative"):
                verify_interruption(p)

    def test_published_trials_replay_without_the_original_mac(self):
        import gzip,hashlib
        directory=Path(__file__).resolve().parents[1]/"backtests"
        reports=sorted(directory.glob("frontier-compact-*.json"))
        self.assertIn(directory/"frontier-compact-primary.json",reports)
        for path in reports:
            m=json.loads(path.read_text()); compressed=(directory/m["log"]).read_bytes()
            self.assertEqual(hashlib.sha256(compressed).hexdigest(),m["log_gz_sha256"])
            raw=gzip.decompress(compressed)
            self.assertEqual(hashlib.sha256(raw).hexdigest(),m["audit"]["log_sha256"])
            lines=raw.decode().splitlines()
            self.assertEqual(summarize(lines),m["status"])
            self.assertEqual(paired_results(lines)["pentanomial"],m["audit"]["pentanomial"])
            self.assertEqual(RESERVATIONS[m["reservation"]],(m["seed"],m["audit"]["sha256"]["book"]))
