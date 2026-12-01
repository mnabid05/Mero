import gzip
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from chess_ai.backtest import opening_board
from scripts import frontier_rating as rating
from scripts.frontier_baseline2700 import BOOK,BOOK_SHA
from chess_ai.opening_book import load_book
from training.frontier_batch import MERO8,recover_games
from training.frontier_challenger import exclude_replay,fen
from training.frontier_holdout import reserved_roots
from training.frontier_mix import pack,reflected_layout
from training.frontier_powered import supervise
from training.frontier_train import historical_split


class Frontier2700Tests(unittest.TestCase):
    def test_new_exams_are_unplayed_slices_of_old_holdouts(self):
        for name,suite in rating.books(2700).items():
            archive=rating.ROOT/"backtests"/f"mero-8-{name}.epd.gz"
            epds=gzip.decompress(archive.read_bytes()).decode().splitlines()
            start={"primary":1744,"confirmation":1000}[name]
            self.assertEqual([" ".join(opening_board(m).to_fen().split()[:4]) for _,m in suite],epds[start:start+256])
        self.assertEqual(len(reserved_roots()),3024)
        trial=load_book(BOOK)
        self.assertEqual(rating.digest(BOOK),BOOK_SHA)
        old=gzip.decompress((rating.ROOT/"backtests/mero-8-primary.epd.gz").read_bytes()).decode().splitlines()
        self.assertEqual([" ".join(opening_board(m).to_fen().split()[:4]) for _,m in trial],old[1500:1516])

    def test_fresh_development_examples_drop_old_layouts_in_both_orientations(self):
        a=pack("4k3/8/8/8/8/2N5/PP6/4K3 w - - 0 1",1100,2)
        b=pack("4k3/8/8/8/8/2B5/PP6/4K3 w - - 0 1",1100,2)
        self.assertEqual(pack(fen(b),1100,2),b)
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/"train.bullet"
            for prefix in (a[:24],reflected_layout(a)):
                raw=prefix+bytes(8);path.write_bytes(raw)
                self.assertEqual(exclude_replay([a,b],path,hashlib.sha256(raw).hexdigest()),[b])
            with self.assertRaisesRegex(ValueError,"historical corpus"):exclude_replay([a],path,"bad")

    def test_ablation_is_not_a_backdoor_for_smoke_data(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);(p/"split.json").write_text("{}")
            with self.assertRaisesRegex(ValueError,"frozen Mero 8"):historical_split(p)

    def test_interrupted_labelling_reuses_only_exact_sealed_games(self):
        with tempfile.TemporaryDirectory() as d:
            base=Path(d);attempt=base/"attempt-0000";g=attempt/"games";g.mkdir(parents=True)
            for n in ("positions.bullet","games.tsv"):(g/n).write_bytes(n.encode())
            (g/"COMPLETE.json").write_text(json.dumps(dict(seed=12,games=256,nodes=5000,opening_plies=8,mode="active")))
            (g/"producer.json").write_text(json.dumps(dict(binary_sha256=MERO8,ledger_sha256=rating.digest(g/"games.tsv"),
                                                        records_sha256=rating.digest(g/"positions.bullet"))))
            self.assertEqual(recover_games([attempt],base/"copy",12),"attempt-0000")
            self.assertEqual((base/"copy/games.tsv").read_bytes(),b"games.tsv")
            (g/"games.tsv").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError,"changed"):recover_games([attempt],base/"bad",12)
            self.assertFalse((base/"bad").exists())

    def test_only_power_fault_is_retried_after_a_stable_interval(self):
        with tempfile.TemporaryDirectory() as d:
            log=Path(d)/"log";t=[0];calls=[]
            def task():
                calls.append(t[0])
                if len(calls)==1:raise rating.PowerUnavailable("unplugged")
                return False
            self.assertFalse(supervise(task,log,check=lambda:None,now=lambda:t[0],sleep=lambda s:t.__setitem__(0,t[0]+s)))
            self.assertEqual(calls,[0,70])
            self.assertEqual([json.loads(s)["event"] for s in log.read_text().splitlines()],
                             ["power_interrupted","power_restored","qualification"])
            def invalid():raise ValueError("bad shard")
            with self.assertRaisesRegex(ValueError,"bad shard"):supervise(invalid,log,check=lambda:None)
