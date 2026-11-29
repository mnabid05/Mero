import json
import unittest
import struct
import tempfile
from pathlib import Path
from unittest.mock import patch
from chess_ai.board import Board
from scripts import frontier_rating as rating
from training.frontier_labels import parse_label, quiet, verify_game
from training.frontier_mix import canonical, pack


class FrontierTests(unittest.TestCase):
    def test_both_books_are_unplayed_subsets_of_the_training_holdout(self):
        import gzip
        from chess_ai.backtest import opening_board
        for name,book in rating.books().items():
            archive=rating.ROOT/"backtests"/f"mero-8-{name}.epd.gz"
            epds=gzip.decompress(archive.read_bytes()).decode().splitlines()
            start={"primary":1000,"confirmation":1500}[name]
            self.assertEqual([" ".join(opening_board(moves).to_fen().split()[:4]) for _,moves in book],
                             epds[start:start+256])

    def test_historical_2300_anchor_is_not_a_3000_result(self):
        report=json.loads((rating.ROOT/"backtests/mero-8-stockfish18-2300.json").read_text())
        with self.assertRaisesRegex(ValueError,"registered"):
            rating.assess(report,[],report["provenance"]["candidate"]["executable_sha256"])
        self.assertLess(rating.lower_bound([.5]*256),.5)
        self.assertGreater(rating.lower_bound([.60]*256),.5)

    def test_invalid_power_refuses_to_start(self):
        with patch.object(rating.platform,"system",return_value="Darwin"):
            for s in ["Now drawing from 'Battery Power'", "Now drawing from 'AC Power'\n InternalBattery 72%; discharging",
                      "Now drawing from 'AC Power'\n InternalBattery 13%; charging"]:
                with patch.object(rating.subprocess,"check_output",return_value=s), self.assertRaises(RuntimeError):
                    rating.powered()

    def test_teacher_uses_last_exact_principal_variation_from_movers_perspective(self):
        line="info depth 9 multipv 1 score cp 33 wdl 700 200 100 nodes 4000 pv e2e4 e7e5"
        self.assertEqual(parse_label([line,"bestmove e2e4"]),("e2e4",1600))
        for last in [line.replace("cp 33","mate 1"), line.replace("cp 33","cp 33 lowerbound"),
                     line.replace("pv e2e4","pv d2d4")]:
            self.assertIsNone(parse_label([line,last,"bestmove e2e4"]))
        with self.assertRaisesRegex(ValueError,"WDL"):
            parse_label([line.replace("700","701"),"bestmove e2e4"])

    def test_en_passant_and_promotions_are_not_quiet(self):
        for fen,move in [("4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1","e5d6"),
                         ("4k3/P7/8/8/8/8/8/4K3 w - - 0 1","a7a8n")]:
            b=Board.from_fen(fen)
            self.assertFalse(quiet(b,b.find_legal_move(move)))

    def test_checkmate_in_random_opening_is_a_valid_game_and_has_no_labels(self):
        seq="f2f3 c7c6 g2g3 d8c7 h2h4 c7g3".split()
        verify_game(seq,0,"checkmate")
        with self.assertRaisesRegex(ValueError,"outcome"):
            verify_game(seq,2,"checkmate")

    def test_bullet_encoding_preserves_mover_wdl_and_finite_training_link(self):
        f="4k3/8/3p4/8/2P5/8/8/4K3 w - - 0 1"
        g="4k3/8/8/2p5/8/3P4/8/4K3 b - - 0 1"
        a=pack(f,1000,0);b=pack(g,1000,0)
        self.assertEqual(a,b)
        for label,cp in ((0,-30000),(1000,0),(2000,30000)):
            row=pack(f,label,2)
            self.assertEqual(struct.unpack_from("<hB",row,24),(cp,2))
            self.assertEqual(canonical(row),canonical(a))
        self.assertEqual(canonical(a),canonical(pack(f.replace(" w "," b "),1000,0)))

    def test_sustained_jobs_fail_before_creating_outputs_on_battery(self):
        from training.frontier_batch import batch
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); lock=root/".generator.lock";lock.touch()
            with patch("training.frontier_batch.digest",side_effect=[
                    "175f5bef17bb427bd5b9770a3bea65503d0ccc32606db6a558a736a73fb17a16",rating.SF18]), \
                 patch("training.frontier_batch.powered",side_effect=RuntimeError("discharging")), self.assertRaises(RuntimeError):
                batch(root/"a",root/"b",lock,root/"out",1,1)
            self.assertFalse((root/"out").exists())

    def test_new_output_directory_cannot_reuse_a_consumed_book(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            rating.burn_book(root,rating.BOOKS["primary"],"first")
            with self.assertRaises(FileExistsError):
                rating.burn_book(root,rating.BOOKS["primary"],"second")
            rating.burn_book(root,rating.BOOKS["confirmation"],"first")
