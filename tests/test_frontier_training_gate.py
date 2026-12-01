import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from training.frontier_holdout import NEW_NET_BOOK
from training.frontier_mix import OLD_TRAIN, OLD_VALID, PROBES
from training.frontier_train import production_split, qualifies
from training.frontier_campaign import completed, next_size, verify_starter
from training.frontier_sample_audit import expected_score, sample


class TrainingGateTests(unittest.TestCase):
    def test_campaign_refuses_an_audit_from_different_shards(self):
        with tempfile.TemporaryDirectory() as d:
            sources=[]
            for i in range(4):
                p=Path(d)/str(i);p.mkdir()
                (p/"COMPLETE.json").write_text(json.dumps(dict(labels_sha256=str(i),shard=dict(positions=24))))
                sources.append((i,p))
            report=dict(seeds=list(range(31009000,31009004)),sample_hashes=list("0123"),games=1024,
                        teacher_spot_checks=32,rust_oracle_full_shard_records=24,release_search_replays=8,
                        smoke_mix=dict(strong_teacher_rows=6))
            verify_starter(report,sources)
            with self.assertRaisesRegex(ValueError,"independent audit"):
                verify_starter(dict(report,sample_hashes=list("0124")),sources)

    def test_audit_sample_is_order_independent_and_covers_both_colors_per_split(self):
        rows=[(f"{i}-{g}-{t}",g,"root",i,"placement "+t,500,1) for g in ("train","valid")
              for t in ("b","w") for i in range(12)]
        picked=sample(rows,"salt",2)
        self.assertEqual(len(picked),8)
        self.assertEqual(picked,sample(reversed(rows),"salt",2))
        with self.assertRaisesRegex(ValueError,"coverage"):sample(rows[:12],"salt",2)

    def test_replayed_wdl_is_independently_derived_from_wins_minus_losses(self):
        line="info depth 10 multipv 1 score cp -9 wdl 22 935 43 nodes 16386 pv d2d4 d7d5"
        self.assertEqual(expected_score([line,"bestmove d2d4"]),("d2d4",979))
        with self.assertRaisesRegex(ValueError,"principal"):expected_score([line,"bestmove d2d3"])
        with self.assertRaisesRegex(ValueError,"WDL"):expected_score([line.replace("935","936"),"bestmove d2d4"])

    def test_bounded_extension_uses_actual_sealed_yield_and_stops_at_cap(self):
        self.assertEqual(next_size(4,12000,2_500_000,1400,4),68)
        self.assertEqual(next_size(900,2_400_000,2_500_000,1400,4),940)
        self.assertEqual(next_size(8,1000,3000,13,4),13)
        with self.assertRaisesRegex(ValueError,"exhausted"):next_size(13,1000,3000,13,4)

    def test_only_sealed_single_attempts_contribute_and_seeds_must_match(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            a=root/"shard-00000/attempt-0000/labels"
            partial=root/"shard-00001/attempt-0000/labels"
            for p in (a,partial):p.mkdir(parents=True)
            (a/"COMPLETE.json").write_text('{"shard":{"seed":31009000}}')
            self.assertEqual(completed(root),[(0,a)])
            (partial/"COMPLETE.json").write_text('{"shard":{"seed":31009000}}')
            with self.assertRaisesRegex(ValueError,"seed"):completed(root)

    def test_small_data_cannot_reach_the_trainer(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            (root/"COMPLETE.json").write_text('{"scope":"smoke; not eligible for production"}')
            with self.assertRaisesRegex(ValueError,"smoke"):
                production_split(root)

    def test_validate_both_hashes_and_actual_file_lengths(self):
        # Sparse files exercise the true 10M-row limit. Mock the hash only,
        # so CI doesn't read 320 MB of zeroes for this metadata contract test.
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            n=2_500_000
            train_sig="a"*64; valid_sig=hashlib.sha256(bytes(16*32)).hexdigest()
            seal=dict(scope="production training data",strong_teacher_rows=n,replay_rows=3*n,valid=16,
                      previous_train=OLD_TRAIN,previous_holdout=OLD_VALID,queen_layouts_sha256=PROBES,
                      train_sha256=train_sig,valid_sha256=valid_sig)
            split=dict(schema="frontier-mixed-v1",scope=seal["scope"],protected_search_book=NEW_NET_BOOK,
                       reserved_roots=3024,groups=dict(train=dict(positions=4*n,sha256=train_sig),
                                                       valid=dict(positions=16,sha256=valid_sig)))
            for fn,obj in (("COMPLETE",seal),("split",split)):
                (root/(fn+".json")).write_text(json.dumps(obj))
            with (root/"train.bullet").open("xb") as f: f.truncate(4*n*32)
            (root/"valid.bullet").write_bytes(bytes(16*32))
            with patch("training.frontier_train.digest",side_effect=lambda p:train_sig if p.stem=="train" else hashlib.sha256(p.read_bytes()).hexdigest()):
                self.assertEqual(production_split(root),split)
                (root/"valid.bullet").write_bytes(bytes([1])*(16*32))
                with self.assertRaisesRegex(ValueError,"valid data"):production_split(root)
                (root/"train.bullet").write_bytes(b"")
                with self.assertRaisesRegex(ValueError,"train data"):production_split(root)

    def test_queen_cutoffs_are_inclusive_and_both_panels_must_pass(self):
        a=dict(n=248,median_cp=850,nonpositive=0)
        b=dict(n=274,median_cp=1000,nonpositive=0,passed=True)
        self.assertTrue(qualifies(a,b))
        self.assertFalse(qualifies(dict(a,median_cp=849.5),b))
        self.assertFalse(qualifies(a,dict(b,median_cp=1000.5)))
        self.assertFalse(qualifies(a,dict(b,nonpositive=1)))
