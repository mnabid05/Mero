# Working toward 3000

The release is still Mero 8. It estimated at 2477 (paired range 2344–2610)
against Stockfish 18's **2300 setting**, at 100 ms/move with four Mero threads
to one. We do not project another 523 Elo from node speed or training loss.

## Experiments so far

* **Same weights, faster evaluation.** The compact ARM output kernel from
  `f288c80` was tested on the released 384-unit network. Median throughput
  improved 18.8% across 24 interleaved searches on an M4. Depth, move, score
  and node count matched the release on every search; the parity audit matched
  all 555 positions and 1,001 make/undo scores. Power was not stable for
  a clocked match. [Measurements](../backtests/frontier-compact384.json).
* **Stronger teacher, honest rejection.** Frozen Mero 8 played two independent
  batches of 64 games at 5,000 nodes/move. Unrestricted Stockfish 18 searched
  sampled positions at 16,384 nodes, from the actual move history, with its
  hash cleared between samples. Retain positions only when both engines
  choose quiet moves, the side is not in check, and the last principal variation
  reports an exact, non-mate WDL. Split by eight-ply opening and deduplicate
  input layouts across colors. Read WDL from the mover's perspective.
* **Experience replay.** On the same second-batch labels, adding 2,232 old
  training positions to 744 new ones reduced regression on the 16,318-position
  historical validation suite: mixed loss 0.03213 vs 0.03226 without replay.
  Mero 8 still scored better (0.03130). The replay model's queen-removal
  medians were 1008.5 and 1021 cp. No pilot passed both unchanged 850–1000 cp
  gates. No pilot was released or played in a timed match.
  [Pilot evidence and data hashes](../backtests/frontier-distillation.json).

## Next powered run

Set `RESEARCH` to the local checkout of [the pinned research tooling](https://github.com/mnabid05/Mero/tree/af2f377).
It contains the earlier frozen binaries and 20M split in its local build
directory. Commands below run from this branch on the original M4. No cloud
service, paid data, or change to machine-wide power settings is needed.

```sh
M8="$RESEARCH/build/campaign-calibrated384/native/mwahaha-engine"
SF="$RESEARCH/build/opponents/stockfish/stockfish-macos-m1-apple-silicon"
LOCK="$RESEARCH/build/mero20m-01/.generator.lock"
python3 scripts/build_native.py --output-dir build/lab-neon384
python3 -m scripts.frontier_compact_match "$RESEARCH" "$M8" build/lab-neon384/mwahaha-engine build/frontier-compact-r1
```

This is a single **8+0.08, [0,+10] normalized SPRT** against frozen Mero 8,
not the old 2300 Stockfish anchor. The harness checks the book, candidate and
opponent hashes. Color pairs share an opening. Consumed books cannot be
reused, even if the power drops. Independently confirm an H1 on a different
book before promoting. The six earlier search candidates remain separate
experiments: a gain against Mero 7 must also work on top of Mero 8.

The original compact-head book (31008101) was retired after a launcher
argument error, before Fastchess started. Its zero games are not data.
The corrected launcher tests the actual harness CLI before burning a book.
The retry (31008103) and conditional confirmation (31008104) use distinct
books, the identical engines and the original statistical settings.

```sh
python3 -m scripts.frontier_pair_audit build/frontier-compact-r1/sprt compact384-r1
# Only after an audited H1:
python3 -m scripts.frontier_compact_match "$RESEARCH" "$M8" build/lab-neon384/mwahaha-engine build/frontier-compact-confirm --confirm-primary build/frontier-compact-r1
```

```sh
python3 -m training.frontier_batch "$M8" "$SF" "$LOCK" build/frontier-production --shards 4 --workers 4
```

Each production shard is 256 self-play games followed by stronger-teacher
labeling. Increase the total shard count to extend the campaign. Completed
shards are hash-checked; interrupted attempts are preserved separately. Both
systematic matches and sustained generation require non-discharging AC and
exclusive access to the match host.

`python3 -m training.frontier_mix OLD_SPLIT NEW_DIR LABEL_DIR [LABEL_DIR ...]`
exports shuffled four-record blocks: one strong-teacher row and three original
self-play rows. It excludes both queen-probe panels, reserved rating roots,
historical validation layouts and color-reversed duplicates between splits.
The game-result byte stays authentic. The search-score field encodes the
teacher's expected outcome using the existing training link; this mapping
does **not** change engine outputs. All 1,821 pilot records matched the
upstream Rust Bullet encoder byte-for-byte.

The production exporter needs at least **2.5M distinct strong-teacher training
rows** (10M total); `--smoke` only validates the format. Start with the pinned
384-unit Bullet/Metal trainer, WDL weight 0.5, 12 superbatches, cosine decay
and the frozen 204.11592-cp link. Use quantized held-out loss for checkpoint
selection, then test native/scalar parity and both queen panels before games.
Test king-relative input buckets as their own ablation after this baseline;
do not simultaneously enlarge the network and change the training distribution.

## What would justify “3000”?

After a candidate beats Mero 8 and is independently confirmed, freeze its
executable. Run `python3 -m scripts.frontier_rating CANDIDATE "$SF" NEW_DIR "$LOCK"`.
Two disjoint sets of 256 eight-ply openings come from previously **unplayed**
regions of Mero 8's training holdouts. Play each opening in both colors, one
thread each, 64 MiB hash, 100 ms/move, against Stockfish 18 set to 3000.
No early pass. Replay the full reports and require a one-sided lower bound
above 50% on **each** book (Hoeffding on opening-pair scores, 2.5% per book).
If the primary fails, do not spend the confirmation book.

A pass would support **above Stockfish 18's 3000 setting under these conditions**.
A ratings-list 3000 needs an independent pool of rated opponents under that
list's conditions; this test does not establish a FIDE or online rating.

References: [Stockfish's UCI options and WDL semantics](https://official-stockfish.github.io/docs/stockfish-wiki/UCI-%26-Commands.html),
[the Bullet trainer](https://github.com/jw1912/bullet), and
[Fishtest's independent engine matches](https://github.com/official-stockfish/fishtest).
