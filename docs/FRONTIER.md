# Working toward 3000

The release is still Mero 8. It estimated at 2477 (paired range 2344–2610)
against Stockfish 18's **2300 setting**, at 100 ms/move with four Mero threads
to one. We do not project another 523 Elo from node speed or training loss.

## Experiments so far

* **Same weights, faster evaluation.** The compact ARM output kernel from
  `f288c80` was tested on the released 384-unit network. Median throughput
  improved 18.8% across 24 interleaved searches on an M4. Depth, move, score
  and node count matched the release on every search; the parity audit matched
  all 555 positions and 1,001 make/undo scores.
  [Fixed-node measurements](../backtests/frontier-compact384.json).
  On a subsequent powered run, the same binaries measured +17.56% median
  throughput, then scored 327 wins, 150 draws and 235 losses in the
  8+0.08 primary match. The normalized SPRT accepted H1 after 356 pairs
  (LLR 2.95); Fastchess reported +45.15 ±20.66 relative Elo. No forfeits.
  [Primary evidence and raw log](../backtests/frontier-compact-primary.json).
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

## Reproducing the powered experiments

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

The first confirmation was interrupted after 480 games when the Mac lost
AC power. It counts as **no evidence** toward the second decision. Keep the
original log and reservation retired; never resume it. The next sequential
seed (31008105) was reserved for a fresh stand-alone confirmation on a
different set of 2,000 opening pairs. [Interruption record](../backtests/frontier-confirm-power-interruption.json).

```sh
python3 -m scripts.frontier_pair_audit build/frontier-compact-r1/sprt compact384-r1
# Only after an audited H1:
python3 -m scripts.frontier_compact_match "$RESEARCH" "$M8" build/lab-neon384/mwahaha-engine build/frontier-compact-confirm --confirm-primary build/frontier-compact-r1
# On this host the above book is retired. On stable AC, use the fresh retry:
python3 -m scripts.frontier_compact_match "$RESEARCH" "$M8" build/lab-neon384/mwahaha-engine build/frontier-compact-confirm-r2 --confirm-primary build/frontier-compact-r1 --retry-interrupted build/frontier-compact-confirm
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

Fresh teacher shards exclude entire games beginning at any of the 3,024
reserved roots (2,000 for the new-net SPRT, 512 for the 2700 test, and 512 for the 3000 test).
The exporter also removes those layouts in either orientation from replay.
The shuffled historical replay file has no game boundaries; this is a
position-level exclusion for replay, not a whole-game guarantee for that
historical file. The external-test roots were already held out by whole
game when the original file was produced.

Once the production mix is sealed, run
`python3 -m training.frontier_train "$RESEARCH" MIX_DIR NEW_OUTPUT`.
It checks the split and file hashes, acquires the host lock, runs the pinned
Bullet/Metal trainer, selects on held-out integer loss, builds both kernels,
and emits `qualification.json` only after validating parity and measuring
both fixed queen panels and interleaved NPS against Mero 8. No pilot bypass
or automatic promotion is supported.

To continue after the first four **sealed** shards without manually guessing
how many samples each game yields, run:

```sh
python3 -m training.frontier_first_batch "$RESEARCH" build/frontier-production build/frontier-first4-audit
python3 -m training.frontier_campaign run "$RESEARCH" build/frontier-production build/frontier-fit --max-shards 1280 --workers 4 --first-audit build/frontier-first4-audit/COMPLETE.json
```

This local campaign extends by at most 64 shards per step. It measures the
actual globally deduplicated training count before fitting, preserves partial
work, refuses changed producer data, and stops at the shard cap, a power fault,
less than 15 GiB free at a checkpoint, or a network qualification result.
Neither reaching the row quota nor passing qualification is an Elo result.
The required first-batch audit independently re-searches 32 fresh teacher
labels across both splits and colors, replays four full games against the
Mero 8 producer, and checks an entire shard with upstream Rust Bullet encoding.

**Isolate the network change.** If the compact kernel wins its independent
confirmation, use the frozen compact Mero 8 binary (the original release
weights) as the control for the next net on that kernel. A gain over the
older, slower binary alone cannot be credited to training. If the kernel
does not confirm, rebuild and recheck the qualified weights with the
released kernel before matching; use that kernel on both sides. The
production fitter also rebuilds the identical-source, original-weight
control and records a separate NPS comparison that isolates the weight change.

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

## The 2700 milestone

Keep the 3000 books sealed. The 2700 suite uses a different unused slice of
the original Mero 8 whole-game holdouts: zero-based rows 1744–1999 of the
primary book and 1000–1255 of the confirmation book. Freeze the executable
before either test. Use the same time control, thread counts, color pairing
and lower confidence bound as above; pass both books separately. Invoke
`scripts.frontier_rating` with `--setting 2700`. A pass is relative to
Stockfish 18's 2700 setting, not a general or human rating.

**Outcome-weight experiment.** In addition to the larger distillation run,
train a 384-unit net from scratch on the exact 19,626,685 positions used to
fit Mero 8. Keep the eight output buckets, cosine schedule, 12 superbatches
and quantization; change the training target from 50% game result / 50%
search evaluation to 65% / 35%. This is a full-size alternative fit, not
training on the four new shards. Compare deployed integers against the old
weights with the identical compact kernel. Before a match require both queen
panels, lower 50:50 mixed error on first-batch teacher validation, and at
most 1% relative regression on the old validation split. Remove historical
training layouts in either orientation from the fresh validation set. Do not
select a checkpoint or tune a threshold by playing the 2700 books.

**Observed:** the 65% fit improved fresh mixed loss by 6.1% on 2,720
validation positions not found in historical training, but historical mixed
loss worsened by 7.3%. Queen-removal medians were 1,076 and 1,063 cp. Native
and scalar integer scores agreed, so this is a model-quality failure, not
an inference mismatch. The weights were rejected before matches; no Elo was
inferred. [Fit, comparison and data audit](../backtests/frontier-2700-first-fit.json).

The four-shard starter produced 92,112 quiet positions in 1,024 games.
After Stockfish labeling and cross-shard filtering, it supplied 11,371
distinct training examples and 2,786 validation examples. All 32 sampled
teacher labels reproduced; 23,191 native records matched the Rust encoder.
The next fit retains the 50% outcome target and mixes stronger teacher labels
with historical replay. The large untimed campaign can wait for stable power:

```sh
python3 -m training.frontier_powered "$RESEARCH" build/frontier-production build/frontier-fit build/frontier-first4-audit/COMPLETE.json --max-shards 1280 --workers 10
```

This supervisor retries only power interruptions, never invalid data or a
negative qualification. It requires a full minute of stable AC before
resuming, limits retries and waits, and records events in `power-history.jsonl`.
A sealed game ledger can be relabeled in a fresh attempt; partial label
databases are never combined. Timed matches have no automatic resume.

For a small development baseline (not a qualification), the frozen Mero 8
release has a separate 16-opening / 32-game probe at 100 ms per move:
`python3 -m scripts.frontier_baseline2700 "$RESEARCH" NEW_DIR`.
It does not use either final 2700 book.

References: [Stockfish's UCI options and WDL semantics](https://official-stockfish.github.io/docs/stockfish-wiki/UCI-%26-Commands.html),
[the Bullet trainer](https://github.com/jw1912/bullet), and
[Fishtest's independent engine matches](https://github.com/official-stockfish/fishtest).
