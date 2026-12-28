# The shuffle test against retraining (code only; no result yet)

Written 25 Dec 2026, after the pilot's verdict. **Nothing here is a locked test.** A test that counts needs
a statement with a pass mark and seed count fixed in advance, and an independent check of this code.

## The question
The pilot's test read one training run and said "this score ranks related texts correctly". The usual check retrains the model many
times. Do the two agree? On Pythia's own run we cannot retrain, so this code makes a run where we can.

## Design
- **The run.** Pythia-70M-deduped at step 50,000 (already on disk) is trained further with Adam on Pile text it has not seen
  (already on disk), in pieces of 512 tokens. No downloads.
- **A window** = burn-in or the previous window, then: scores fixed (c0) -> `gap` steps on other text -> `k` steps on the early half
  of a shuffled pool (c1). The late half would come after c1, so it is never trained on. Queries, pairs, scores and the outcome
  (fall of the query's loss from c0 to c1) are defined as in the pilot's test, with pieces in place of 257-token passages.
- **Retraining.** The window is run again from the saved state just before the pool, with a fresh shuffle of the same pool. Each
  retraining is a new draw of the same experiment. Shuffle 0 is "the run"; the others are the retrainings.
- **What is compared, per score:**
  1. b from the run alone (the pilot's test, same code: `core.Test2`) against b from all retrainings together. The retrained figure
     compares one query with itself across shuffles that have the same number of related pieces early, so it is far more precise.
  2. The spread of b over shuffles against the error the test states for itself, and how often it gives p <= 0.05.
  3. The usual retraining check: per query, rank correlation between the predicted total and the measured fall
     (the linear datamodelling score). "Related only" (score 1 for every related piece) shows what that check credits for mere relatedness.
- **Scores:** shared text, BM25, gradient dot, Adam-scaled (with the run's own Adam state), output-layer gradient, the same at the
  matched string only (forward pass), own fit, hidden-state cosine, 20 random scores, and a placebo outcome.

## What it cannot show
- Nothing about whether Pythia's published order is right; here the order is ours.
- One small model continued with small batches and no weight decay, not a pretraining run. Effects per piece are larger than in
  the pilot's test because a batch holds 32 pieces, not 1,024.
- Each shuffle is a valid draw of the same experiment, so agreement of the two b's on average is expected by design. The open
  questions are the stated error, the power, and whether the test's ranking of scores matches the usual check's.

## Commands (from this folder)
    python rt.py NAME prep [--windows 2 --batch 32 --k 40 --gap 200 --burn 100 --lr 1e-4 --enrich 0 --seed 1]
    python rt.py NAME base
    python rt.py NAME rerun W R0 R1      # shuffles R0..R1-1 of window W; R0 = 0 also repeats the run
    python -W ignore rt.py NAME analyse
    python -W ignore check_stats.py      # the statistics on made-up data with a known answer

`prep` and `analyse` need about 2 GB of memory; `base` and `rerun` need about 6 GB and a GPU.

Settings are written once to `runs/NAME/cfg.json`. `--enrich f` fills a share f of the pool with whole groups of related pieces,
chosen from the text alone; 0 takes the pool at random (about 14% of a 2,560-piece pool is then in a pair, `logs/density_natural.log`).
Disk: about 0.85 GB per window for the saved state.

## Checked so far
Toy-size runs of every stage are in `logs/` (`smoke_*` for `rt.py`, `toy_*` for `full.py`); their numbers say nothing about the question. Not done: a pilot at full settings to measure errors, from which the seed count follows.
