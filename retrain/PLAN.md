# Plan: the shuffle test against retraining, on real models and real data

Written 25 Dec 2026. Code: `full.py` (this plan), `rt.py` (matching and analysis, shared), `check_full.py` and `check_stats.py`
(checks). Nothing in this plan has been run at full size. The tests in section 5 are
fixed before any full-size run.

## 1. Question

The shuffle test reads one training run and says which attribution scores rank related texts correctly. The standard check
retrains the model many times. **Does the cheap test reach the same verdicts as retraining, on a real pretraining run?**
Retraining is the standard here, so the cheap test cannot be "more correct". It wins if it gives the same answers, with an
honest error bar, for a small fraction of the compute.

## 2. Why a new run is needed

Pythia's public checkpoints are 1,000 steps apart and have no optimizer state, so nobody can retrain the 40 steps before a
checkpoint as they really happened. We therefore train the same models ourselves, on the same public data order and with the
published recipe, and save everything. That run is a real pretraining run of a real model on real data: 1,024 sequences of
2,049 tokens per step, as in Pythia.

It is not EleutherAI's run bit for bit (different initial weights, plain PyTorch, bfloat16 mixed precision in place of fp16).
`full.py cmp` measures how close it is. The claim tested is about our run; the public run gives a second, independent comparison.

## 3. Design

For each model size, and each window boundary c1:

1. **Train** from step 0 in the public order (`full.py base`). At c0 = c1 - 1,000: read the query losses and fix every score.
   At c1 - 40: save weights and optimizer state. At c1: read the query losses. This is shuffle 0, "the run".
2. **Pool, queries, pairs** as in the locked test (`full.py prep`): pool = the 81,920 sequences of steps c1-40 to c1+39;
   early = before c1; queries are 8-token strings from steps c1+40 to c1+79 found in 2 to 8 pool sequences; each pool
   sequence serves one query; passages are the 257 tokens around the match. Text only, blind to early and late.
3. **Retrain** (`full.py rerun`): from the state at c1 - 40, reorder the whole pool at random, train the 40 steps, read the
   query losses. Each retraining is a new draw of the same experiment with everything else held fixed. 24 per window.
4. **Lasting influence** (`rerun ... 1000`): for some retrainings, skip the late half and the query steps, train 1,000 more
   steps of the public order, and read the losses again. "Early" then means "trained on at all", which is the usual
   leave-out retraining, read 1,000 steps later.
5. **Analyse** (`full.py analyse`): per score, the cheap test on each shuffle alone, and the retraining figures from all
   shuffles together.

Scores, all fixed at c0: shared-text length; BM25; gradient dot product; Adam-scaled gradient (with the run's own Adam
state, so no damping choice); output-layer gradient; output-layer gradient at the matched string (forward pass only);
own fit; hidden-state cosine; 20 random scores; "related only". Placebo outcome: the loss fall from c0 to c1 - 40.

## 4. Runs

| Stage | Model | Trained to step | Windows (c1, thousands) | Retrainings per window | Lasting-influence retrainings |
|---|---|---|---|---|---|
| A | 70M | 28,000 | 12, 16, 20, 24, 28 | 24 | 12 in each of 3 windows, 1,000 steps |
| B | 160M | 28,000 | 12, 16, 20, 24, 28 | 24 | 12 in each of 3 windows, 1,000 steps |
| C | 410M | 16,000 | 12, 16 | 24 | none |

The windows are the first five of the locked test, so stage B can be set beside the locked result on the public 160M run.
A comes first: it is the cheapest and exposes mistakes. C asks only whether the answer changes with size.

**Why 24 retrainings.** The spread of b over 25 shuffles is known to within 1/sqrt(2 x 24) = 14% in one window and 6.5%
over five windows, enough to tell an error bar that is right from one that is off by a quarter (test T3). No pilot at full
size exists, so this count is planned from that one requirement, not from measured effects. If stage A shows it is too few
or too many, the count for B is changed before B's retrainings start and the change is reported.

## 5. Tests, fixed before any full-size run

"Retrained b" is the effect per within-query sd of a score, from all retrainings of a window, comparing a query with itself
across shuffles that have the same number of related sequences early. "Cheap b" is the locked test's b from one shuffle.
The five real scores are shared text, BM25, gradient dot, Adam-scaled and string output-layer.

| | Test | Counts as agreement |
|---|---|---|
| T1 | Our run against the public checkpoint at each c1: loss on 64 unseen sequences | Reported. Within 0.05 nats: stage B may be compared with the locked result. Otherwise it stands alone |
| T2 | Cheap b of the public-order run against retrained b, five windows pooled, each real score | Every difference within 3 combined errors |
| T3 | Spread of cheap b over the 25 shuffles against the error the cheap test states | Ratio between 0.8 and 1.25 for every real score |
| T4 | Order of the scores: cheap b of the public-order run against retrained b | Rank correlation at least 0.8 over the eight scores; no score with retrained b at or below 0 passes at p <= 0.01 |
| T5 | Random scores and placebo outcome under the cheap test | p <= 0.05 in 4% to 6% of 2,500 tests |
| T6 | Lasting influence: retrained b at 1,000 steps against retrained b at c1 | Reported per score with its interval, with the rank correlation between the two horizons |
| T7 | Cost: GPU hours of the cheap test against the retraining that gives the same error | Reported from the logs |

- **The cheap test wins** if T2 to T5 hold for 70M and for 160M.
- **It partly wins** if T2 and T5 hold but T3 fails: the estimate is right and its error bar needs repair, which the
  retrainings then calibrate.
- **It loses** if T2 or T4 fails. T2 failing would also mean the labels, the order or the code is wrong, so the first step
  is to find which.
- T6 does not decide a win. It says what a win is worth: if effects at c1 do not predict effects 1,000 steps later, the
  test is a test of fresh influence only.
- The usual retraining score (rank correlation of predicted total and measured fall per query) is printed for every score,
  with "related only" beside it to show how much of that score is earned by relatedness alone.

By design, each retraining is a draw of the same randomised experiment, so T2 should hold if everything is implemented
correctly. T3, T4 and T6 are the tests that can go either way.

## 6. Commands

    PY=python
    $PY full.py a70 init --size 70m
    $PY full.py a70 fetch 1000              # about 123 GB of public tokens for stage A with the 1,000-step horizon
    $PY full.py a70 prep
    $PY full.py a70 base                    # resumable; saves every 250 steps
    $PY full.py a70 rerun 0 0 25            # window 0, shuffles 0 to 24; shuffle 0 repeats the run as a check
    $PY full.py a70 rerun 0 1 13 1000       # shuffles 1 to 12 with the 1,000-step horizon
    $PY full.py a70 analyse                 # and: analyse 1000 w=0,1,2
    $PY full.py a70 cmp

Retrainings of different windows, or different shuffle ranges of one window, are independent jobs and can run on separate GPUs
that share the run folder.

## 7. Checked, and not checked

Checked on a laptop (`logs/`, `check_full.py`, `check_stats.py`):
- The forward pass is identical to the pilot's on the public 70M checkpoint (largest gap 0).
- Fresh weights have the public checkpoint's names and shapes, and the two initial spreads the gpt-neox code gives.
- The optimizer step matches `torch.optim.AdamW` with clipping to 8e-7 after three steps, apart from the attention key
  bias, which has no effect on the output and whose gradient is rounding noise.
- Mixed precision gives the same loss to four digits on the CPU.
- The statistics recover a planted effect of 0.0200 as 0.0195 +- 0.0007 on made-up data.
- A toy run of the whole path (2 layers, 16 sequences per step, 2 windows, 6 retrainings, one with a horizon) is reported in
  `logs/toy_*.log`. Its numbers say nothing about the question; at that size it fails T3 to T5, as 33 queries would.

Not checked:
- Anything on a CUDA GPU. Mixed precision on CUDA, memory at 32 sequences per micro-batch, and speed are untested.
- Whether the recipe reproduces Pythia's loss curve. Two points are uncertain: the paper's table gives weight decay 0.01 and
  the public config files give 0.1 (the code uses 0.1), and the code assumes decoupled weight decay on matrices and embeddings only.
- No full-size pilot exists, so the pair counts, effect sizes and timings for our own run are estimates from the locked test.
