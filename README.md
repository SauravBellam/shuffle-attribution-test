# shuffle-attribution-test

**A check of training-data attribution that needs no retraining.** A training run with a random, recorded data order has
already run an experiment: for texts that fall just before or just after a checkpoint, chance decided which ones the model
had seen by then. Fix an attribution score for each text in advance, then test whether the higher-scored texts being early
made the loss on a related query fall more. Out comes an effect size, an error bar and an exact p-value, from public
checkpoints and the public data order alone.

This repository holds (1) the finished pilot on Pythia-160M-deduped's public run, with all its results, and (2) the plan and
code for the next step: comparing this cheap check with the standard one, retraining, on real pretraining runs.

## Start here

| To see | Go to |
|---|---|
| What was claimed and how it would be tested, fixed before the data | [`statement.md`](statement.md), locked by the hash in `statement.lock` |
| The result by that rule | [`kill_test.md`](kill_test.md); raw output in [`runs/main_analyse.log`](runs/main_analyse.log) |
| The headline numbers recomputed from the stored results | `python after_check.py 0 2000` (CPU, under a minute) |
| What limits the result | [`checks_after_result.md`](checks_after_result.md), and "What is weak or not shown" in [`STATUS.md`](STATUS.md) |
| What is planned next, with its tests fixed in advance | [`retrain/PLAN.md`](retrain/PLAN.md) |
| What was decided when | [`decision_log.md`](decision_log.md) |

In one line: the cheap check detects two gradient-based attribution scores on Pythia-160M's public training run and holds
useless scores at their chance rate, but it has not yet been compared with retraining, so there is no result yet on
whether it can stand in for retraining.

**Current results and state of the work: [`STATUS.md`](STATUS.md).** Decision log: [`decision_log.md`](decision_log.md).

## 1. The pilot (finished)

The pass mark was fixed and hashed before any main-test data was downloaded ([`statement.md`](statement.md), `statement.lock`).

| | |
|---|---|
| Model and data | Pythia-160M-deduped, 16 points in training (steps 12,000 to 92,000), public checkpoints and data order |
| Size | 431,254 pairs of query and training passage; 13.2 hours on one laptop (Apple M4 Pro) |
| Result by the locked rule | **PASS** ([`kill_test.md`](kill_test.md), raw output in [`runs/main_analyse.log`](runs/main_analyse.log)) |
| Checks after the result | No error affecting the numbers; four cautions ([`checks_after_result.md`](checks_after_result.md)) |

| Score | Effect b (nats per token, per within-query sd of the score) | One-sided p |
|---|---|---|
| Adam-scaled gradient dot product | +0.0053 ± 0.0007 | 0.0001 |
| Gradient dot product | +0.0043 ± 0.0007 | 0.0001 |
| Shared-text length | +0.0014 ± 0.0006 | 0.0096 |
| BM25 | +0.0008 ± 0.0006 | 0.0711 |
| BM25 of another query (useless by construction) | +0.0000 ± 0.0006 | 0.4792 |
| 200 random scores | 11 with p ≤ 0.05 | |

Both gradient scores are positive at all 16 points, and keep their effect with shared-text length held fixed.

**What limits it** (all from the checks after the result, and all still standing):
- The shared-text control passed narrowly: p = 0.0096 against a mark of 0.01. About 30% of random seeds would have failed it.
- A cheaper score with no backward pass did about as well as the plain gradient score (+0.0042 ± 0.0007, found after the
  result). The pilot supports "gradient scores beat text overlap", not "gradients are needed".
- Passing is not accuracy: the Adam-scaled score predicts about four times the loss fall that was measured.
- Effects are small and fresh: within 40 training steps, on rare repeated strings, in one model with one data order.
- **The check has not been compared with retraining.** That is the next step.

It is a small step beyond Lesci et al. ([arXiv 2406.04327](https://arxiv.org/abs/2406.04327)), who first used Pythia's data
order as a natural experiment; see [`verdict.md`](verdict.md).

## 2. Next: the cheap check against retraining (planned, not run)

[`retrain/PLAN.md`](retrain/PLAN.md) gives the design, the runs and seven tests fixed in advance. In short: train Pythia 70M,
160M and 410M ourselves on the public data order with the published recipe, saving optimizer state; at chosen points retrain
the 40 steps before a checkpoint 24 times with the surrounding 81,920 sequences reshuffled; compare the cheap check's effect,
error bar, ranking of scores and false-alarm rate with what retraining gives; and follow some retrainings 1,000 steps further
to see whether the effects last.

**Status: the code runs every stage on a toy model on a laptop. Nothing has been run on a cloud GPU or at full size, so there
is no result on this question yet.** What was and was not checked is in section 7 of the plan.

## 3. Layout

| Path | What |
|---|---|
| `statement.md`, `statement.lock` | The claim, the test and the pass mark, frozen before the run |
| `core.py`, `run.py`, `neox.py`, `get_data.py`, `manifest.txt` | The frozen code of the pilot; their SHA-256 hashes are in the statement |
| `kill_test.md`, `checks_after_result.md`, `verdict.md` | Result, checks after the result, verdict |
| `runs/main/` | Per-pair results of the main test: scores (`grad_*.npy`), query losses (`loss_*.npy`), pairs and text scores (`prep_*.npz`) |
| `runs/*.log`, `runs/pilot/` | Logs of every run, including the exploratory pilot that preceded the lock |
| `after_check.py` | Recomputes the main numbers from `runs/main/` without the frozen code |
| other `*.py` at the top | Pilot and power scripts cited in the statement |
| `STATUS.md`, `decision_log.md` | Results so far and state of the work; the decision log |
| `retrain/` | Plan and code for the comparison with retraining: `PLAN.md`, `full.py`, `rt.py`, checks, toy logs |

## 4. Reproducing

Python 3.9, `torch` 2.8, `numpy` 2.0, `scipy` 1.13.

- **Recompute the headline numbers from the stored results** (CPU, under a minute):
  `python after_check.py 0 2000`
- **Rerun the pilot from scratch**: `python run.py main fetch`, then `prep`, `loss`, `grad`, `analyse`. This downloads
  about 26 GB of public checkpoints and tokens from Hugging Face (`EleutherAI/pythia-160m-deduped`,
  `EleutherAI/pile-deduped-pythia-preshuffled`) and takes about 13 hours on an Apple GPU.
- **Checks of the new code** (CPU): `cd retrain; python check_stats.py; python check_full.py` (the second needs the 70M
  checkpoint and one token file from the step above).

## 5. What is not in this repository

- The downloaded checkpoints and training tokens (29 GB, public).
- The 257-token passages inside `prep_*.npz` (55 MB per point). They are rebuilt exactly by `run.py main prep`; everything
  else in those files is kept, so the analysis runs without them.
- Saved model states of the toy runs.
- The scripts and logs of the checks after the result. Their findings are in `checks_after_result.md`.
- The notes of the prior-art search (`prior_art.md`, named in `statement.md`). The closest earlier work is named above,
  in `verdict.md` and in `checks_after_result.md`.
- In some log files the local folder path was replaced by `.`, `<project>` or `<scratch>`. No number was changed.
