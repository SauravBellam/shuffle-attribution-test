# Status: results so far and state of the work (25 December 2026)

## In one paragraph

The cheap check works on a real model: in a test whose pass mark was fixed in advance, it detected that two gradient-based
attribution scores rank related training texts correctly on Pythia-160M's public training run, while useless scores stayed
at their chance rate. It has **not yet been compared with retraining**, the standard check. The plan and code for that
comparison exist and run at toy size; the full-size runs need cloud GPUs and have not been started.

## What is established

| Claim | Evidence | Where |
|---|---|---|
| The check detects real attribution scores | Adam-scaled gradient b = +0.0053 ± 0.0007, plain gradient +0.0043 ± 0.0007 nats per token per sd of score; p = 0.0001 each; positive at all 16 points | `kill_test.md`, `runs/main_analyse.log` |
| It does not pass useless scores | BM25 of another query p = 0.48; placebo outcome p = 0.95; 11 of 200 random scores at p ≤ 0.05 | same |
| The test is valid on the real data | With labels redrawn 2,000 times, shared text passes at the 5% level in 4.8% and Adam in 4.5% | `checks_after_result.md` (check 3) |
| Gradient scores beat text overlap | Adam minus shared text +0.0039 ± 0.0009; they keep their effect with shared-text length held fixed | `kill_test.md`, `checks_after_result.md` (F3) |
| The numbers reproduce from the stored results | `python after_check.py 0 2000` gives the same four effects without the frozen code | `after_check.py` |

Scale: 16 points in training, 431,254 pairs, 13.2 hours on one laptop. Result by the locked rule: PASS. Checks after the result: no error affecting the numbers.

## What is weak or not shown

- **Shared text, meant as the positive control, passed narrowly** (p = 0.0096 against 0.01). About 30% of random seeds
  would have turned the result into a fail.
- **Gradients may not be needed.** A forward-pass score found after the result reaches +0.0042 ± 0.0007.
  Its code is exploratory and not part of the locked code.
- **Passing is not accuracy.** The measured loss fall is 0.25 ± 0.09 of what the Adam-scaled score predicts.
- **Small, fresh effects.** Within 40 training steps, on rare repeated strings, one model, one data order.
- **No comparison with retraining.** Whether the check can stand in for retraining is unknown.

## The comparison with retraining

| Item | State |
|---|---|
| Plan with seven tests fixed in advance | Written: `retrain/PLAN.md` |
| Code: own pretraining run in Pythia's public order, retraining under reshuffles, 1,000-step horizon, analysis with verdicts for T2 to T5 | Written: `retrain/full.py`, `retrain/rt.py` |
| Forward pass equals the pilot's | Checked, largest gap 0: `retrain/check_full.py` |
| Optimizer equals PyTorch's AdamW | Checked to 8e-7 after three steps, apart from a bias with no effect on the output |
| Statistics recover a known planted effect | Checked: 0.0200 planted, 0.0195 ± 0.0007 recovered: `retrain/check_stats.py` |
| Every stage runs end to end | Checked on a 2-layer toy model: `retrain/logs/toy_*.log` |
| Runs on a CUDA GPU, in mixed precision, at full batch size | **Not done** |
| Our recipe reproduces Pythia's loss curve | **Not done** (test T1) |
| Full-size runs for 70M, 160M, 410M | **Not started.** Estimated at about 1,100 A100 hours |

The toy run's numbers say nothing about the question. With 33 queries it fails T3 to T5, as so small a sample would.

## Open choices in the code

- Weight decay: the Pythia paper's table gives 0.01, the public config files 0.1. The code uses 0.1.
- Weight decay is applied to matrices and embeddings only, decoupled from the gradient step (assumed from the gpt-neox code).
- 24 retrainings per point come from one requirement (telling a correct error bar from one off by a quarter), not from
  measured effect sizes, because no full-size pilot of the comparison exists.

## Decision log

`decision_log.md` records the decisions made while running the pilot and writing the comparison code. Local paths are removed from it.
