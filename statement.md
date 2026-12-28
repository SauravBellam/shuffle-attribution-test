# shuffle-attribution-test: statement (24 Dec 2026)

**Written before the main test was run;** `statement.lock` gives the time it was frozen. Every number comes from a script in this folder; logs are in `runs/`.
Words: a *query* is a short text whose loss we follow; *related sequences* are training sequences that contain the query's rare
string; a *boundary* is a public checkpoint c1; c0 is the checkpoint 1,000 steps before it.

**Method in one sentence.** Score each query's related sequences at c0, before any is trained on; let the public shuffle decide
which came just before c1 and which just after; and test whether the higher-scored ones being early makes the query's loss fall more.

**Who could use it.** Anyone with an attribution score and a run with a public random order and frequent checkpoints (section 5).

**Exact claim to test.** On Pythia-160M-deduped, this test (a) passes a score based on length of shared text, (b) does not pass
useless scores or a placebo outcome, and (c) gives a clear verdict, good or bad, on at least one gradient score, without retraining.

## 1. The null, what is reassigned, and what counts as a repeat

- Pool: all sequences in the 40 steps before c1 (early) and the 40 steps after (late). A query's string must occur in 2 to 8
  pool sequences, counted without looking at which side they are on. Each pool sequence serves one query only.
- **Null (sharp): given how many of a query's related sequences were early, which ones were early changes no query's loss.**
- Reassigned: the early/late labels among one query's related sequences, keeping the number early. Held fixed: queries, texts,
  scores, all losses, and every other sequence. In a uniform shuffle all these relabelings are equally likely, so the p-value is
  exact up to the number of redraws. Shared noise in the losses does not matter, because losses are never reassigned.
- Statistic: sum over queries of (sum over its early sequences of score minus the query's mean score) x (loss fall minus window
  mean), turned into b (section 8).
- **The unit that repeats is the related sequence, not the query and not the window.** One window supports a claim about that
  window. Pythia-deduped has about 97 boundaries in its first pass (1.5 passes in all), so about 97 windows whose pools do not
  overlap. All sizes share one order, so other sizes are not new shuffles.

## 2. The two traps

`python3 toy_traps.py`: a fact-counting model, 60 queries, 600 shuffles. Share of shuffles with p <= 0.05:

| Score | Test 1: redraw all labels | Test 2: number early held fixed |
|---|---|---|
| correct (exact first-order influence) | 0.848 | 0.658 |
| only "shares the query word" | 0.827 | 0.000 |
| relevance x the document's own fit (useless ranking) | **0.718** | 0.060 |
| own fit, on documents with no effect | 0.053 | 0.000 |
| correct, but training has no effect | 0.042 | 0.032 |

**The slate's version, a total score, is test 1, and it is fooled:** any positive score on related texts passes because more
related texts help. This is a change of direction: test 2 is now the test. With large samples and uneven real effects, a random
score passes test 2 in 0.044 to 0.057 of 2,000 simulated runs (`type1.py`). A score computed *after* training on the pool
is not allowed, since it could carry the labels.

## 3. Would a gradient score pass by construction?

One step ahead, nearly (TracIn reports 0.978). Here the score is fixed about 960 to 1,000 steps before the sequence is used, and
the loss is read up to 40 steps after it. MathaMAGICal (2611.19692) found a one-checkpoint gradient dot product agrees with
retraining at only -0.08 to 0.21. So the test asks whether a stale first-order score still ranks *related* texts correctly.
**Surprising result:** gradient scores fail while length of shared text passes. Users who pick documents by gradient score at one
checkpoint would then do better by matching text.

## 4. If BM25 or embeddings pass too

Then the report says so: they carry causal information about which related text helps, in this run. The method is a judge, not a
competitor. It reports b with its interval for every score on the same pairs, and the paired difference between scores. A pure
yes/no "is it related" score cannot pass, being constant within a query. Beating BM25 is not part of the pass mark (user's waiver).

## 5. Which models

| Run | Dense checkpoints (listed today) | Order |
|---|---|---|
| Pythia, 8 sizes | every 1,000 steps | public, readable by byte range; checked below for the deduplicated run |
| PolyPythias, 9 more seeds, 14M to 410M | 155 branches on the five I listed | public index maps, about 2.8 GB per seed; decoding **not checked**; standard Pile, which has duplicates |
| OLMo-7B; OLMo-2-1B early training | every 1,000 steps | **not checked** by me |

Avoid Pythia 2.8B (possible order mismatch, 2406.04327 p. 19) and the `weight-seed` runs (training error, see `prior_art.md`).
It does not apply to models without a public order, which is most of them.

## 6. What the pilot showed (steps 50,000 to 52,039; excluded from the main test)

12,000 queries per string length, 160M, loss on the rare string inside a sequence not trained on until later:

- **The stored order is right to within about 10 steps.** With one kind of query (the string is found 1 to 4 times in 320 spread-out
  steps), a related sequence in the last 40 steps before a checkpoint lowers the loss by 0.0274 +- 0.0041 nats per token (51,000)
  and 0.0421 +- 0.0040 (52,000) for 8-token strings, 0.0297 +- 0.0056 and 0.0187 +- 0.0055 for 4-token strings.
- **No guard band.** With the main test's own queries (`guard.py`), related sequences in the first 5 steps after the
  boundary show no gain (-0.0108 +- 0.0029, against -0.0069 +- 0.0012 for the later ones and +0.0052 +- 0.0011 for the 40 steps
  before; the common negative part goes with being a frequent string, not with timing). If the boundary were wrong by s steps the
  labels would still be random, so the null stays true: at s = 0, 5, 10, 20 a random score passes in 0.052, 0.052, 0.041,
  0.043 of 2,000 simulated runs, while a perfect score's z falls from 14.7 to 12.7, 10.7 and 7.0. An error only weakens the test.
- **The effect fades fast.** Sequences from the first 680 steps of the window: +0.0030 +- 0.0025 and +0.0095 +- 0.0025 (8 tokens),
  0.0001 and 0.0007 (4 tokens). So the pool is the last 40 steps, not the whole window. I chose 40 after seeing the first
  window; the second window agreed.
- Loss of one query moves by about 0.20 (8 tokens) or 0.29 (4 tokens) between neighbouring checkpoints (sd, outer 1% clipped).
- **In the main test's own design the effect is smaller than my first version of this file assumed**: one related sequence being
  early rather than late is worth +0.0139 +- 0.0020 and +0.0121 +- 0.0019 (`peek.py`). Shared-text length has b = 0.0062 +- 0.0025 and
  0.0036 +- 0.0023, pooled 0.0049 +- 0.0017; BM25 0.0024 +- 0.0017 (`peek2.py`). Choosing queries by their loss at c0 did not help.
- Balance: matched sequences split 0.5006, 0.4897, 0.5002 between the windows (4, 8, 16 tokens). The middle one is z = -2.8, the
  largest of three. Probably chance, but the main test has a balance gate.
- A check of each sequence's effect on itself was stopped (too slow, then the GPU was busy); `pilot1.py` has no result.

## 7. Power (redone with the main test's own design)

Choosing strings by *pooled* count raises the signal without bias, because the choice cannot see the labels. One window gives about
8,750 queries and 26,780 pairs, and a standard error of b of about 0.0024. `plan_power2.py 0.0029`, normal approximation, with the paired error measured in the dry run (0.0029 for one window):

| Windows | P1, if shared-text b = 0.0036 / 0.0049 | Gradient score passes, if b = 0.005 / 0.0025 | Useless gradient score shown weaker, if shared-text b = 0.0036 / 0.0049 / 0.0062 |
|---|---|---|---|
| 4 | 0.75 / 0.96 | 0.97 / 0.44 | 0.16 / 0.29 / 0.46 |
| 12 | 1.00 / 1.00 | 1.00 / 0.91 | 0.46 / 0.75 / 0.93 |
| **16 (chosen)** | 1.00 / 1.00 | 1.00 / 0.97 | 0.60 / 0.87 / 0.98 |

Four windows already give 0.97 at the smallest b that matters, 0.005. **Sixteen are for the paired "weaker" verdict**, the harder half of P3. The
blind spot: a gradient score with b near a quarter of the shared-text one gets a clear verdict only 0.58 of the time. Assumptions: normal errors;
noise and effects at other steps are as in the pilot, whose shared-text b is itself uncertain (0.0049 +- 0.0017).

The dry run makes this less rosy (`power3.py`). Averaged over that uncertainty, the 0.87 becomes 0.77. The one-window error of a gradient
b is nearer 0.0026, so "passes" has power 0.95 at b = 0.0025, and 0.70 at 0.0018, the value the dry run happened to give. If the truth
is there, INCONCLUSIVE is a likely result (about 0.19).

## 8. Test and pass mark

**Data.** Sixteen boundaries: c1 = 12, 16, 20, 24, 28, 34, 40, 45, 56, 60, 66, 72, 76, 80, 86 and 92 thousand. Queries from steps c1+40 to c1+79: 64 random
places per sequence, 8-token strings, at least 6 different tokens, no end-of-text token, 2 to 8 pool sequences, one query per sequence, each
pool sequence used once. Loss: mean over the last 7 tokens of the string after 32 tokens of context.
**Scores, all fixed at c0**, on the 257 tokens around the match (longest match if several):
shared-text length (extra matching tokens to the left, 0 to 32; the positive control); BM25; gradient dot product; Adam-scaled gradient
dot product, g_q . g_d / sqrt(v + damping x mean of v). v estimates the second moment of a batch gradient at c0 from 768 random 257-token
pieces of the query steps: squared mean (corrected for sampling noise, cut off at 0) plus variance/8,192. The cut-off leaves v about 1.3 times too large on average,
which does not change the choice of damping. **Damping is 1.** It was chosen
on pilot data from the *size* of the predicted loss fall only, never its link with the measured one. Rule, fixed at 3 x the pooled measured
effect of 0.0131 before the corrected v was computed: the smallest of 0, 0.001, 0.01, 0.1, 1 with mean prediction at most 0.0393. At step 50,000 (8,004 pairs) the
means were 1.0742, 0.0957, 0.0756, 0.0480 and 0.0224 (`runs/damping_all5_51000.log`). An earlier v, about 7 times too large, had pointed to 0.01.
Reported only: the passage's own loss (own fit), and cosine of the model's own mean hidden states, which replaces an outside embedding model.
Useless scores: 200 random ones; the BM25 list of another query with as many related sequences. Placebo outcome: loss fall from c0-1,000 to c0.

**Definition of b.** (1) Within each window, scores are replaced by normal quantiles of their rank over all pairs; ties get the average
rank. This removes outliers. (2) Subtract the query's mean. (3) Divide by the pooled within-query sd: root of the sum of squares over (pairs
minus queries), all windows together. Queries whose scores all tie carry no weight. (4) Loss falls are clipped per window at their 1st
and 99th percentiles, then centred. For query q with k related sequences, m of them early: A = sum of early standardised scores,
V = m(k-m)/(k(k-1)) x sum of squared standardised scores, and **b = sum(A x fall) / sum(V)**: nats per token gained when a
sequence scores one within-query sd higher. Its error is the root of the sum over queries of ((A x fall - b V)/sum V)^2.
p-values: one-sided, 10,000 relabelings (2,000 for the random scores).

- **Gate:** early share of matched sequences within 3 standard errors of one half in every window (drawn without
  replacement from the pool). If not: INCONCLUSIVE. With a perfect shuffle this fails by chance in 4.2% of runs (`power3.py`); with P2's
  2.6%, even a perfect method cannot PASS more than about 93% of the time.
- **P1:** shared-text length passes, p <= 0.01, all windows pooled.
- **P2:** BM25 of another query, and shared-text length on the placebo outcome, both give p > 0.01; of the 200 random scores, at most
  18 have p <= 0.05. These satisfy the null exactly, so **P2 checks the code and the labels, not the method**; it fails by chance in about
  2.6% of runs. The harder trap, relevance x own fit, is tested by the plant check (section 9).
- **P3:** at least one of the two gradient scores gets a clear verdict. Each score has two possible verdicts, so four one-sided tests, each
  at 1.25% (5% in all). *Passes*: p <= 0.0125. *Weaker than half of shared text*: with D = b(gradient) - b(shared text)/2 on the
  same pairs, the 98.75% one-sided upper limit of D is below 0. The error of D sums, over queries, the squared *difference* of the
  two scores' contributions, so noise in the losses that both scores share is counted once, with its covariance. Both b values
  are treated as uncertain. The two verdicts can both hold. The two scores rank pairs almost alike, so they are not two independent chances.
- **What PASS does not mean.** A useless or wrongly computed gradient score also gives a clear verdict ("weaker"), so PASS says the test
  can *judge* a gradient score, not that it can recognise a good one, unless the verdict is "passes". The gradient code
  was checked against finite differences.
  The report must name the verdict, not only PASS.
- The run is analysed once, after every pair in all sixteen windows has its scores; `run.py` refuses otherwise.
- **PASS** = gate, P1, P2, P3. **FAIL** = P1 or P2 fails. **INCONCLUSIVE** = otherwise. No pairs or windows are added after results.
- **Reported whatever happens, not part of the mark:** b per window; b for every score with shared-text length held fixed (labels redrawn
  only among a query's sequences in the same length group: 0, 1 to 7, 8 to 31, 32), which says whether a gradient score adds
  anything beyond text overlap.

Strongest simple baseline: shared-text length. Riskiest assumption: P3, that a real attribution method can be judged at all here.
Code: `core.py`, `run.py main fetch|prep|loss|grad|analyse`. It refuses to run the main set until this file is locked and unless the code
and the file list match the hashes at the end of section 9.

## 9. Compute and downloads

**Dry run (exploratory, pilot steps only).** The whole path, `run.py pilot prep|loss|grad|analyse`, on windows 51,000 and 52,000: 53,557 pairs, 16,004 with
gradient scores. Rule outcome INCONCLUSIVE: gate and P1, P2 met, P3 not, as expected at one twenty-seventh of the main test's gradient pairs
(`runs/dryrun_pilot.log`). b in nats/token, one-sided p:

| Pairs | Score | b | p |
|---|---|---|---|
| all | shared text | +0.0049 +- 0.0017 | 0.0019 |
| all | BM25 | +0.0024 +- 0.0017 | 0.0804 |
| all | BM25 of another query (useless) | +0.0011 +- 0.0016 | 0.2369 |
| all | shared text, placebo outcome | -0.0023 +- 0.0017 | 0.8993 |
| all | 200 random scores | 8 with p <= 0.05 | |
| 16,004 | gradient dot | +0.0019 +- 0.0035 | 0.2916 |
| 16,004 | Adam-scaled, damping 1 | +0.0018 +- 0.0033 | 0.2991 |
| 16,004 | own fit / hidden-state cosine | +0.0025 +- 0.0032 / +0.0021 +- 0.0029 | 0.2204 / 0.2426 |

On those 16,004 pairs shared text itself has b = +0.0059 +- 0.0033, but +0.0124 in one window and -0.0002 in the other. P1 is met here on the same data that suggested
shared text, so this is not evidence for it.

**Plant check** (`plant.py 5000 77`): known effects added to the 16,004 real pairs, with labels redrawn and real loss changes shuffled between queries; 5,000 runs. When the planted
effect is unrelated to every real score, the correct score passes in 1.000, a correct score with heavy noise in 0.988, and the useless ones at the promised 5%:
relevance x own fit on real text 0.049, own fit 0.047, BM25 0.055, shared text 0.048, random 0.046. With no effect, or the same effect everywhere, all seven scores
pass in 0.045 to 0.060. When the effect grows with shared text, relevance x own fit passes in 0.086 and BM25 in 0.126, because they really are related to it there.
A first set of 400 runs had some useless scores at 0.070 to 0.077 with no effect; that is why I ran 5,000.

**Main test, expected.** 26.1 GB of public downloads: 48 checkpoints (18.0 GB) and tokens (8.1 GB). About 430,000 gradient pairs. A bare gradient took 0.092 s on the GPU; the pilot
job took about 0.15 s per pair with one more score, on a busy computer. So **about 11 to 19 hours of GPU time**, one resumable job per window, plus under 1 hour for the rest.
A deliberate kill and resume kept the saved rows identical. Pilot so far: about 2.5 hours, and 3.8 GB downloaded.
Sources, ungated, no account: `EleutherAI/pile-deduped-pythia-preshuffled` (no licence listed); `EleutherAI/pythia-160m-deduped` and `pythia-70m-deduped` (Apache 2.0).

**File checks.** `manifest.txt` holds the size and SHA-256 of all 48 checkpoints, read from the public listing before the lock
(`manifest.py`): one size, 48 different hashes. `fetch` refuses a file that does not match. The token files have no published hash per
range; only their length is checked.

**Frozen files (SHA-256):**
- `core.py` 8bf14bb9cef218474bd2d95158a101da60eaf54eccfcc6ebeda675e567a306fe
- `run.py` ca58edc4151850daeb05796173565d039facffb0aa2c812705f772e9cd5f51f9
- `neox.py` 600c1ed6c870eaf24f8c74955acc1e28284eaf867c4c4df2f224344025a6e31a
- `get_data.py` bca3965a7557ebe2839129c3be8d650ddd0bad00f0243e616152d1cfcd380387
- `manifest.txt` dd97fd30178e45eb79da167864654ed557f730ae00f6d5a206b9f5d6cff19dc1

## 10. Strongest objections

1. **It measures fresh influence only.** The effect is mostly gone within a few hundred steps at 160M, while users of attribution
   want lasting influence. A pass says nothing about the final model. Larger models keep more (2406.04327), but were not tested.
2. The queries are rare repeated strings, so this is close to verbatim copying, where text overlap is at its best. Facts stated
   in other words are not covered.
3. Published pieces are close: Lesci has the shuffle as an experiment, MathaMAGICal the scoring before training. The new part is
   the combination and the count-fixed test: a smaller methods contribution, not a large one.
4. One run and one order. A pass is about Pythia-160M-deduped near sixteen checkpoints.

STATUS: STATED
