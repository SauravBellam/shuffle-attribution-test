# Checks after the result: shuffle-attribution-test (25 Dec 2026)

**No fatal error was found.** The gradient result is solid. The shared-text result (P1) is fragile, the text baselines were weak, and
the contribution is a small one. Every check here was run after the result was known, so it is exploratory. The scripts and logs of these checks are not included in this repository.

## The seven checks

1. **Numbers and runs: they match.** The table in `kill_test.md` agrees with `runs/main_analyse.log`. Separate code, working from the saved files, gives the same b, errors
   and p-values. All 20 stages in `main_chain.log` ended with exit 0, and none is missing. One promised number was not reported (F3).
2. **Lock: valid.** The statement hash equals the lock (24 Dec 22:32), the first main-set file is from the same minute, and all five frozen files still match. The code that ran is the
   design in section 8.
3. **Test validity: holds.** With real scores, real losses and redrawn labels (2,000 times), shared text passes at 5% in 4.8% and Adam in 4.5%; at 1%, 0.6% and 0.65%.
   In three windows, 6,000 sampled passages all lie in the sequence and on the side the label says, all query texts are right, and no pool sequence is used twice.
   No case was found where a useless score passes too often. The null is narrow, though: rejecting it shows some ranking information, not that a score is accurate (M1).
4. **Baseline: too weak.** Scores that need only a forward pass come close to the gradient scores (F2).
5. **Copied answer: no sign of it.** No published value of these b's was found. The 40-step pool and the damping came from pilot steps that the main test excludes.
6. **Proofs: there are none, and nothing numerical is called proved.** The p-value is called exact only if the shuffle is uniform, which is the right condition. The gate supports that but cannot prove it.
7. **Size: a small change to Lesci et al. (2406.04327).** They already use the Pythia shuffle as random assignment. New here, as far as the searches show: a score fixed
   beforehand, a different query text, and labels redrawn with the number early held fixed. MathaMAGICal (2611.19692) is second closest. The statement says this itself.

## Objections

**F1. FIXABLE. P1 is close to a coin toss and should not carry any claim.** With p = 0.0094 before redraw noise, 10,000 redraws print a value above 0.01 about 30% of the time,
which would have made the result FAIL. It also depends on choices made before the run: clipping losses at 2% instead of 1% gives p = 0.0125, at 5% 0.0153, and raw length instead of ranks 0.023; no
clipping gives 0.005. The PASS stands, because the rule was fixed. Fix: state the 30%, and say that shared text is only weakly shown to work. It was meant to be the positive control,
so the evidence that the test detects a real effect now comes from the gradient scores.

**F2. FIXABLE. The comparison "gradient beats text" used weak rivals.** All 431,254 pairs were scored with cheaper scores. All those tried:

| Score | Needs | b | Adam minus this |
|---|---|---|---|
| Adam-scaled gradient (locked) | backward pass | +0.0053 +- 0.0007 | |
| plain gradient dot (locked) | backward pass | +0.0043 +- 0.0007 | +0.0010 +- 0.0003 |
| output-layer gradient, matched string only | forward pass | +0.0042 +- 0.0007 | +0.0011 +- 0.0007 |
| output-layer gradient, whole passage | forward pass | +0.0033 +- 0.0006 | +0.0020 +- 0.0006 |
| hidden-state cosine at the matched string | forward pass | +0.0029 +- 0.0006 | +0.0024 +- 0.0007 |
| passage's loss on the string x that cosine | forward pass | +0.0022 +- 0.0006 | +0.0031 +- 0.0008 |
| passage's loss on the string | forward pass | +0.0019 +- 0.0006 | +0.0034 +- 0.0008 |
| copies of the string in the passage | text only | +0.0015 +- 0.0006 | +0.0038 +- 0.0009 |
| shared-text length (locked) | text only | +0.0014 +- 0.0006 | +0.0039 +- 0.0009 |

The output-layer score on the matched string does about as well as the plain gradient dot product, and its gap to Adam is 1.6 standard errors. The locked hidden-state cosine (b 0.0005) averaged over the
whole passage and so missed this. Adam does keep something of its own: b = 0.0030 +- 0.0007 after all these scores plus BM25 are removed together. Fix: say that gradient scores beat
*text overlap*, not cheap scores in general, and add this table marked as exploratory.

**F3. FIXABLE. The paired difference between scores was promised (section 4) but not reported.** Only the difference from *half* of shared text was printed. The full differences are Adam minus
shared text +0.0039 +- 0.0009 and dot minus shared text +0.0029 +- 0.0009. They support limit 4 of `kill_test.md`, which now gives no error for its claim.

**F4. FIXABLE. "Passes" must not be read as "accurate".** The Adam score is meant to be in nats, but the measured fall is only 0.25 +- 0.09 of the predicted one (raw values, falls
clipped as in the test). It overstates the effect about four times. Fix: report this next to the verdict.

**M1. MINOR.** The test has no scale for "good". No upper limit is known for b, so 0.0053 cannot be called strong or weak. For comparison, one related sequence being early is worth +0.0135 +- 0.0005 on average.

**M2. MINOR.** Claim (b), "does not pass useless scores", rests on scores that satisfy the null by construction. The harder trap (relevance x own fit) was tested only with planted effects on pilot data.

**M3. MINOR.** One model, one order, effects within 40 steps, rare repeated strings. Nothing here shows the test working on lasting influence, paraphrased facts or a second run. The files say so; any summary must too.

**M4. MINOR.** Two recent papers were missing from the prior-art search. 2611.19451 lowers the cost of validating attribution but still retrains, so it is a rival for the same use. 2609.19589 finds that
gradient similarity follows answer format more than task, which matters for F2. Neither contains this test. One alphaXiv search and one web search were run, and selected pages of both papers were read; this is not proof that nobody has done it.

## Not checked
The gradient scores were not recomputed here. Matching was checked for wrong entries, not for missed matches. The published order was not
checked beyond the gate and the average gain above, which would be near zero if the early and late labels were wrong.

Verdict: holds.
