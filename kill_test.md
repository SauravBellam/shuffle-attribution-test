# shuffle-attribution-test: locked main test (24 to 25 Dec 2026)

**Result by the locked rule: PASS. Verdict for both gradient scores: "passes".** Neither is "weaker than half of shared text".

Command: `runs/main_chain.sh`, which runs `run.py main fetch|prep|loss|grad|analyse`. Output: `runs/main_analyse.log`. Lock: `d833858abf1d`, 24 Dec 22:32,
before any main-set data was downloaded. Every stage ran once with exit 0; no retries. The five frozen files still match the statement.
16 windows, 431,254 pairs, all with gradient scores.

| Part of the mark | Needed | Found |
|---|---|---|
| Gate | every window within 3 standard errors | largest is 1.83: met |
| P1: shared text | p <= 0.01 | **p = 0.0096**: met, barely |
| P2: BM25 of another query | p > 0.01 | 0.4792: met |
| P2: shared text on the placebo outcome | p > 0.01 | 0.9478: met |
| P2: random scores with p <= 0.05 | at most 18 of 200 | 11: met |
| P3: a clear verdict on a gradient score | at least one | both pass, p = 0.0001 (the lowest 10,000 redraws can give) |

| Score | b, nats/token per within-query sd | p |
|---|---|---|
| Adam-scaled gradient dot product | +0.0053 +- 0.0007 | 0.0001 |
| gradient dot product | +0.0043 +- 0.0007 | 0.0001 |
| shared-text length | +0.0014 +- 0.0006 | 0.0096 |
| BM25 | +0.0008 +- 0.0006 | 0.0711 |
| hidden-state cosine | +0.0005 +- 0.0006 | 0.1724 |
| own fit | +0.0003 +- 0.0006 | 0.2937 |

Reported, not part of the mark: with shared-text length held fixed, the gradient scores keep b = 0.0051 (Adam) and 0.0044 (dot), both p = 0.0001. Both have a positive b in
all 16 windows; the per-window values are in the log.

## What limits this result

1. **P1 passed by a hair.** The mark was met on the one run the rule allows, and it stands. But the p-value without redraw noise is 0.0094 (`after_check.py`), and 10,000 redraws
   have a random error of about 0.001, so another random seed could have printed a number above 0.01 and turned PASS into FAIL. P1 is weak evidence.
2. **The pilot overstated shared text**: 0.0049 there, 0.0014 here. The power table gave P1 a power of 1.00, which was wrong for the true size. The pilot also gave the
   gradient scores 0.0018 to 0.0019, too low by more than half, though within its error.
3. **The effects are small.** Section 7 calls 0.005 the smallest b that matters. Adam is about there; the plain dot product is below it. This is a clear detection of a small effect.
4. **The "surprising result" of section 3 did not happen; the opposite did.** Gradient scores rank related text better than text overlap does here.
5. It is about fresh influence (up to 40 steps), rare repeated strings, one model and one data order (section 10).

## Check made after the run (exploratory, does not change the result)

The analysis printed NumPy warnings (divide by zero, overflow) from matrix products. `after_check.py` recomputes b and p from the saved files without `core.py` and without matrix
products: all scores are finite, and b is the same (0.0014, 0.0008, 0.0043, 0.0053). p without redraws: shared text 0.0094, BM25 0.0705, dot 1.6e-11, Adam 2.2e-15.
Five more seeds of 2,000 redraws (`runs/after_check_*.log`): shared text 97 of 10,000 at least as large; both gradient scores 0 of 10,000. The pilot run printed the same warnings.

Time: 13.2 hours in all, 12.4 of them for gradients (expected 11 to 19 GPU hours).

## Added after the result (25 Dec; exploratory, does not change the result)

From `checks_after_result.md`. The forward-pass scoring code used there is exploratory and not part of the locked code.

- **F1, P1 is fragile.** 10,000 redraws would print p above 0.01 about 30% of the time, which would have meant FAIL. Clipping losses at 2% instead of 1% gives p = 0.0125. Shared text
  is only weakly shown to work, so evidence that the test detects a real effect comes from the gradient scores.
- **F2, corrects limit 4 above: gradient scores beat text overlap, not cheap scores in general.** A score from the output layer on the matched string, needing only a forward pass, has b = 0.0042 +- 0.0007,
  about the same as the plain gradient (0.0043). Adam's lead over it is 0.0011 +- 0.0007, not a clear one. Adam keeps b = 0.0030 +- 0.0007 after the forward-pass and text scores are removed together. All nine scores are in `checks_after_result.md`.
- **F3, the paired differences promised in section 4 of the statement:** Adam minus shared text +0.0039 +- 0.0009; dot minus shared text +0.0029 +- 0.0009; Adam minus BM25 +0.0044 +- 0.0009.
- **F4, "passes" does not mean accurate.** The measured loss fall is 0.25 +- 0.09 of what the Adam score predicts, so it overstates the effect about four times.

STATUS: PASS
