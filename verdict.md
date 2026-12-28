# Verdict: shuffle-attribution-test (25 Dec 2026)

SMALLER CONTRIBUTION: A test that uses a training run's own public shuffle to check, without retraining, whether attribution scores fixed in advance say which related texts lower a query's loss. On Pythia-160M-deduped (16 windows, 431,254 pairs) both gradient scores pass and useless scores do not. For people who build or choose attribution methods and have a run with a public random order and frequent checkpoints.

## Shown
- Locked test: PASS. Checks after the result: no error affecting the numbers.
- Adam-scaled gradient b = 0.0053 +- 0.0007, plain gradient 0.0043 +- 0.0007 nats per token, positive in all 16 windows, also with shared-text length held fixed.
- Both beat shared-text length on the same pairs, by 0.0039 +- 0.0009 and 0.0029 +- 0.0009.
- The obvious version of the test, which redraws all labels, is fooled by a useless score in 72% of toy runs (`toy_traps.py`). Holding the number of early texts fixed repairs this.

## Not shown
- **That gradients are needed.** After the result, a forward-pass score came within 0.0011 +- 0.0007 of Adam. That finding is exploratory, and its code is not part of the locked code.
- That shared text works well. P1 passed at 0.0096 against 0.01, and about 30% of random seeds would have given FAIL.
- That a passing score is accurate: Adam overstates the loss fall about four times. There is no scale for what a good b is.
- **That this test agrees with retraining**, the usual check. The two were not compared.
- Lasting influence, facts in other words, a second model or a second data order. Effects here are within 40 training steps.

## Size
Small. Lesci et al. (2406.04327) already used this shuffle as a random experiment, and MathaMAGICal (2611.19692) scored texts before training on them. The combination and the count-fixed test were not found in the listed searches;
that is not proof that nobody has done it.

## Next steps
Each needs a new statement and a new lock. In order: (1) forward-pass scores as locked rivals to Adam; (2) a second order, such as a PolyPythias seed (index maps about 2.8 GB each, decoding not yet checked); (3) a small run where the same scores are also
checked by retraining. The third matters most: it would show whether this free test can stand in for the costly one.

Compute: 13.2 hours for the main test, about 2.9 hours for the scoring in the checks after the result and about 2.5 hours for the pilot.
