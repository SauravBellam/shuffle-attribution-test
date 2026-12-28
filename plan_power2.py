"""Power of the main test from pilot numbers (runs/peek.log): s.e. of b in one window 0.0024; shared-text b 0.0062 and 0.0036, pooled 0.0049.
P3 paired test: D = b_gradient - half b_shared; its s.e. is taken from the pilot dry run when given as argument 1 (one-window size), else sqrt(1.25) x."""
import sys, math
from statistics import NormalDist as N
P, q = N().cdf, N().inv_cdf; s1 = .0024; d1 = float(sys.argv[1]) if len(sys.argv) > 1 else s1 * math.sqrt(1.25)
print("windows | P1 (1%) at b=0.0036, 0.0049 | gradient PASSES at b=0.005, 0.0025 | gradient WEAKER, true b=0, shared 0.0036, 0.0049, 0.0062 | clear verdict if gradient b = 0, 0.0012, 0.0025, 0.005 (shared 0.0049)")
for J in (2, 4, 6, 8, 12, 14, 16, 18, 20, 24):
    s, d = s1 / math.sqrt(J), d1 / math.sqrt(J); a = q(.99); g = q(.9875); r = lambda t: P(-t / d - g)
    clear = [1 - (1 - P(b / s - g)) * (1 - r(b - .00245)) for b in (0, .0012, .0025, .005)]
    print(f"{J:7d} | {P(.0036/s-a):.2f} {P(.0049/s-a):.2f} | {P(.005/s-g):.2f} {P(.0025/s-g):.2f} | {r(-.0018):.2f} {r(-.00245):.2f} {r(-.0031):.2f} | " + " ".join(f"{c:.2f}" for c in clear))
