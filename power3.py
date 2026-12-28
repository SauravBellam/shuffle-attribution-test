"""Extra power figures for section 7 of the statement. 16 windows; one-window errors from the dry run: gradient b 0.0026, D 0.0029."""
import math
from statistics import NormalDist
N = NormalDist(); g = N.inv_cdf(.9875); J = 16; s = .0026 / math.sqrt(J); d = .0029 / math.sqrt(J)
print("one-window error of a gradient b from the dry run: 0.0033 to 0.0035 on 16,004 pairs, scaled to 26,780:", [round(e * math.sqrt(16004 / 26780), 4) for e in (.0033, .0035)])
print("gradient score 'passes' at true b = 0.0018, 0.0025, 0.005:", [round(N.cdf(b / s - g), 2) for b in (.0018, .0025, .005)])
n = 20001; B = [NormalDist(.0049, .0017).inv_cdf((i + .5) / n) for i in range(n)]
print("useless gradient score 'weaker', shared-text b fixed at 0.0049:", round(N.cdf(.00245 / d - g), 2), "; averaged over 0.0049 +- 0.0017:", round(sum(N.cdf(b / 2 / d - g) for b in B) / n, 2))
p = (2 * N.cdf(3) - 1) ** J; print("gate holds by chance in all 16 windows:", round(p, 3), "; with P2 (0.974):", round(p * .974, 3))
