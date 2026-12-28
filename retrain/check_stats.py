"""Checks rt.py's statistics on made-up data with a known answer (no model). python check_stats.py
Each query has 2 to 8 related pieces; a piece trained on lowers the query's loss by 0.03 (being related) + BETA x its score.
Expected: the retrained b and the mean of the single-run b both near BETA; sd near err; a random score near 0 with p<=0.05 in about 5%;
the usual check is positive for 'related only' although that score ranks nothing."""
import numpy as np, rt
from rt import Test2, pooled, lds
BETA, NQ, R = 0.02, 3000, 12; rng = np.random.default_rng(0)
k = rng.integers(2, 9, NQ); q = np.repeat(np.arange(NQ), k); s = rng.normal(size=len(q)); T0 = Test2(q, q, np.zeros(len(q)), np.zeros(NQ))
good = T0.std(s); rand = T0.std(rng.normal(size=len(q))); level = rng.normal(size=NQ) * .2; start = np.r_[0, np.cumsum(k)][:-1]
Z = np.stack([(np.argsort(np.argsort(rng.random(len(q)) + q)) - start[q]) < rng.binomial(k, .5)[q] for _ in range(R)])   # m early of k, chosen at random
Y = np.stack([level + np.bincount(q, z * (.03 + BETA * good), NQ) + rng.normal(size=NQ) * .1 for z in Z]); Yc = Y - Y.mean(1, keepdims=True)
M = np.stack([np.bincount(q, z, NQ) for z in Z]); kk = np.bincount(q)
for name, sc in (("good", good), ("random", rand)):
    T = [Test2(q, q, Z[i], Yc[i]) for i in range(R)]; b, se = np.array([[t.b(sc)[0], t.b(sc)[2]] for t in T]).T; p = np.array([t.p([sc], 400, i)[0] for i, t in enumerate(T)])
    ss = np.bincount(q, sc ** 2, NQ); V = M * (kk - M) / (kk * (kk - 1)) * ss; A = np.stack([np.bincount(q, sc * z, NQ) for z in Z]); br, sr, rf = pooled(A, V, M, Yc)
    print(f"{name:7s} true b {BETA if name == 'good' else 0:.4f}; single runs: mean {b.mean():+.4f}, sd {b.std(ddof=1):.4f}, stated err {se.mean():.4f}, p<=0.05 in {(p <= .05).mean():.2f}; retrained {br:+.4f} +- {sr:.4f}; r fixed {rf:+.3f}; usual check {lds(np.stack([np.bincount(q, sc * z, NQ) for z in Z]), Y)[0]:+.3f}")
print(f"related only: usual check {lds(M.astype(float), Y)[0]:+.3f}")
