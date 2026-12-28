"""Plant check on the real pilot pairs (real texts, scores, ties, group sizes). Each run: redraw every sequence's label by a fair coin; loss fall =
the real falls of the queries shuffled between queries (so real noise, no real effect) + sum over early sequences of a planted effect.
Prints how often each score passes test 2 (permutation-free z against 1.645 and 2.326; the permutation p is compared on 40 runs)."""
import sys, os, numpy as np
from statistics import NormalDist
from core import *
O = f"{HERE}/runs/pilot"; RUNS = int(sys.argv[1]); names = ["dot"] + [f"adam_{f:g}" for f in DAMP] + ["own_fit", "rep"]
q = []; w = []; Y = []; ext = []; bm = []; g = []; off = 0; wq = []
for c in (51000, 52000):
    z = np.load(f"{O}/prep_{c}.npz"); l = np.load(f"{O}/loss_{c}.npy"); G = np.load(f"{O}/grad_{c}.npy"); h = np.isfinite(G).all(1); n = z["q"][h].max() + 1
    q.append(z["q"][h] + off); w += [c] * h.sum(); wq += [c] * n; off += n; Y.append((l[1] - l[2])[:n]); ext.append(z["ext"][h]); bm.append(z["bm25"][h]); g.append(G[h])
q, Y, ext, bm, g = map(np.concatenate, (q, Y, ext, bm, g)); w = np.array(w); wq = np.array(wq); base = clean_loss(Y, wq); R = np.random.default_rng(int(sys.argv[2]) if len(sys.argv) > 2 else 11); ns = lambda s: normal_scores(s, w)
rel_fit = bm * np.exp(g[:, names.index("own_fit")]); print(len(Y), "queries", len(q), "pairs")
for plant in ("random latent effect, unrelated to any real score", "effect grows with real shared text", "same effect for every related sequence", "no effect"):
    hits = {}; agree = []
    for r in range(RUNS):
        e = R.normal(size=len(q)); tau = {"r": .035 * np.exp(.8 * e - .32), "e": .015 + .045 * (ext >= 8) + .02 * ((ext > 0) & (ext < 8)), "s": np.full(len(q), .035), "n": np.zeros(len(q))}[plant[0]]
        if plant[0] == "s": tau = np.full(len(q), .035)
        Z = R.random(len(q)) < .5; y = np.empty(len(Y))
        for x in np.unique(wq): m = np.nonzero(wq == x)[0]; y[m] = base[R.permutation(m)]
        y = clean_loss(y + np.bincount(q, tau * Z, len(Y)), wq); T = Test2(q, q, Z, y)
        S_ = {"correct": tau + 1e-9 * R.random(len(q)), "correct + noise (corr about 0.5)": e + 1.7 * R.normal(size=len(q)), "shared_text": ext, "bm25": bm, "relevance x own fit (bm25 x exp(-own loss))": rel_fit, "own fit": g[:, names.index("own_fit")], "random": R.random(len(q))}
        for n, s in S_.items():
            t = T.std(ns(s)); v = np.bincount(q, t * t) * T.m * (T.k - T.m) / (T.k * (T.k - 1)); z = (t * Z * y[q]).sum() / np.sqrt((v * y ** 2).sum()); hits.setdefault(n, []).append(z)
            if r < 6 and n in ("random", "shared_text"): agree.append((1 - NormalDist().cdf(z), T.p([ns(s)], 1000, r)[0]))
    print(f"\nplant: {plant}; largest gap between z-based and permutation p in 12 checks: {max(abs(a - b) for a, b in agree):.3f}")
    for n, z in hits.items(): z = np.array(z); print(f"   {n:46s} passes at 5%: {(z > 1.645).mean():.3f}   at 1%: {(z > 2.326).mean():.3f}")
