"""Where exactly is the boundary? Slope of the query's loss fall on the number of related sequences trained on in each 5-step block around the
checkpoint, both pilot windows pooled. Then: what a wrong boundary does to test 2 (labels shifted by s steps), by simulation on the pilot pairs."""
import sys, numpy as np
np.seterr(all="ignore"); RUNS = int(sys.argv[1]) if len(sys.argv) > 1 else 300
from core import *
O = f"{HERE}/runs/pilot"; xs = []; ys = []
for c in (51000, 52000):
    z = np.load(f"{O}/prep_{c}.npz"); l = np.load(f"{O}/loss_{c}.npy"); y = clean_loss(l[1] - l[2], np.zeros(l.shape[1])); X = np.zeros((l.shape[1], 16)); np.add.at(X, (z["q"], z["d"] // 5120), 1); xs.append(X - X.mean(0)); ys.append(y)
X = np.concatenate(xs); y = np.concatenate(ys); C = np.linalg.inv(X.T @ X); b = C @ (X.T @ y); se = np.sqrt(np.diag(C) * (y - X @ b).var())
for i in range(16): print(f"steps {5*i-40:+d} to {5*i-36:+d} from the checkpoint: {b[i]:+.4f} +- {se[i]:.4f}")
for nm, i in (("early 40", range(8)), ("last 10 early", (6, 7)), ("first 5 late", (8,)), ("first 10 late", (8, 9)), ("late 11-40", range(10, 16))): v = np.zeros(16); v[list(i)] = 1 / len(i); print(f"{nm}: {v@b:+.4f} +- {(v@C@v*(y-X@b).var())**.5:.4f}")
R = np.random.default_rng(0); q = np.concatenate([np.load(f"{O}/prep_{c}.npz")["q"] + k for c, k in ((51000, 0), (52000, 10**5))]); q = np.unique(q, return_inverse=True)[1]; base = y
print(f"\nTrue boundary s steps after the assumed one: mean z of a perfect score, and false-pass rate at 5% of a random score ({RUNS} runs)")
for s in (0, 5, 10, 20):
    a = []; f = []
    for _ in range(RUNS):
        pos = R.random(len(q)) * 80; Z = pos < 40; true = pos < 40 + s; e = R.normal(size=len(q)); tau = .035 * np.exp(.8 * e - .32); Y = base[R.permutation(len(base))] + np.bincount(q, tau * true, len(base)); Y -= Y.mean(); T = Test2(q, q, Z, Y)
        for sc, o in ((e, a), (R.normal(size=len(q)), f)): b_, _, _ = T.b(sc); t = T.std(sc); v = np.bincount(q, t * t) * T.m * (T.k - T.m) / (T.k * (T.k - 1)); o.append((t * Z * Y[q]).sum() / np.sqrt((v * Y ** 2).sum()))
    print(f"  s={s:2d}: z {np.mean(a):5.1f}   false passes {np.mean(np.array(f) > 1.645):.3f}")
