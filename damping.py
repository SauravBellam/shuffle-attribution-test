"""Choose the damping from the SIZE of the predicted loss fall only (never from its link with the measured fall). Pilot pairs."""
import numpy as np, sys
np.seterr(all="ignore")
from core import *
for c in (51000, 52000):
    f = f"{HERE}/runs/pilot/grad_{c}.npy"
    if not os.path.exists(f): continue
    g = np.load(f); h = np.isfinite(g).all(1); g = g[h]; q = np.load(f"{HERE}/runs/pilot/prep_{c}.npz")["q"][h]; n = np.bincount(q); top = lambda s: np.array([np.argmax(s[q == u]) for u in range(min(len(n), 1000))])
    print(c, len(g), "pairs. Predicted fall, nats per token (measured pooled effect 0.0131; rule: smallest damping with mean <= 0.0393)")
    for i, x in enumerate(DAMP): s = g[:, 1 + i]; r = [np.corrcoef(normal_scores(a, np.zeros(len(a))), normal_scores(b, np.zeros(len(b))))[0, 1] for a, b in ((s, g[:, 0]),)][0]; print(f"  damping {x:<6g} mean {s.mean():+.4f} median {np.median(s):+.5f}  1%/99% {np.quantile(s,.01):+.4f}/{np.quantile(s,.99):+.4f}  max |s| {abs(s).max():.3f}  positive {(s>0).mean():.2f}  rank corr with dot {r:.2f}")
