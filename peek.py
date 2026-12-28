"""Pilot: effect sizes of the cheap scores on ALL pilot pairs, and the average early-minus-late effect, for planning."""
import numpy as np
np.seterr(all="ignore")
from core import *
O=f"{HERE}/runs/pilot"
for c in (51000,52000):
    z=np.load(f"{O}/prep_{c}.npz"); l=np.load(f"{O}/loss_{c}.npy"); w=np.zeros(l.shape[1]); q=z["q"]; Z=z["d"]<S; y=clean_loss(l[1]-l[2],w); k=np.bincount(q); m=np.bincount(q,Z)
    r=y.copy()
    for a in np.unique(k): r[k==a]-=r[k==a].mean()
    x=m-k/2; v=k/4; b=(x*r).sum()/v.sum(); se=np.sqrt(((x*r-b*v)**2).sum())/v.sum(); T=Test2(q,q,Z,y); ww=np.zeros(len(q))
    print(c,f"mean query loss {l[2].mean():.3f}, sd of clean fall {y.std():.3f}, pairs {len(q)}, after centring {len(q)-len(k)}; effect of one related sequence being early {b:+.4f} +- {se:.4f}")
    print("   share of pairs by shared length 0/1-7/8-31/32:",np.round(np.bincount(np.digitize(z["ext"],[1,8,32]))/len(q),3))
    for n,s in (("shared_text",z["ext"]),("bm25",z["bm25"])): a,_,e=T.b(normal_scores(s,ww)); print(f"   {n}: b {a:+.4f} +- {e:.4f}")
    n0=2*y.std()/np.sqrt(len(q)-len(k)); print(f"   simple s.e. formula 2 sd/sqrt(pairs - queries) = {n0:.4f}")
    for lo,hi in ((2,2),(3,4),(5,8)):
        s=(k>=lo)&(k<=hi); print(f"   queries with {lo}-{hi} related: {s.sum()}, effect {(x*r)[s].sum()/v[s].sum():+.4f} +- {np.sqrt(((x*r)[s]**2).sum())/v[s].sum():.4f}, sd {y[s].std():.3f}, loss {l[2][s].mean():.2f}")
