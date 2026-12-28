"""Pilot: can queries be chosen before the window (loss at c0, number related) to raise the signal? Both windows pooled. Exploratory."""
import numpy as np
np.seterr(all="ignore")
from core import *
O=f"{HERE}/runs/pilot"; q=[];Z=[];Y=[];E=[];w=[];wq=[];L0=[];B=[];off=0
for c in (51000,52000):
    z=np.load(f"{O}/prep_{c}.npz"); l=np.load(f"{O}/loss_{c}.npy"); q.append(z["q"]+off); off+=l.shape[1]; Z.append(z["d"]<S); Y.append(l[1]-l[2]); L0.append(l[1]); E.append(z["ext"]); B.append(z["bm25"]); w+=[c]*len(z["q"]); wq+=[c]*l.shape[1]
q,Z,Y,L0,E,B=map(np.concatenate,(q,Z,Y,L0,E,B)); w=np.array(w); wq=np.array(wq); k=np.bincount(q)
def show(t,s):
    sel=s[q]; u,qi=np.unique(q[sel],return_inverse=True); y=clean_loss(Y[u],wq[u]); T=Test2(qi,qi,Z[sel],y); m=np.bincount(qi,Z[sel]); kk=k[u]; r=y.copy()
    for a in np.unique(kk): r[kk==a]-=r[kk==a].mean()
    x=m-kk/2; e=(x*r).sum()/(kk/4).sum(); o=[]
    for sc in (E,B): b,_,se=T.b(normal_scores(sc[sel],w[sel])); o.append(f"{b:+.4f} +- {se:.4f} (z {b/se:+.1f})")
    print(f"{t:28s} {len(u):6d} queries {sel.sum():6d} pairs, sd {y.std():.3f}, mean effect {e:+.4f} (z {(x*r).sum()/np.sqrt(((x*r)**2).sum()):+.1f}); shared_text {o[0]}; bm25 {o[1]}")
for a,b in ((0,.1),(.1,.5),(.5,1),(1,2),(2,99),(.5,99)): show(f"c0 loss {a}-{b}",(L0>=a)&(L0<b))
for a,b in ((2,2),(3,4),(5,8),(2,4)): show(f"related {a}-{b}",(k>=a)&(k<=b))
show("c0 loss >0.5, related 2-4",(L0>=.5)&(k<=4)); show("all",k>0)
