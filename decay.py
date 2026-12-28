"""Pilot 2c. When in the window was the related sequence trained on? Slope of the loss fall 50k->51k (and 51k->52k) on exposure count, by position.
Exploratory: positions were looked at after seeing that the last chunk carried the effect. p for the last-40 slope: labels re-drawn between
the last 40 steps before 51000 and all 160 later pool steps."""
import sys,os,numpy as np
np.seterr(all="ignore"); HERE=os.path.dirname(os.path.abspath(__file__))
for n in sys.argv[1:]:
    f=f"{HERE}/runs/qloss_160m_{n}.npy"
    if not os.path.exists(f): continue
    l=np.load(f); Z=np.load(f"{HERE}/runs/match_{n}.npz"); q,d=Z["q"],Z["d"]; N=l.shape[1]; assert np.isfinite(l).all()
    for nm,y,o in (("50k->51k",l[0]-l[1],0),("51k->52k",l[1]-l[2],163840)):
        y=np.clip(y,*np.quantile(y,[.01,.99])); y=y-y.mean(); print(f"n={n} {nm}, noise sd {y.std():.3f}")
        for a,b,t in ((0,122880,"steps 0-679 (3 blocks of 40)"),(122880,163840,"last 40"),(122880,133120,"  40-31 before the end"),(133120,143360,"  30-21"),(143360,153600,"  20-11"),(153600,163840,"  last 10")):
            m=(d>=a+o)&(d<b+o); x=np.bincount(q[m],minlength=N).astype(float); k=x.sum(); x-=x.mean(); s=(x*y).sum()/(x*x).sum(); e=y.std()/(x*x).sum()**.5
            print(f"   {t:30s} {int(k):5d} pairs  slope {s:+.4f} +- {e:.4f}  z={s/e:+.1f}")
    y=l[0]-l[1]; y=np.clip(y,*np.quantile(y,[.01,.99])); y-=y.mean(); m=d>=122880; u,inv=np.unique(d[m],return_inverse=True); lab=d[m]<163840; R=np.random.default_rng(0)
    T=lambda L:np.bincount(q[m],L-.2,N)@y; null=np.array([T((R.random(len(u))<.2)[inv].astype(float)) for _ in range(5000)]); t=T(lab.astype(float))
    print(f"   randomisation test, last 40 steps against 160 later steps: z={(t-null.mean())/null.std():+.1f}, one-sided p={(1+(null>=t).sum())/5001:.4f}")
