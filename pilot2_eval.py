"""Pilot 2b. Loss on the rare n-gram inside its (never trained) query sequence, 32 tokens of context, at three checkpoints.
Slope = fall in loss 50k->51k per extra pool sequence trained on in that window rather than in the next one. p by re-drawing sequence labels.
The 51k->52k window must show the opposite sign; this is the check of the stored order for text other than the document itself."""
import sys,os,numpy as np,torch,time
from neox import *
DEV=os.environ.get("DEV","mps"); HERE=os.path.dirname(os.path.abspath(__file__)); size=sys.argv[1]; t0=time.time(); R=np.random.default_rng(3)
C=np.memmap(f"{HERE}/downloads/data/steps_52000_52040.bin",dtype="<u2",mode="r").reshape(-1,2049)
ns=[int(a) for a in sys.argv[2:]]; Z={n:np.load(f"{HERE}/runs/match_{n}.npz") for n in ns}; L={n:[] for n in ns}
for step in (50000,51000,52000):
    p=load(size,step,DEV)
    with torch.no_grad():
        for n in ns:
            w=Z[n]["where"]; X=torch.tensor(np.stack([C[r,c-32:c+n] for r,c in w]).astype(np.int64))   # last n tokens are the n-gram
            L[n].append(torch.cat([tokloss(p,size,X[b:b+256].to(DEV),keep=n-1).mean(1).cpu() for b in range(0,len(X),256)]).numpy())
    print(size,step,f"{time.time()-t0:.0f}s",flush=True)
for n in ns:
    l=np.stack(L[n]); q,d=Z[n]["q"],Z[n]["d"]; N=l.shape[1]; lab=(d<163840).astype(float); np.save(f"{HERE}/runs/qloss_{size}_{n}.npy",l)
    u,inv=np.unique(d,return_inverse=True)
    print(f"\n{size} n={n}: {N} queries, mean n-gram loss {l.mean(1).round(3)}")
    for nm,y,s in (("50k->51k",l[0]-l[1],1),("51k->52k",l[1]-l[2],-1)):
        lo,hi=np.quantile(y,[.01,.99]); yw=np.clip(y,lo,hi)
        def T(lb,yy=yw-yw.mean()):
            x=np.bincount(q,2*lb-1,N)/2; return x@yy/(x@x),x
        b,x=T(lab); null=np.array([T(R.integers(0,2,len(u))[inv].astype(float))[0] for _ in range(2000)])
        pv=(1+(s*null>=s*b).sum())/2001
        print(f"  {nm}: sd of loss fall {y.std():.3f} (clipped {yw.std():.3f}); slope per sequence {b:+.4f}, null sd {null.std():.4f}, z={b/null.std():+.1f}, one-sided p={pv:.4f}; slope/sd={b/yw.std():+.4f}; queries for 80% power at this slope {(2.49*null.std()/abs(b))**2*N:.0f}")
        if s==1:
            for lo_,hi_,t in ((0,40960,"steps 0-39"),(40960,81920,"320-359"),(81920,122880,"640-679"),(122880,163840,"960-999")):
                m=(d>=lo_)&(d<hi_); x=np.bincount(q[m],minlength=N).astype(float); x-=x.mean(); print(f"      exposed at {t}: slope {x@yw/(x@x):+.4f} +- {yw.std()/(x@x)**.5:.4f}")
