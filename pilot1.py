"""Pilot 1. (a) Does the stored order match training? (b) how much does being trained on in the window move a sequence's loss, and the loss of a
64-token span of it without its context? (c) noise of the loss change. Exposed = steps 50000-50999, not yet = 51000-51999."""
import sys,time,numpy as np,torch,os
from neox import *
size=sys.argv[1]; dev=os.environ.get("DEV","mps"); HERE=os.path.dirname(os.path.abspath(__file__)); t0=time.time()
rng=np.random.default_rng(0); N=256
ch=["50000_50040","50640_50680","50960_51000","51000_51040","51640_51680","51960_52000","52000_52040"]  # first two trials used 9 chunks and 2048 tokens: too slow, stopped unread
seqs=[]; spans=[]
for c in ch:
    m=np.memmap(f"{HERE}/downloads/data/steps_{c}.bin",dtype="<u2",mode="r").reshape(-1,2049)
    i=np.sort(rng.choice(len(m),N,False)); s=np.array(m[i]).astype(np.int32); seqs.append(s[:,:513])
    st=rng.integers(0,2049-65,N); spans.append(np.stack([s[j,a:a+65] for j,a in enumerate(st)]))
seqs=np.stack(seqs); spans=np.stack(spans); out={}
for step in (50000,51000,52000):
    p=load(size,step,dev)
    with torch.no_grad():
        for nm,A,bs in (("full",seqs,16),("span",spans,128)):
            X=torch.tensor(A.reshape(-1,A.shape[-1])); r=[]; None
            for b in range(0,len(X),bs): r.append(tokloss(p,size,X[b:b+bs].to(dev)).mean(1).cpu())
            out[f"{nm}_{step}"]=torch.cat(r).numpy().reshape(len(ch),N)
    print(size,step,"mean full loss",out[f"full_{step}"].mean(),"span",out[f"span_{step}"].mean(),f"{time.time()-t0:.0f}s",flush=True)
np.savez(f"{HERE}/runs/pilot1_{size}.npz",**out)
for nm in ("full","span"):
    d1=out[nm+"_50000"]-out[nm+"_51000"]; d2=out[nm+"_51000"]-out[nm+"_52000"]
    print(f"\n{size} {nm}: fall in loss (nats/token), mean +- s.e. by data chunk")
    for k,c in enumerate(ch):
        f=lambda d:f"{d[k].mean():+.4f} +- {d[k].std(ddof=1)/N**.5:.4f} (sd {d[k].std(ddof=1):.3f})"
        print(f"  {c}  50k->51k {f(d1)}   51k->52k {f(d2)}")
    for nm2,d,a,b in (("window 1",d1,slice(0,3),slice(3,7)),("window 2",d2,slice(3,6),slice(6,7))):
        x,y=d[a].ravel(),d[b].ravel(); e=x.mean()-y.mean(); se=(x.var()/len(x)+y.var()/len(y))**.5
        print(f"  {nm2}: trained minus not-yet = {e:+.4f} +- {se:.4f}, z={e/se:.1f}, effect/sd={e/y.std():.3f}")
