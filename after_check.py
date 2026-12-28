"""After the locked run, exploratory: recomputes b, the analytic p and extra redraws without core.py and without matrix products. Cannot change the locked result.
python after_check.py SEED DRAWS"""
import sys, numpy as np
from math import erfc, sqrt
from scipy.stats import rankdata, norm
seed, draws = map(int, sys.argv[1:]); S = 40960
C = [12000,16000,20000,24000,28000,34000,40000,45000,56000,60000,66000,72000,76000,80000,86000,92000]
q=[];Z=[];F=[];sc={n:[] for n in ("shared_text","bm25","dot","adam_1")};off=0
nq=lambda s: norm.ppf((rankdata(s)-.5)/len(s))
for c in C:
    z=np.load(f"runs/main/prep_{c}.npz"); l=np.load(f"runs/main/loss_{c}.npy"); g=np.load(f"runs/main/grad_{c}.npy")
    f=l[1]-l[2]; f=np.clip(f,*np.quantile(f,[.01,.99])); F.append(f-f.mean()); q.append(z["q"]+off); off+=len(f); Z.append(z["d"]<S)
    for n,s in zip(sc,(z["ext"],z["bm25"],g[:,0],g[:,1])): sc[n].append(nq(s))
q=np.concatenate(q);Z=np.concatenate(Z);F=np.concatenate(F);k=np.bincount(q);m=np.bincount(q,Z)
assert (np.diff(q)>=0).all(); vf=m*(k-m)/(k*(k-1))
def cen(s): s=np.concatenate(s); return s-(np.bincount(q,s)/k)[q]
D={n:cen(s) for n,s in sc.items()}
if seed==0:
    for n,s in D.items():
        s=s/sqrt((s*s).sum()/(len(s)-len(k))); ss=np.bincount(q,s*s); A=np.bincount(q,s*Z); V=(vf*ss).sum()
        assert np.isfinite(s).all(); t=(A*F).sum()/sqrt((vf*ss*F*F).sum()); print(f"{n:12s} b {(A*F).sum()/V:+.4f}  exact-variance z {t:+.3f}  one-sided p {erfc(t/sqrt(2))/2:.2e}")
names=["shared_text","dot","adam_1"]; M=[D[n]*F[q] for n in names]; obs=[x[Z].sum() for x in M]; hit=np.zeros(3,int); r=np.random.default_rng(1000+seed); st=np.r_[0,np.cumsum(k)][:-1]; lim=(np.arange(len(q))-st[q])<m[q]
for _ in range(draws):
    e=np.argsort(q+r.random(len(q))*.999)[lim]
    for i,x in enumerate(M): hit[i]+=x[e].sum()>=obs[i]-1e-9
print("seed",seed,"draws",draws,"hits",dict(zip(names,hit.tolist())))
