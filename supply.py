"""How many usable queries does one window give? Pool = 40 steps before and 40 steps after a checkpoint (here the pilot's 50960-51039, not for the
main test). Query = an 8-token string in a later sequence that 2 to 8 pool sequences contain; one query per sequence, each pool sequence used once.
Also checks that matched sequences split evenly between pilot windows, as a random order requires."""
import numpy as np,os,sys
HERE=os.path.dirname(os.path.abspath(__file__)); D=f"{HERE}/downloads/data/steps_%s.bin"; n=8
for m in (4,8,16):
    d=np.unique(np.load(f"{HERE}/runs/match_{m}.npz")["d"]); c=np.bincount(d//40960,minlength=8); k=(d<163840).sum(); print(f"n={m}: distinct matched sequences {len(d)}, in window 1 {k/len(d):.4f}, z={(k-len(d)/2)/(len(d)/4)**.5:+.1f}; by chunk {c}, chi2(7)={((c-c.mean())**2/c.mean()).sum():.1f}")
mul=np.uint64(0x9E3779B97F4A7C15)
def H(a):
    w=a.shape[1]-n+1; h=np.zeros((a.shape[0],w),np.uint64)
    for k in range(n): h=(h^(a[:,k:k+w].astype(np.uint64)+np.uint64(1)))*mul; h^=h>>np.uint64(29)
    return h
rng=np.random.default_rng(2); C=np.memmap(D%"52000_52040",dtype="<u2",mode="r").reshape(-1,2049); hs=[];wr=[]
for b in range(0,len(C),2048):
    a=np.array(C[b:b+2048]); h=H(a); r=np.repeat(np.arange(len(a)),64); c=rng.integers(33,2049-n-1,len(r)); g=np.stack([a[r,c+k] for k in range(n)],1); s=np.sort(g,1)
    ok=((s[:,1:]!=s[:,:-1]).sum(1)+1>=6)&(g!=0).all(1); hs.append(h[r,c][ok]); wr.append(r[ok]+b)
hs=np.concatenate(hs); wr=np.concatenate(wr); hs,i=np.unique(hs,return_index=True); wr=wr[i]; T=np.zeros(1<<28,bool); msk=np.uint64((1<<28)-1); T[(hs&msk).astype(np.int64)]=True; q=[];d=[]
for f,x in enumerate(("50960_51000","51000_51040")):
    M=np.memmap(D%x,dtype="<u2",mode="r").reshape(-1,2049)
    for b in range(0,len(M),1024):
        h=H(np.array(M[b:b+1024])); r,c=np.nonzero(T[(h&msk).astype(np.int64)]); v=h[r,c]; j=np.minimum(np.searchsorted(hs,v),len(hs)-1); ok=hs[j]==v; q.append(j[ok]); d.append(r[ok]+b+f*40960)
k=np.unique(np.concatenate(q).astype(np.int64)*100000+np.concatenate(d)); q,d=k//100000,k%100000; cnt=np.bincount(q,minlength=len(hs)); st=np.r_[0,np.cumsum(cnt)]
used=np.zeros(81920,bool); usedC=np.zeros(len(C),bool); K=[]
for a in rng.permutation(np.nonzero((cnt>=2)&(cnt<=8))[0]):
    if usedC[wr[a]]: continue
    e=d[st[a]:st[a+1]]; e=e[~used[e]]
    if len(e)>=2: used[e]=True; usedC[wr[a]]=True; K.append(len(e))
K=np.array(K); print(f"one window: {((cnt>=2)&(cnt<=8)).sum()} candidate strings -> {len(K)} disjoint queries, {K.sum()} pairs, pairs minus queries {K.sum()-len(K)}")
