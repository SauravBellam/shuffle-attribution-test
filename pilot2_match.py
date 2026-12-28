"""Pilot 2a. Queries = rare token n-grams found in steps 52000-52039 (trained on only after every checkpoint used). Pool = 160 steps from
50000-50999 (exposed, label 1) and 160 steps from 51000-51999 (not yet, label 0). A query is kept on POOLED content only, so its choice cannot
depend on the assignment: its n-gram occurs in 1 to 4 pool sequences in total. Saves the matched (query, sequence, label) pairs."""
import numpy as np,os,sys,time
HERE=os.path.dirname(os.path.abspath(__file__)); D=f"{HERE}/downloads/data/steps_%s.bin"; n=int(sys.argv[1]); t0=time.time()
P=["50000_50040","50320_50360","50640_50680","50960_51000","51000_51040","51320_51360","51640_51680","51960_52000"]
mul=np.uint64(0x9E3779B97F4A7C15)
def H(a):                                   # hash of every n-gram inside each row
    w=a.shape[1]-n+1; h=np.zeros((a.shape[0],w),np.uint64)
    for k in range(n): h=(h^(a[:,k:k+w].astype(np.uint64)+np.uint64(1)))*mul; h^=h>>np.uint64(29)
    return h
rng=np.random.default_rng(1); C=np.memmap(D%"52000_52040",dtype="<u2",mode="r").reshape(-1,2049)
hs=[];where=[]
for b in range(0,len(C),2048):
    a=np.array(C[b:b+2048]); h=H(a); m=len(a)
    r=np.repeat(np.arange(m),64); c=rng.integers(33,2049-n-1,len(r))   # 64 random positions per sequence, 32 tokens of context before
    g=np.stack([a[r,c+k] for k in range(n)],1); s=np.sort(g,1); ok=((s[:,1:]!=s[:,:-1]).sum(1)+1>=0.75*n)&(g!=0).all(1)
    hs.append(h[r,c][ok]); where.append(np.stack([r+b,c],1)[ok])
hs=np.concatenate(hs); where=np.concatenate(where); hs,i=np.unique(hs,return_index=True); where=where[i]
T=np.zeros(1<<28,bool); T[(hs&np.uint64((1<<28)-1)).astype(np.int64)]=True
qs=[];ds=[]
for f,name in enumerate(P):
    M=np.memmap(D%name,dtype="<u2",mode="r").reshape(-1,2049)
    for b in range(0,len(M),1024):
        h=H(np.array(M[b:b+1024])); r,c=np.nonzero(T[(h&np.uint64((1<<28)-1)).astype(np.int64)]); v=h[r,c]
        j=np.minimum(np.searchsorted(hs,v),len(hs)-1); ok=hs[j]==v
        qs.append(j[ok]); ds.append(r[ok]+b+f*40960)
    print(n,name,f"{time.time()-t0:.0f}s",flush=True)
q=np.concatenate(qs).astype(np.int64); d=np.concatenate(ds).astype(np.int64); k=np.unique(q*400000+d); q,d=k//400000,k%400000
cnt=np.bincount(q,minlength=len(hs)); keep=np.nonzero((cnt>=1)&(cnt<=4))[0]
rng.shuffle(keep); _,first=np.unique(where[keep,0],return_index=True); keep=keep[np.sort(first)][:12000]   # one query per sequence
idx=-np.ones(len(hs),np.int64); idx[keep]=np.arange(len(keep)); m=idx[q]>=0
np.savez(f"{HERE}/runs/match_{n}.npz",where=where[keep],q=idx[q[m]],d=d[m],cnt=cnt[keep])
print(f"n={n}: {len(hs)} n-grams tried, matched 0/1-4/5+: {(cnt==0).sum()}/{((cnt>=1)&(cnt<=4)).sum()}/{(cnt>4).sum()}; kept {len(keep)} queries, {m.sum()} pairs, {len(np.unique(d[m]))} distinct sequences, exposed share {(d[m]<163840).mean():.4f}")
