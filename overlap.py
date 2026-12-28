"""Pilot 2d. (i) Is the boundary at step 51000 sharp? (ii) How uneven are true effects across related sequences? Splits last-40-step pairs by how
far the match with the query extends beyond the n-gram to the left (0-32 tokens). Lexical only; used for the power estimate. No gradient score here."""
import os,numpy as np
np.seterr(all="ignore"); HERE=os.path.dirname(os.path.abspath(__file__))
P=["50000_50040","50320_50360","50640_50680","50960_51000","51000_51040","51320_51360","51640_51680","51960_52000"]
M=[np.memmap(f"{HERE}/downloads/data/steps_{x}.bin",dtype="<u2",mode="r").reshape(-1,2049) for x in P]
C=np.memmap(f"{HERE}/downloads/data/steps_52000_52040.bin",dtype="<u2",mode="r").reshape(-1,2049)
for n in (4,8):
    l=np.load(f"{HERE}/runs/qloss_160m_{n}.npy"); Z=np.load(f"{HERE}/runs/match_{n}.npz"); q,d,w=Z["q"],Z["d"],Z["where"]; N=l.shape[1]
    ys=[]
    for y in (l[0]-l[1],l[1]-l[2]): y=np.clip(y,*np.quantile(y,[.01,.99])); ys.append(y-y.mean())
    def sl(m,y): x=np.bincount(q[m],minlength=N).astype(float); k=x.sum(); x-=x.mean(); return f"{(x*y).sum()/(x*x).sum():+.4f} +- {y.std()/(x*x).sum()**.5:.4f} ({int(k)} pairs)"
    for a,t in ((153600,"50990-50999"),(163840,"51000-51009"),(174080,"51010-51019")): print(f"n={n} steps {t}: slope on 50k->51k fall {sl((d>=a)&(d<a+10240),ys[0])}")
    sel=np.nonzero(((d>=122880)&(d<163840))|(d>=286720))[0]; ext=-np.ones(len(d),int)
    for i in sel:
        s=np.array(M[d[i]//40960][d[i]%40960]); r,c=w[q[i]]; g=np.array(C[r,c-32:c+n]); best=0
        for p in np.nonzero((np.lib.stride_tricks.sliding_window_view(s,n)==g[32:]).all(1))[0]:
            e=0
            while e<32 and p-e-1>=0 and s[p-e-1]==g[31-e]: e+=1
            best=max(best,e)
        ext[i]=best
    for lo,hi in ((0,0),(1,7),(8,31),(32,32)):
        m=(ext>=lo)&(ext<=hi); print(f"  match extends {lo}-{hi} tokens left: 50k->51k {sl(m&(d<163840),ys[0])}; 51k->52k {sl(m&(d>=286720),ys[1])}")
    np.save(f"{HERE}/runs/ext_{n}.npy",ext)
