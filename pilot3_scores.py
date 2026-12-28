"""Pilot 3. Size and spread of gradient scores fixed at step 50000, for power only. The link between score and measured loss change is NOT computed.
For pairs (query, pool sequence) from the n-gram match: first-order predicted fall in the query's n-gram loss from one Adam-scaled step on the 256
tokens of the sequence around the match: lr * g_q . (g_d / sqrt v), g_d summed over tokens / (1024*2048). v = mean^2 + var/1024 from 96 random pieces."""
import sys,os,numpy as np,torch,time,math
from neox import *
HERE=os.path.dirname(os.path.abspath(__file__)); size,n,NQ=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]); dev=os.environ.get("DEV","mps"); t0=time.time(); R=np.random.default_rng(5)
P=["50000_50040","50320_50360","50640_50680","50960_51000","51000_51040","51320_51360","51640_51680","51960_52000"]
M=[np.memmap(f"{HERE}/downloads/data/steps_{x}.bin",dtype="<u2",mode="r").reshape(-1,2049) for x in P]
C=np.memmap(f"{HERE}/downloads/data/steps_52000_52040.bin",dtype="<u2",mode="r").reshape(-1,2049)
Z=np.load(f"{HERE}/runs/match_{n}.npz"); p=load(size,50000,dev); names=list(p); [p[k].requires_grad_(True) for k in names]
lr0={"160m":6e-4,"70m":1e-3}[size]; lr=.1*lr0+.45*lr0*(1+math.cos(math.pi*(50500-1430)/(143000-1430)))
def grad(x,keep=None,mean=False):
    l=tokloss(p,size,torch.tensor(x[None].astype(np.int64)).to(dev),keep=keep); g=torch.autograd.grad(l.mean() if mean else l.sum(),[p[k] for k in names]); return g
m1=[torch.zeros_like(p[k]) for k in names]; m2=[torch.zeros_like(p[k]) for k in names]; K=96
for i in range(K):
    f,r,c=R.integers(8),R.integers(40960),R.integers(0,2049-257)
    for a,b,g in zip(m1,m2,grad(np.array(M[f][r,c:c+257]))): g=g/256; a+=g/K; b+=g*g/K        # gradient of the mean token loss of one piece
D=[1/((a*a+(b-a*a).clamp(min=0)/(1024*8)).sqrt()+1e-8) for a,b in zip(m1,m2)]             # a batch holds 1024 x 8 pieces of 256 tokens
q2=np.nonzero(np.bincount(Z["q"])>=2)[0]; pick=R.choice(q2,min(NQ,len(q2)),False); pr=[];ra=[];wq=[]
for q in pick:
    r,c=Z["where"][q]; gq=grad(np.array(C[r,c-32:c+n]),keep=n-1,mean=True); tgt=np.array(C[r,c:c+n]); sq=[g*d for g,d in zip(gq,D)]
    for d in Z["d"][Z["q"]==q]:
        s=np.array(M[d//40960][d%40960]); pos=np.nonzero((np.lib.stride_tricks.sliding_window_view(s,n)==tgt).all(1))[0][0]
        a=min(max(0,pos-128),2049-257); gd=grad(s[a:a+257]); wq.append(q)
        pr.append(lr*sum((x*y).sum() for x,y in zip(sq,gd)).item()/(1024*2048)); ra.append(sum((x*y).sum() for x,y in zip(gq,gd)).item())
pr,ra,wq=map(np.array,(pr,ra,wq)); u,inv=np.unique(wq,return_inverse=True); cn=np.bincount(inv)
def w(v): mu=np.bincount(inv,v)/cn; return math.sqrt(((v-mu[inv])**2).sum()/(len(v)-len(u)))
print(f"{size} n={n}: {len(u)} queries, {len(pr)} pairs, {(time.time()-t0)/len(pr):.2f}s per pair, lr {lr:.2e}")
print(f"  predicted fall per sequence (nats/token): mean {pr.mean():+.5f}, median {np.median(pr):+.5f}, share positive {(pr>0).mean():.2f}, overall sd {pr.std():.5f}, within-query sd {w(pr):.5f}")
print(f"  within-query sd / mean: Adam-scaled {w(pr)/pr.mean():.2f}, plain gradient dot {w(ra)/ra.mean():.2f}")
np.savez(f"{HERE}/runs/scores_{size}_{n}.npz",q=wq,adam=pr,dot=ra)
