"""Seconds per gradient of one 257-token passage, pythia-160m, on the device named in DEV. Timing only; pilot tokens."""
import os,time,numpy as np,torch
from neox import *
dev=os.environ.get("DEV","mps"); H=os.path.dirname(os.path.abspath(__file__)); p=load("160m",50000,dev); ks=list(p); [p[k].requires_grad_(True) for k in ks]
M=np.memmap(f"{H}/downloads/data/steps_50960_51000.bin",dtype="<u2",mode="r").reshape(-1,2049); d=[torch.ones_like(p[k]) for k in ks]
for i in range(45):
    if i==5: t=time.time()
    g=torch.autograd.grad(tokloss(p,"160m",torch.tensor(np.array(M[i:i+1,:257]).astype(np.int64)).to(dev)).sum(),[p[k] for k in ks])
    r=torch.stack([torch.stack([(x*y).sum(),(x*y*y).sum()]) for x,y in zip(g,d)]).sum(0).tolist()
print(dev,f"{(time.time()-t)/40:.3f} s per passage")
