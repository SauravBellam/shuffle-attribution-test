"""Queries needed for 80% power, one-sided 5%, by simulation. Usage: power.py slope sd [sd = private noise of a query's loss fall].
Model (ASSUMED): each query has k related pool sequences, each trained on in the window with chance 1/2; true effect on the query =
slope*(1+cv*e), e standard normal; score has within-query correlation rho with the true effect. Test 1: total score, all labels re-drawn.
Test 2: labels re-drawn within query, number trained held fixed. z grows as sqrt(queries), checked by a second run at the found size."""
import sys,numpy as np
from statistics import NormalDist
b,sd=float(sys.argv[1]),float(sys.argv[2]); R=np.random.default_rng(0); need=NormalDist().inv_cdf(.95)+NormalDist().inv_cdf(.8)
def z(N,k,cv,rho,test):
    e=R.normal(size=(N,k)); s=1+cv*(rho*e+np.sqrt(1-rho**2)*R.normal(size=(N,k))); Z=(R.random((N,k))<.5).astype(float)
    Y=(b*(1+cv*e)*Z).sum(1)+sd*R.normal(size=N); Y=Y-Y.mean()
    if test==1: return ((s*(Z-.5)).sum(1)*Y).sum()/np.sqrt((s**2).sum(1)/4@Y**2)
    m=Z.sum(1); c=s-s.mean(1,keepdims=True); v=m*(k-m)/(k*(k-1))*(c**2).sum(1)      # exact variance of sum c*Z when m of k labels are 1
    return ((c*Z).sum(1)*Y).sum()/np.sqrt(v@Y**2)
def size(k,cv,rho,test):
    N=20000; r=np.mean([z(N,k,cv,rho,test) for _ in range(max(60,int(4e7/(N*k))))]); return N*(need/r)**2 if r>0.15 else float("inf")
print(f"slope {b} nats per sequence, noise sd {sd}, ratio {b/sd:.4f}")
print("  k  cv  rho | test 1 queries | test 2 queries  (pairs)")
for k in (2,4,8):
    for cv,rho in ((1,1),(1,.5),(1,.2),(1,.1),(.5,.5)):
        a,c=size(k,cv,rho,1),size(k,cv,rho,2); print(f"  {k}  {cv:<3} {rho:<3} | {a:12.0f}   | {c:12.0f}   ({c*k:.0f})",flush=True)
N=int(min(size(4,1,1,2),60000)); print(f"check: at {N} queries (k=4, cv=1, rho=1) test 2 passes in {np.mean([z(N,4,1,1,2)>1.645 for _ in range(300)]):.2f} of runs; with rho=0, {np.mean([z(N,4,1,0,2)>1.645 for _ in range(300)]):.2f}")
