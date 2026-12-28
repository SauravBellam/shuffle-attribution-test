"""False-pass rate of test 2 for a useless score when related documents do help, unevenly. True within-query permutation, 400 redraws, 2000 runs."""
import numpy as np
np.seterr(all="ignore"); R=np.random.default_rng(7)
for b,sd,k,N in ((.0274,.196,2,1500),(.0274,.196,4,800),(.06,.196,4,800)):
    h=0
    for _ in range(2000):
        s=R.normal(size=(N,k)); s-=s.mean(1,keepdims=True); Z=(R.random((N,k))<.5)*1.; Y=(b*(1+R.normal(size=(N,k)))*Z).sum(1)+sd*R.normal(size=N)+.05*R.normal(); Y-=Y.mean(); m=Z.sum(1).astype(int)
        t=((s*Z).sum(1)*Y).sum(); v=(m*(k-m)/(k*(k-1))*(s**2).sum(1)); h+=t/np.sqrt((v*Y**2).sum())>1.645
    print(f"slope {b}, sd {sd}, k={k}, {N} queries: useless score passes {h/2000:.4f}")
