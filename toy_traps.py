"""Traps, simulated. Fact-counting model: P(y|x)=(c_xy+1)/(c_x+V). Each query has 8 related documents; the shuffle trains each in the window
with chance 1/2. Half of them state the fact x->y 1 to 5 times (they help); half only end in the word x (exact effect 0).
Outcome per query: fall in -log P(y|x), plus noise shared by all queries and private noise.
Test 1 re-draws all labels. Test 2 re-draws labels within a query with its number of trained documents held fixed.
Prints the share of 600 shuffles with one-sided p<=0.05 for each score."""
import numpy as np
R=np.random.default_rng(0); V=100; Q=60; K=8; REP=600; PERM=199
def run(scorer,effect=True,shared=0.05,noise=0.05):
    hit=np.zeros(2)
    for _ in range(REP):
        base=R.integers(5,40,Q); m=R.integers(1,6,(Q,K)); own=R.random((Q,K)); useful=R.random((Q,K))<0.5
        Z=(R.random((Q,K))<.5).astype(float); add=(m*useful*Z).sum(1) if effect else 0
        Y=np.log((base+add+1)/(base+add+V))-np.log((base+1)/(base+V))+shared*R.normal()+noise*R.normal(size=Q)
        d=(1/(base+1)-1/(base+V))[:,None]*m*useful; s=scorer(d,own,useful); Yc=Y-Y.mean(); f=lambda z:((s*(z-.5)).sum(-1)*Yc).sum(-1)
        t=f(Z); n1=f((R.random((PERM,Q,K))<.5)); n2=f(np.take_along_axis(np.broadcast_to(Z,(PERM,Q,K)),R.random((PERM,Q,K)).argsort(-1),-1))
        hit+=[(1+(n>=t-1e-12).sum())/(PERM+1)<=.05 for n in (n1,n2)]
    return hit/REP
S={"correct (exact first-order influence)":lambda d,o,u:d,"relevance only (shares the query word)":lambda d,o,u:np.ones_like(o),
   "relevance x own fit (useless ranking)":lambda d,o,u:o,"own fit on zero-effect documents only (useless)":lambda d,o,u:o*~u,"correct with the sign flipped":lambda d,o,u:-d}
print(f"{'score':52s} test 1   test 2")
for k,v in S.items(): a=run(v); print(f"{k:52s} {a[0]:.3f}    {a[1]:.3f}",flush=True)
a=run(S["correct (exact first-order influence)"],effect=False); print(f"{'correct score, but training has no effect at all':52s} {a[0]:.3f}    {a[1]:.3f}")
