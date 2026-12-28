"""Arithmetic for the proposed main test. Effect groups come from runs/overlap.log (n=8, last 40 steps); everything else is stated in statement.md."""
from statistics import NormalDist as N
import math
P=N().cdf; q=N().inv_cdf; sd=.196
for nm,g in (("window 1",[(1028,.0149),(1019,.0251),(239,.0584),(162,.0329)]),("window 2",[(1065,.0183),(1033,.0401),(273,.0652),(202,.0902)])):
    n=sum(a for a,_ in g); m=sum(a*b for a,b in g)/n; s=math.sqrt(sum(a*(b-m)**2 for a,b in g)/n); print(f"{nm}: mean effect {m:.4f}; spread of effect across match-length groups {s:.4f} (ratio {s/m:.2f}; includes estimation noise)")
free=18176/27024
for t,pairs in (("cheap scores, 4 windows",4*27024),("gradient scores, 24,000 pairs",24000)):
    ne=pairs*free; se=2*sd/math.sqrt(ne); print(f"{t}: {pairs} pairs, {ne:.0f} after centring, s.e. of b {se:.4f}")
    for al in (.05,.025,.01): print(f"   one-sided {al}: 80% power at b = {(q(1-al)+q(.8))*se:.4f}; power at b=0.0125 {P(.0125/se-q(1-al)):.2f}, at 0.005 {P(.005/se-q(1-al)):.2f}, at 0.0025 {P(.0025/se-q(1-al)):.2f}")
se=2*sd/math.sqrt(24000*free)
for h in (.0125,.022): print(f"useless gradient score (b=0) shown to be under half of a match-length score with b={h}: power {P(.5*h/(se*math.sqrt(1.25))-q(.975)):.2f} (independent errors assumed)")
print(f"hours: gradients {24000*.35/3600:.1f}; losses {4*3*8848*40/4000/3600:.2f}; GB: checkpoints {12*.375:.1f}, data {4*120*4.196352/1000:.2f}")
