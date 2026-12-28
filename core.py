"""Shared parts of the test: matching, losses, scores, statistics. Used unchanged by the pilot dry run and the main test."""
import os, math, numpy as np, torch
from neox import load, hidden, tokloss
import torch.nn.functional as F
HERE = os.path.dirname(os.path.abspath(__file__)); N = 8; CTX = 32; SIDE = 40; S = SIDE * 1024
MUL = np.uint64(0x9E3779B97F4A7C15); MASK = np.uint64((1 << 28) - 1)

def steps(a, b):
    m = np.memmap(f"{HERE}/downloads/data/steps_{a}_{b}.bin", dtype="<u2", mode="r").reshape(-1, 2049); assert len(m) == (b - a) * 1024, "short file"; return m
def parts(c1): return steps(c1 - SIDE, c1), steps(c1, c1 + SIDE), steps(c1 + SIDE, c1 + 2 * SIDE)   # early, late, queries

def ngram_hash(a):
    w = a.shape[1] - N + 1; h = np.zeros((a.shape[0], w), np.uint64)
    for k in range(N): h = (h ^ (a[:, k:k + w].astype(np.uint64) + np.uint64(1))) * MUL; h ^= h >> np.uint64(29)
    return h

def match(c1, seed):
    """Queries: 8-token strings at 64 random places per query sequence, found in 2 to 8 pool sequences (early and late counted together).
    One query per query sequence, every pool sequence used once. Pool index d: 0..S-1 early, S..2S-1 late. The choice never reads that split."""
    E, L, C = parts(c1); rng = np.random.default_rng(seed); hs = []; at = []
    for b in range(0, len(C), 2048):
        a = np.array(C[b:b + 2048]); h = ngram_hash(a); r = np.repeat(np.arange(len(a)), 64); c = rng.integers(CTX + 1, 2049 - N - 1, len(r))
        g = np.stack([a[r, c + k] for k in range(N)], 1); s = np.sort(g, 1)
        ok = ((s[:, 1:] != s[:, :-1]).sum(1) + 1 >= 6) & (g != 0).all(1); hs.append(h[r, c][ok]); at.append(np.stack([r + b, c], 1)[ok])
    hs = np.concatenate(hs); at = np.concatenate(at); hs, i = np.unique(hs, return_index=True); at = at[i]
    T = np.zeros(1 << 28, bool); T[(hs & MASK).astype(np.int64)] = True; q = []; d = []
    for side, M in enumerate((E, L)):
        for b in range(0, S, 1024):
            h = ngram_hash(np.array(M[b:b + 1024])); r, c = np.nonzero(T[(h & MASK).astype(np.int64)]); v = h[r, c]
            j = np.minimum(np.searchsorted(hs, v), len(hs) - 1); ok = hs[j] == v; q.append(j[ok]); d.append(r[ok] + b + side * S)
    k = np.unique(np.concatenate(q).astype(np.int64) * 100000 + np.concatenate(d)); q, d = k // 100000, k % 100000
    cnt = np.bincount(q, minlength=len(hs)); st = np.r_[0, np.cumsum(cnt)]; cand = np.nonzero((cnt >= 2) & (cnt <= 8))[0]
    allseq = np.unique(d[(cnt[q] >= 2) & (cnt[q] <= 8)]); used = np.zeros(2 * S, bool); usedC = np.zeros(len(C), bool); Q = []; Dq = []; Dd = []
    for a in rng.permutation(cand):
        if usedC[at[a, 0]]: continue
        e = d[st[a]:st[a + 1]]; e = e[~used[e]]
        if len(e) >= 2: used[e] = True; usedC[at[a, 0]] = True; Dq += [len(Q)] * len(e); Dd += list(e); Q.append(at[a])
    return dict(where=np.array(Q), q=np.array(Dq), d=np.array(Dd), gate=np.array([(allseq < S).sum(), len(allseq)]))

def texts(c1, m):
    """Query texts (32 tokens of context + the string) and, per pair, the 257 tokens around the best match and its extra shared length to the left (0-32)."""
    E, L, C = parts(c1); X = np.stack([C[r, c - CTX:c + N] for r, c in m["where"]]).astype(np.int64); Pn = np.zeros((len(m["d"]), 257), np.int64); ext = np.zeros(len(m["d"]))
    for i, (q, d) in enumerate(zip(m["q"], m["d"])):
        s = np.array((E if d < S else L)[d % S]).astype(np.int64); g = X[q]; best = (-1, 0)
        for p in np.nonzero((np.lib.stride_tricks.sliding_window_view(s, N) == g[CTX:]).all(1))[0]:
            e = 0
            while e < CTX and p - e - 1 >= 0 and s[p - e - 1] == g[CTX - 1 - e]: e += 1
            if e > best[0]: best = (e, p)
        assert best[0] >= 0, "hash collision"
        a = min(max(0, best[1] - 128), 2049 - 257); Pn[i] = s[a:a + 257]; ext[i] = best[0]
    return X, Pn, ext

def bm25(X, Pn, q, C, seed, k1=1.5):
    """Passages all have 257 tokens, so there is no length term. Document frequencies from 8,192 random pieces of the query steps."""
    rng = np.random.default_rng(seed); r = rng.integers(0, len(C), 8192); c = rng.integers(0, 2049 - 257, 8192); df = np.zeros(65536)
    for i, j in zip(r, c): df[np.unique(C[i, j:j + 257])] += 1
    idf = np.log(1 + (8192 - df + .5) / (df + .5)); out = np.zeros(len(q))
    for i in range(len(q)):
        t = np.unique(X[q[i]]); tf = (Pn[i][None] == t[:, None]).sum(1); out[i] = (idf[t] * tf * (k1 + 1) / (tf + k1)).sum()
    return out

def losses(X, step, dev):
    p = load("160m", step, dev)
    with torch.no_grad(): return torch.cat([tokloss(p, "160m", torch.tensor(X[b:b + 256]).to(dev), keep=N - 1).mean(1).cpu() for b in range(0, len(X), 256)]).numpy().astype(float)

DAMP = (0.1, 1.0)      # the pilot first tried 0, 0.001, 0.01, 0.1, 1 (runs/damping_all5_51000.log)
class Grad:
    """Gradient scores at c0. Positive = predicts a fall in the query's loss.
    dot: g_q . g_d.  adam_f: predicted fall in nats, lr * g_q . (g_d / (1024*2048)) / sqrt(v + f * mean(v)), v = second moment of a batch gradient
    = squared mean + var/8192 (a batch holds 8,192 pieces of 256 tokens), both from K = 768 random 257-token pieces of the query steps; the squared
    sample mean is corrected for its own sampling noise var/K and cut off at 0. mean(v) is over all weights. own: minus the passage's own loss. rep: cosine of
    mean final hidden states."""
    def __init__(s, step, C, dev, seed, damp=DAMP):
        s.dev = dev; s.p = load("160m", step, dev); s.k = list(s.p); [s.p[k].requires_grad_(True) for k in s.k]; s.damp = damp
        t = (step + 960 - 1430) / (143000 - 1430); s.lr = 6e-5 + .5 * (6e-4 - 6e-5) * (1 + math.cos(math.pi * t)); rng = np.random.default_rng(seed)
        m1 = [torch.zeros_like(s.p[k]) for k in s.k]; m2 = [torch.zeros_like(s.p[k]) for k in s.k]; K = 768
        for _ in range(K):
            r, c = rng.integers(len(C)), rng.integers(0, 2049 - 257)
            for a, b, g in zip(m1, m2, s.grad(np.array(C[r, c:c + 257]).astype(np.int64))[0]): g = g / 256; a += g / K; b += g * g / K
        var = [(b - a * a).clamp(min=0) * K / (K - 1) for a, b in zip(m1, m2)]; v = [(a * a - x / K).clamp(min=0) + x / 8192 for a, x in zip(m1, var)]; s.vbar = (sum(x.sum() for x in v) / sum(x.numel() for x in v)).item()
        s.v = v      # scales are formed per query to save memory
    def grad(s, x, keep=None, mean=False):
        x = torch.tensor(x[None]).to(s.dev); h = hidden(s.p, "160m", x[:, :-1]); y = x[:, 1:]; hh = h
        if keep: hh = h[:, -keep:]; y = y[:, -keep:]
        l = F.cross_entropy(hh[0] @ s.p["embed_out.weight"].T, y[0], reduction="none"); L = l.mean() if mean else l.sum()
        return torch.autograd.grad(L, [s.p[k] for k in s.k]), l.detach().mean(), F.normalize(h.detach()[0].mean(0), dim=0)
    def query(s, x):
        s.g, _, s.h = s.grad(x, keep=N - 1, mean=True); s.w = [s.g] + [[a / ((x + f * s.vbar).sqrt() + 1e-8) for a, x in zip(s.g, s.v)] for f in s.damp]
    def doc(s, x):
        g, l, h = s.grad(x); t = [torch.stack([(a * b).sum() for a, b in zip(w, g)]).sum() for w in s.w]
        o = torch.stack(t + [-l, (h * s.h).sum()]).tolist(); c = s.lr / (1024 * 2048); return [o[0]] + [c * z for z in o[1:-2]] + o[-2:]
    def names(s): return ["dot"] + [f"adam_{f:g}" for f in s.damp] + ["own_fit", "rep"]

# ---------- statistics ----------
def normal_scores(s, w):
    """Within each window: ranks over all pairs (ties get the average rank) turned into normal quantiles. Removes outliers, keeps order and ties."""
    from scipy.stats import rankdata, norm
    o = np.zeros(len(s))
    for x in np.unique(w): m = w == x; o[m] = norm.ppf((rankdata(s[m]) - .5) / m.sum())
    return o
def clean_loss(y, w):
    """Per window: clip at the 1st and 99th percentile, then subtract the mean. Uses no labels."""
    o = np.zeros(len(y))
    for x in np.unique(w): m = w == x; v = np.clip(y[m], *np.quantile(y[m], [.01, .99])); o[m] = v - v.mean()
    return o
def centre(s, g): n = np.bincount(g); return s - (np.bincount(g, s) / n)[g]

class Test2:
    """g = group of each pair (the query, or query x shared-length bin), q = query, Z = 1 if early. Labels are redrawn within g, number early fixed."""
    def __init__(t, g, q, Z, Y): t.g = np.unique(g, return_inverse=True)[1]; t.q = q; t.Z = Z.astype(float); t.Y = Y; t.k = np.bincount(t.g); t.m = np.bincount(t.g, t.Z)
    def std(t, s):
        c = centre(s, t.g); df = len(c) - len(t.k); r = math.sqrt((c * c).sum() / df); return c / r if r > 1e-12 else c * 0
    def b(t, s):
        """b = nats per token per one pooled within-group sd of the (rank-normalised) score, and each query's contribution to its error."""
        s = t.std(s); ss = np.bincount(t.g, s * s); v = np.where(t.k > 1, t.m * (t.k - t.m) / np.maximum(t.k * (t.k - 1), 1), 0) * ss; V = v.sum()
        if V == 0: return 0., np.zeros(len(t.Y)), 0.
        nq = len(t.Y); gq = np.zeros(len(t.k), int); gq[t.g] = t.q; A = np.bincount(t.q, s * t.Z, nq); vq = np.bincount(gq, v, nq)
        b = (A * t.Y).sum() / V; psi = (A * t.Y - b * vq) / V; return b, psi, math.sqrt((psi ** 2).sum())
    def p(t, scores, draws, seed):
        """One-sided permutation p for each score, all scores on the same redraws."""
        M = np.stack([t.std(s) for s in scores]) * t.Y[t.q]; obs = M @ t.Z; rng = np.random.default_rng(seed); hit = np.ones(len(M))
        rank = np.empty(len(t.g)); start = np.r_[0, np.cumsum(t.k)][:-1]; tol = 1e-12 * np.abs(M).sum(1)
        for _ in range(draws):
            o = np.argsort(t.g + rng.random(len(t.g)) * .999); rank[o] = np.arange(len(o)); Z = (rank - start[t.g]) < t.m[t.g]; hit += (M @ Z.astype(float)) >= obs - tol
        return hit / (draws + 1)
