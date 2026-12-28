"""The shuffle test against retraining, on a training run made here. Design and limits: README.md.

  python rt.py NAME prep [settings]     text only: pools, queries, pairs, text scores           (CPU)
  python rt.py NAME base                the run itself: scores at c0, then training; shuffle 0  (GPU)
  python rt.py NAME rerun W R0 R1       retrain window W with shuffles R0..R1-1                 (GPU)
  python rt.py NAME analyse [DRAWS]     shuffle test on every run, and the retraining figures   (CPU)

Reads the parent idea's frozen neox.py and core.py and its downloaded data; changes none of them. Output: runs/NAME/.
"""
import sys, os, json, math, time, argparse, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); IDEA = os.path.dirname(HERE); sys.path.insert(0, IDEA)
import torch, torch.nn.functional as F
from neox import load, hidden, tokloss
from core import steps, ngram_hash, normal_scores, clean_loss, Test2, N, CTX, MASK

B1, B2, EPS = 0.9, 0.999, 1e-8                      # Adam, no weight decay
GRAD_NAMES = ["dot", "adam", "out_layer", "out_str", "own_fit", "rep"]


def data_files(first):
    """Downloaded step ranges that start at or after `first`, so the starting checkpoint has not trained on them."""
    out = []
    for f in os.listdir(f"{IDEA}/downloads/data"):
        a, b = map(int, f[6:-4].split("_"))
        if a >= first: out.append((a, b))
    return sorted(out)


def chunks(M, rows, T):
    """Cut the chosen 2,049-token sequences into pieces of T+1 tokens (T predicted tokens each)."""
    a = np.array(M[np.sort(rows)])
    return np.concatenate([a[:, j * T:j * T + T + 1] for j in range(2048 // T)])


def perm(c, w, r):
    """Shuffle r of window w's pool. The first half is trained on before c1 ('early'); the second half would come after."""
    return np.random.default_rng([c["seed"], 1000 + w, r]).permutation(2 * c["k"] * c["batch"])


# ------------------------------------------------------------------ prep: text only, no model, no labels
def query_strings(C, rng, per=64):
    """8-token strings at `per` random places in each query sequence, as in the parent's core.match."""
    hs, at = [], []
    for b in range(0, len(C), 2048):
        a = np.array(C[b:b + 2048]); h = ngram_hash(a)
        r = np.repeat(np.arange(len(a)), per); c = rng.integers(CTX + 1, 2049 - N - 1, len(r))
        g = np.stack([a[r, c + k] for k in range(N)], 1); s = np.sort(g, 1)
        ok = ((s[:, 1:] != s[:, :-1]).sum(1) + 1 >= 6) & (g != 0).all(1)
        hs.append(h[r, c][ok]); at.append(np.stack([r + b, c], 1)[ok])
    hs, i = np.unique(np.concatenate(hs), return_index=True)
    return hs, np.concatenate(at)[i]


def find(hs, P):
    """Every (query string, piece) pair where the piece contains the string (by hash; checked token by token later)."""
    T = np.zeros(1 << 28, bool); T[(hs & MASK).astype(np.int64)] = True; q, d = [], []
    for b in range(0, len(P), 4096):
        h = ngram_hash(P[b:b + 4096]); r, c = np.nonzero(T[(h & MASK).astype(np.int64)]); v = h[r, c]
        j = np.minimum(np.searchsorted(hs, v), len(hs) - 1); ok = hs[j] == v
        q.append(j[ok]); d.append(r[ok] + b)
    k = np.unique(np.concatenate(q).astype(np.int64) * 10**7 + np.concatenate(d))
    return k // 10**7, k % 10**7


def choose(q, d, at, nstr, rng, budget=None):
    """Queries in random order: 2 to 8 pieces contain the string (counted over all pieces given), one query per query
    sequence, each piece serves one query. Returns [(string index, its pieces)]."""
    cnt = np.bincount(q, minlength=nstr); o = np.argsort(q, kind="stable"); d = d[o]; st = np.r_[0, np.cumsum(cnt)]
    used, used_seq, out, n = set(), set(), [], 0
    for a in rng.permutation(np.nonzero((cnt >= 2) & (cnt <= 8))[0]):
        if at[a, 0] in used_seq: continue
        e = [int(x) for x in d[st[a]:st[a + 1]] if int(x) not in used]
        if len(e) < 2 or (budget is not None and n + len(e) > budget): continue
        used.update(e); used_seq.add(at[a, 0]); out.append((int(a), e)); n += len(e)
    return out


def bm25(X, pool, q, d, rng, k1=1.5):
    """All pieces have one length, so there is no length term. Document frequencies from up to 4,096 pool pieces."""
    samp = pool[rng.choice(len(pool), min(len(pool), 4096), replace=False)]; df = np.zeros(65536)
    for row in samp: df[np.unique(row)] += 1
    idf = np.log(1 + (len(samp) - df + .5) / (df + .5)); out = np.zeros(len(q))
    for i in range(len(q)):
        t = np.unique(X[q[i]]); tf = (pool[d[i]][None] == t[:, None]).sum(1); out[i] = (idf[t] * tf * (k1 + 1) / (tf + k1)).sum()
    return out


def prep(c, O):
    F_ = data_files(c["step"]); W, T, npool = c["windows"], c["tokens"], 2 * c["k"] * c["batch"]
    assert 3 * W + 1 <= len(F_), f"{W} windows need {3 * W + 1} data files, {len(F_)} are on disk"
    assert 2048 % T == 0 and c["burn"] >= 1
    rng = np.random.default_rng([c["seed"], 0])
    np.save(f"{O}/burn.npy", chunks(steps(*F_[-1]), rng.choice(40960, -(-c["burn"] * c["batch"] * T // 2048), False), T)[:c["burn"] * c["batch"]])
    for w in range(W):
        rng = np.random.default_rng([c["seed"], 1 + w]); Mp, C, Mg = (steps(*F_[3 * w + i]) for i in range(3))
        P = chunks(Mp, rng.choice(40960, c["cand"], False), T)            # candidate pieces for the pool
        hs, at = query_strings(C, rng); q, d = find(hs, P)
        if c["enrich"] > 0:      # put whole groups of related pieces in the pool, then fill with pieces holding no candidate string
            grp = choose(q, d, at, len(hs), rng, budget=int(c["enrich"] * npool)); rel = np.array(sorted({x for _, e in grp for x in e}))
            rest = np.setdiff1d(np.arange(len(P)), d); ids = np.concatenate([rel, rng.choice(rest, npool - len(rel), False)])
        else:
            ids = rng.choice(len(P), npool, False)
        ids = rng.permutation(ids); pool = P[ids]; new = np.full(len(P), -1); new[ids] = np.arange(npool)
        keep = new[d] >= 0; sel = choose(q[keep], new[d[keep]], at, len(hs), rng)        # final choice, on the pool as it is
        X = np.stack([C[at[a, 0], at[a, 1] - CTX:at[a, 1] + N] for a, _ in sel]).astype(np.int64)
        Q, D, ext, pos = [], [], [], []
        for i, (_, e) in enumerate(sel):
            for x in e:              # longest shared text to the left of the string, and where the string sits in the piece
                s = pool[x].astype(np.int64); best = (-1, 0)
                for p_ in np.nonzero((np.lib.stride_tricks.sliding_window_view(s, N) == X[i, CTX:]).all(1))[0]:
                    n = 0
                    while n < CTX and p_ - n - 1 >= 0 and s[p_ - n - 1] == X[i, CTX - 1 - n]: n += 1
                    if n > best[0]: best = (n, p_)
                if best[0] >= 0: Q.append(i); D.append(x); ext.append(best[0]); pos.append(best[1])    # a hash collision is dropped
        Q, D = np.array(Q), np.array(D); ok = np.bincount(Q, minlength=len(X))[Q] >= 2
        Q, D, ext, pos = Q[ok], D[ok], np.array(ext)[ok], np.array(pos)[ok]; u, Q = np.unique(Q, return_inverse=True); X = X[u]
        np.savez(f"{O}/prep_{w}.npz", pool=pool, X=X, q=Q, d=D, ext=ext, pos=pos, bm25=bm25(X, pool, Q, D, rng))
        np.save(f"{O}/gap_{w}.npy", chunks(Mg, rng.choice(40960, -(-c["gap"] * c["batch"] * T // 2048), False), T)[:c["gap"] * c["batch"]])
        print(f"window {w}: pool {npool} pieces, {len(X)} queries, {len(Q)} pairs ({len(Q) / npool:.0%} of the pool)", flush=True)


# ------------------------------------------------------------------ the model and its optimizer
class Run:
    def __init__(s, c, dev, state=None):
        s.c, s.dev, s.size = c, dev, c["size"]
        if state is None:
            s.p = load(s.size, c["step"], dev); s.m = {k: torch.zeros_like(v) for k, v in s.p.items()}
            s.v = {k: torch.zeros_like(v) for k, v in s.p.items()}; s.t = 0
        else:
            s.p, s.m, s.v = ({k: v.to(dev).clone() for k, v in state[n].items()} for n in "pmv"); s.t = state["t"]
        s.keys = list(s.p); [s.p[k].requires_grad_(True) for k in s.keys]

    def state(s):
        return dict(p={k: v.detach().cpu() for k, v in s.p.items()}, m={k: v.cpu() for k, v in s.m.items()}, v={k: v.cpu() for k, v in s.v.items()}, t=s.t)

    def lr(s): return s.c["lr"] * min(1., (s.t + 1) / s.c["burn"])        # linear warm-up over the burn-in, then constant

    def step(s, x):
        """One Adam step on a batch of pieces; the loss is the mean over all predicted tokens. Logits are made in blocks to save memory."""
        x = torch.tensor(x.astype(np.int64), device=s.dev); lr = s.lr()
        for k in s.keys: s.p[k].grad = None
        h = hidden(s.p, s.size, x[:, :-1]); y = x[:, 1:].reshape(-1); hd = h.detach().reshape(len(y), -1).requires_grad_(True)
        W = s.p["embed_out.weight"]; tot = 0.
        for i in range(0, len(y), 4096):
            l = F.cross_entropy(hd[i:i + 4096] @ W.T, y[i:i + 4096], reduction="sum") / len(y); l.backward(); tot += l.item()
        h.backward(hd.grad.view_as(h)); s.t += 1
        with torch.no_grad():
            for k in s.keys:
                g = s.p[k].grad; s.m[k].mul_(B1).add_(g, alpha=1 - B1); s.v[k].mul_(B2).addcmul_(g, g, value=1 - B2)
                s.p[k].addcdiv_(s.m[k], (s.v[k] / (1 - B2 ** s.t)).sqrt_().add_(EPS), value=-lr / (1 - B1 ** s.t))
        return tot

    def train(s, data):
        B = s.c["batch"]; assert len(data) % B == 0
        return [s.step(data[i:i + B]) for i in range(0, len(data), B)]

    def qloss(s, X):
        """Mean loss over the last 7 tokens of each query's string, after 32 tokens of context."""
        with torch.no_grad():
            return torch.cat([tokloss(s.p, s.size, torch.tensor(X[b:b + 256]).to(s.dev), keep=N - 1).mean(1).cpu() for b in range(0, len(X), 256)]).numpy().astype(float)


def score(run, z):
    """Scores of every pair at the present state (c0). Positive = predicts a fall in the query's loss. Columns as GRAD_NAMES:
    dot        g_q . g_d over all weights (g_d: summed loss of the whole piece; g_q: mean loss of the 7 query tokens)
    adam       predicted fall in nats from one step holding the piece: lr g_q . g_d / (B T) / (sqrt(v) + eps), v = the run's own Adam state
    out_layer  the output-matrix part of dot
    out_str    output-matrix gradients at the 7 aligned string positions only; needs no backward pass
    own_fit    minus the piece's own loss;   rep  cosine of mean final hidden states"""
    p, W = run.p, run.p["embed_out.weight"]; par = [p[k] for k in run.keys]; iW = run.keys.index("embed_out.weight")
    pre = [1 / ((run.v[k] / (1 - B2 ** run.t)).sqrt() + EPS) for k in run.keys]; cst = run.lr() / (run.c["batch"] * run.c["tokens"])

    def one(x, idx, s7, mean):       # idx: predicted positions in the loss; s7: positions that predict the string's last 7 tokens
        x = torch.tensor(x.astype(np.int64), device=run.dev); h = hidden(p, run.size, x[None, :-1])[0]; y = x[1:]
        lg = h @ W.T; l = F.cross_entropy(lg, y, reduction="none"); g = torch.autograd.grad(l[idx].mean() if mean else l[idx].sum(), par)
        with torch.no_grad():
            R = lg[s7].softmax(-1); R[torch.arange(len(s7)), y[s7]] -= 1
            return g, l.detach().mean(), F.normalize(h.detach().mean(0), dim=0), R, h.detach()[s7]

    out = np.zeros((len(z["q"]), len(GRAD_NAMES))); X, pool = z["X"], z["pool"]; last = np.arange(CTX, CTX + N - 1)
    for u in range(len(X)):
        gq, _, rq, Rq, Hq = one(X[u], last, last, True); aq = [a * b for a, b in zip(gq, pre)]
        for i in np.nonzero(z["q"] == u)[0]:
            a = int(z["pos"][i]); gd, ld, rd, Rd, Hd = one(pool[z["d"][i]], slice(None), np.arange(a, a + N - 1), False)
            dots = torch.stack([(x * y).sum() for x, y in zip(gq, gd)])
            out[i] = [dots.sum().item(), cst * sum((x * y).sum() for x, y in zip(aq, gd)).item(), dots[iW].item(),
                      ((Hq * Hd).sum(1) * (Rq * Rd).sum(1)).sum().item() / (N - 1), -ld.item(), (rq * rd).sum().item()]
    assert np.isfinite(out).all()
    return out


def pool_steps(run, c, z, w, r):
    """Train on the early half of shuffle r, then read the query losses at c1."""
    run.train(z["pool"][perm(c, w, r)[:c["k"] * c["batch"]]]); return run.qloss(z["X"])


def base(c, O, dev):
    W = c["windows"]; t0 = time.time(); done = [w for w in range(W) if os.path.exists(f"{O}/end_{w}.pt")]
    if done: w0 = max(done) + 1; run = Run(c, dev, torch.load(f"{O}/end_{w0 - 1}.pt", weights_only=True)); print("resumed after window", w0 - 1)
    else:
        w0 = 0; run = Run(c, dev); l = run.train(np.load(f"{O}/burn.npy"))
        print(f"burn-in: loss {l[0]:.3f} -> {l[-1]:.3f}; {(time.time() - t0) / len(l):.2f} s per step", flush=True)
    for w in range(w0, W):
        z = np.load(f"{O}/prep_{w}.npz"); L0 = run.qloss(z["X"]); t1 = time.time()
        np.save(f"{O}/scores_{w}.npy", score(run, z)); t2 = time.time()                         # c0: before any pool piece is trained on
        l = run.train(np.load(f"{O}/gap_{w}.npy")) if c["gap"] else [float("nan")]; LS = run.qloss(z["X"])
        torch.save(run.state(), f"{O}/start_{w}.pt")                                         # every retraining of this window starts here
        np.save(f"{O}/Y_{w}_0.npy", pool_steps(run, c, z, w, 0)); np.save(f"{O}/loss_{w}.npy", np.stack([L0, LS]))
        torch.save(run.state(), f"{O}/end_{w}.pt")
        if w and os.path.exists(f"{O}/end_{w - 1}.pt"): os.remove(f"{O}/end_{w - 1}.pt")
        print(f"window {w}: {len(z['q'])} pairs scored in {t2 - t1:.0f}s; gap loss {l[0]:.3f} -> {l[-1]:.3f}; step {run.t}; {time.time() - t0:.0f}s", flush=True)


def rerun(c, O, dev, w, r0, r1):
    z = np.load(f"{O}/prep_{w}.npz"); st = torch.load(f"{O}/start_{w}.pt", weights_only=True); t0 = time.time()
    for r in range(r0, r1):
        f = f"{O}/Y_{w}_{r}.npy"
        if r and os.path.exists(f): continue
        y = pool_steps(Run(c, dev, st), c, z, w, r)
        if r == 0:        # the same shuffle as the base run: says how far two runs of identical inputs drift apart on this device
            d = np.abs(y - np.load(f)); print(f"window {w} repeat of shuffle 0: largest gap {d.max():.2e} nats, mean {d.mean():.2e}", flush=True)
        else: np.save(f, y); print(f"window {w} shuffle {r}: {time.time() - t0:.0f}s", flush=True)


# ------------------------------------------------------------------ analysis
def pooled(A, V, M, Y):
    """Retraining estimate of b from several shuffles (arrays: runs x queries), number early held fixed: the loss fall is
    centred within each (query, number early) cell, so the query's own level and the count drop out. A cell seen once has no weight.
    Returns b, its error (by query), and the scale-free version (correlation within cells)."""
    num = np.zeros(A.shape[1]); den = num.copy(); sa = num.copy(); sy = num.copy()
    for mv in np.unique(M):
        k = M == mv; n = k.sum(0); ok = n >= 2; nn = np.maximum(n, 1)
        yc = (Y - (Y * k).sum(0) / nn) * k; ac = (A - (A * k).sum(0) / nn) * k
        num += np.where(ok, (A * yc).sum(0), 0); den += np.where(ok, (n - 1) / nn * (V * k).sum(0), 0)
        sa += np.where(ok, (ac * ac).sum(0), 0); sy += np.where(ok, (yc * yc).sum(0), 0)
    D = den.sum()
    if D == 0 or sa.sum() == 0: return float("nan"), float("nan"), float("nan")
    b = num.sum() / D; return b, math.sqrt((((num - b * den) / D) ** 2).sum()), num.sum() / math.sqrt(sa.sum() * sy.sum())


def lds(P, Y):
    """The usual check: per query, rank correlation over retrainings between the predicted total (sum of raw scores of the
    pieces trained on) and the measured fall; mean over queries and its error. Queries whose prediction never changes are left out."""
    from scipy.stats import rankdata
    a = rankdata(P, axis=0); b = rankdata(Y, axis=0); a -= a.mean(0); b -= b.mean(0); sa = (a * a).sum(0); sb = (b * b).sum(0); ok = (sa > 0) & (sb > 0)
    r = (a * b).sum(0)[ok] / np.sqrt(sa[ok] * sb[ok]); return r.mean(), r.std() / math.sqrt(len(r)), int(ok.sum())


REAL = ["shared_text", "bm25", "dot", "adam", "out_str"]      # the five real scores of tests T2 and T3 (PLAN.md)


def summary(tab, pnull):
    """The plan's tests T2 to T5, from the table. tab: score -> (b of the run, retrained b, z, spread / stated error, p of the run).
    pnull: p-values of the random scores and the placebo outcome, every shuffle."""
    from scipy.stats import spearmanr
    z = {n: tab[n][2] for n in REAL}; ratio = {n: tab[n][3] for n in REAL}; rho = spearmanr([v[0] for v in tab.values()], [v[1] for v in tab.values()])[0]
    wrong = [n for n, v in tab.items() if v[1] <= 0 and v[4] <= .01]; rate = float((pnull <= .05).mean()); yn = lambda x: "holds" if x else "FAILS"
    print(f"\nTests of PLAN.md on these windows (five real scores: {', '.join(REAL)})")
    print(f"T2 run against retraining, largest |z| {max(abs(x) for x in z.values()):.2f} ({max(z, key=lambda n: abs(z[n]))}); needs at most 3: {yn(all(abs(x) <= 3 for x in z.values()))}")
    print(f"T3 spread over shuffles / stated error: " + ", ".join(f"{n} {x:.2f}" for n, x in ratio.items()) + f"; needs 0.8 to 1.25: {yn(all(.8 <= x <= 1.25 for x in ratio.values()))}")
    print(f"T4 rank correlation of the {len(tab)} scores, run against retraining: {rho:+.2f}; needs at least 0.8, and no score with retrained b <= 0 passing at 0.01 (found: {wrong or 'none'}): {yn(rho >= .8 and not wrong)}")
    print(f"T5 random scores and placebo with p <= 0.05: {rate:.3f} of {pnull.size}; needs 0.04 to 0.06: {yn(.04 <= rate <= .06)}")


def analyse(c, O, draws):
    W, half = c["windows"], c["k"] * c["batch"]
    R = [r for r in range(10**6) if all(os.path.exists(f"{O}/Y_{w}_{r}.npy") for w in range(W))] if os.path.exists(f"{O}/Y_0_0.npy") else []
    R = R[:next((i for i, r in enumerate(R) if r != i), len(R))]; assert len(R) >= 3, "needs the base run and at least two retrainings of every window"
    q, w_, wq, Z, Y, Yp, raw, off = [], [], [], [], [], [], {n: [] for n in ["shared_text", "bm25"] + GRAD_NAMES}, 0
    for w in range(W):
        z = np.load(f"{O}/prep_{w}.npz"); L0, LS = np.load(f"{O}/loss_{w}.npy"); S = np.load(f"{O}/scores_{w}.npy"); nq = len(z["X"])
        q.append(z["q"] + off); off += nq; w_ += [w] * len(z["q"]); wq += [w] * nq; Yp.append(L0 - LS)
        Z.append(np.stack([np.argsort(perm(c, w, r))[z["d"]] < half for r in R])); Y.append(np.stack([L0 - np.load(f"{O}/Y_{w}_{r}.npy") for r in R]))
        for n, s in zip(raw, [z["ext"], z["bm25"]] + list(S.T)): raw[n].append(s)
    q = np.concatenate(q); w_ = np.array(w_); wq = np.array(wq); Z = np.concatenate(Z, 1); Y = np.concatenate(Y, 1); Yp = np.concatenate(Yp)
    raw = {n: np.concatenate(s).astype(float) for n, s in raw.items()}; rng = np.random.default_rng(c["seed"] + 7); nr, nq = len(R), len(wq)
    for i in range(20): raw[f"random_{i}"] = rng.random(len(q))
    names = list(raw); shown = [n for n in names if not n.startswith("random")]
    Yc = np.stack([clean_loss(y, wq) for y in Y]); k = np.bincount(q); M = np.stack([np.bincount(q, zz, nq) for zz in Z])
    T = [Test2(q, q, Z[i], Yc[i]) for i in range(nr)]; std = {n: T[0].std(normal_scores(raw[n], w_)) for n in names}    # same scale in every run
    b = np.zeros((len(names), nr)); se = b.copy(); pv = b.copy()
    for i in range(nr):
        pv[:, i] = T[i].p([std[n] for n in names], draws, 100 + i)
        for j, n in enumerate(names): b[j, i], _, se[j, i] = T[i].b(std[n])
    gain = sum(((M - M.mean(0)) * (Yc - Yc.mean(0))).sum(0)) / max(((M - M.mean(0)) ** 2).sum(), 1e-12)
    print(f"{len(q)} pairs, {nq} queries, {W} windows; shuffle 0 = the run itself, shuffles 1 to {nr - 1} = retrainings")
    print(f"sd of loss fall {Y[0].std():.3f}; one more related piece trained on is worth {gain:+.4f} nats/token (all shuffles, within query)")
    print("\nb in nats/token per within-query sd of the score. 'retrained': shuffles 1 and up together, count early held fixed."
          "\n'z' = (run - retrained) / combined error. 'sd' and 'err' compare the spread of b over all shuffles with the error the test states.\n")
    tab = {}
    print(f"{'score':12s} {'the run alone: b':>20s} {'p':>7s} {'retrained: b':>19s} {'z':>6s} {'sd':>7s} {'err':>7s} {'p<=.05':>7s} {'r fixed':>8s} {'usual check':>15s}")
    for j, n in enumerate(names):
        if n not in shown: continue
        ss = np.bincount(q, std[n] ** 2, nq); V = np.where(k > 1, M * (k - M) / np.maximum(k * (k - 1), 1), 0) * ss; A = np.stack([np.bincount(q, std[n] * zz, nq) for zz in Z])
        br, sr, _ = pooled(A[1:], V[1:], M[1:], Yc[1:]); _, _, rf = pooled(A, V, M, Yc); l, le, _ = lds(np.stack([np.bincount(q, raw[n] * zz, nq) for zz in Z]), Y)
        print(f"{n:12s} {b[j, 0]:+.4f} +- {se[j, 0]:.4f} {pv[j, 0]:7.4f} {br:+.4f} +- {sr:.4f} {(b[j, 0] - br) / math.hypot(se[j, 0], sr):+6.2f} {b[j].std(ddof=1):7.4f} {se[j].mean():7.4f} {(pv[j] <= .05).mean():7.2f} {rf:+8.3f} {l:+.3f} +- {le:.3f}")
        tab[n] = (b[j, 0], br, (b[j, 0] - br) / math.hypot(se[j, 0], sr), b[j].std(ddof=1) / se[j].mean(), pv[j, 0])
    l, le, n = lds(M.astype(float), Y)
    print(f"{'related only':12s} {'cannot pass: constant within a query':>48s} {'':>30s} {'':>8s} {l:+.3f} +- {le:.3f}")
    rj = [j for j, n in enumerate(names) if n not in shown]; Tp = [Test2(q, q, Z[i], clean_loss(Yp, wq)) for i in range(nr)]
    pp = np.array([t.p([std["shared_text"], std["adam"]], draws, 500 + i) for i, t in enumerate(Tp)])
    print(f"\nshould be 0.05: random scores with p <= 0.05: {(pv[rj] <= .05).mean():.3f} of {pv[rj].size}; placebo outcome (fall before the pool), shared_text and adam: {(pp <= .05).mean():.3f} of {pp.size}")
    summary(tab, np.concatenate([pv[rj].ravel(), pp.ravel()]))
    print(f"'usual check' is over {n} queries and {nr} shuffles, and counts as success that more related pieces help; 'r fixed' does not.")


if __name__ == "__main__":
    name, stage, rest = sys.argv[1], sys.argv[2], sys.argv[3:]; O = f"{HERE}/runs/{name}"; os.makedirs(O, exist_ok=True); dev = os.environ.get("DEV", "mps")
    if stage == "prep":
        a = argparse.ArgumentParser()
        for k, v in dict(size="70m", step=50000, batch=32, tokens=512, burn=100, gap=200, k=40, windows=2, enrich=0.0, cand=40960, lr=1e-4, seed=1).items(): a.add_argument("--" + k, type=type(v), default=v)
        c = vars(a.parse_args(rest)); assert not os.path.exists(f"{O}/cfg.json"), "this name is taken; settings are fixed once written"
        json.dump(c, open(f"{O}/cfg.json", "w")); print(c); prep(c, O)
    else:
        c = json.load(open(f"{O}/cfg.json"))
        if stage == "base": base(c, O, dev)
        elif stage == "rerun": rerun(c, O, dev, *map(int, rest))
        elif stage == "analyse": analyse(c, O, int(rest[0]) if rest else 2000)
        else: sys.exit(__doc__)
