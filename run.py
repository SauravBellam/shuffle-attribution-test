"""python run.py {pilot|main} {fetch|prep|loss|grad|analyse} [c1]    The main set refuses to start until statement.md is locked."""
import sys, os, time, hashlib, numpy as np
from statistics import NormalDist
from core import *
SET, STAGE = sys.argv[1:3]; ONE = [int(a) for a in sys.argv[3:]]
CFG = {"pilot": dict(c1=[51000, 52000], pairs=8000), "main": dict(c1=[12000, 16000, 20000, 24000, 28000, 34000, 40000, 45000, 56000, 60000, 66000, 72000, 76000, 80000, 86000, 92000], pairs=10**9)}[SET]
GRAD_SCORES = ["dot", "adam_1"]; DAMPS = DAMP if SET == "pilot" else (1.0,)        # the two gradient scores that count in P3; damping frozen from pilot step sizes only
OUT = f"{HERE}/runs/{SET}"; os.makedirs(OUT, exist_ok=True); W = ONE or CFG["c1"]; dev = os.environ.get("DEV", "mps"); t0 = time.time()
if SET == "main":
    lock = f"{HERE}/statement.lock"
    if not os.path.exists(lock) or open(lock).read().split()[0] != hashlib.sha256(open(f"{HERE}/statement.md", "rb").read()).hexdigest(): sys.exit("REFUSED: statement.md is not locked")
    for f in ("core.py", "run.py", "neox.py", "get_data.py", "manifest.txt"):
        if hashlib.sha256(open(f"{HERE}/{f}", "rb").read()).hexdigest() not in open(f"{HERE}/statement.md").read(): sys.exit(f"REFUSED: {f} is not the version named in statement.md")

if STAGE == "fetch":
    import subprocess
    sha = lambda f: hashlib.sha256(open(f, "rb").read()).hexdigest(); MAN = {int(a): (int(n), h) for a, n, h in map(str.split, open(f"{HERE}/manifest.txt"))}      # step: size, SHA-256 from the public listing
    for c1 in W:
        subprocess.run([sys.executable, f"{HERE}/get_data.py"] + [f"{c1 + a}-{c1 + a + SIDE}" for a in (-SIDE, 0, SIDE)], check=True); parts(c1)
        for s in (c1 - 2000, c1 - 1000, c1):
            f = f"{HERE}/downloads/ck/160m_{s}.bin"; good = lambda g: (os.path.getsize(g), sha(g)) == MAN[s]
            if not (os.path.exists(f) and good(f)):         # a wrong file is fetched again, and only a right one gets the final name
                subprocess.run(["curl", "-sSfL", "--retry", "3", "-o", f + ".part", f"https://huggingface.co/EleutherAI/pythia-160m-deduped/resolve/step{s}/pytorch_model.bin"], check=True)
                if not good(f + ".part"): sys.exit(f"REFUSED: step {s} does not match manifest.txt")
                os.replace(f + ".part", f)
            print(s, "matches the manifest", flush=True)
elif STAGE == "prep":
    for c1 in W:
        m = match(c1, c1); X, Pn, ext = texts(c1, m); C = parts(c1)[2]
        np.savez(f"{OUT}/prep_{c1}.npz", X=X, P=Pn, ext=ext, bm25=bm25(X, Pn, m["q"], C, c1), **m)
        print(c1, len(X), "queries", len(ext), "pairs; gate", m["gate"], f"{time.time()-t0:.0f}s", flush=True)
elif STAGE == "loss":
    for c1 in W:
        z = np.load(f"{OUT}/prep_{c1}.npz"); np.save(f"{OUT}/loss_{c1}.npy", np.stack([losses(z["X"], s, dev) for s in (c1 - 2000, c1 - 1000, c1)])); print(c1, "losses", f"{time.time()-t0:.0f}s", flush=True)
elif STAGE == "grad":
    for c1 in W:
        z = np.load(f"{OUT}/prep_{c1}.npz"); X, Pn, q = z["X"], z["P"], z["q"]; f = f"{OUT}/grad_{c1}.npy"; G = Grad(c1 - 1000, parts(c1)[2], dev, c1, DAMPS); names = G.names()
        a = np.load(f) if os.path.exists(f) else np.full((len(q), len(names)), np.nan); n = 0      # resumes from the saved rows; q is sorted
        for u in range(q.max() + 1):
            i = np.nonzero(q == u)[0]
            if i[0] >= CFG["pairs"]: break   # the main set has no cap: every pair is scored
            if np.isfinite(a[i]).all(): continue
            G.query(X[u])
            for j in i: a[j] = G.doc(Pn[j])
            n += len(i)
            if u % 300 == 0: np.save(f + ".tmp.npy", a); os.replace(f + ".tmp.npy", f); print(c1, u, n, f"{time.time()-t0:.0f}s", flush=True)
        np.save(f + ".tmp.npy", a); os.replace(f + ".tmp.npy", f); print(c1, "done", n, "pairs", f"{time.time()-t0:.0f}s; mean(v) {G.vbar:.2e}, lr {G.lr:.2e}", flush=True)
elif STAGE == "analyse":
    q_ = NormalDist().inv_cdf; names = ["dot"] + [f"adam_{f:g}" for f in DAMPS] + ["own_fit", "rep"]
    Zs = {c: np.load(f"{OUT}/prep_{c}.npz") for c in CFG["c1"]}; gate = True
    for c, z in Zs.items():
        e, n = z["gate"]; zz = (e - n / 2) / (n / 4 * (2 * S - n) / (2 * S - 1)) ** .5; gate &= abs(zz) <= 3; print(f"gate {c}: {e} of {n} matched sequences early, z={zz:+.2f}")
    off = 0; q = []; w = []; Z = []; ext = []; bm = []; gr = []; Y = []; Yp = []; wq = []
    for c, z in Zs.items():
        l = np.load(f"{OUT}/loss_{c}.npy"); q.append(z["q"] + off); off += len(z["X"]); w += [c] * len(z["q"]); wq += [c] * len(z["X"]); Z.append(z["d"] < S); ext.append(z["ext"]); bm.append(z["bm25"]); gr.append(np.load(f"{OUT}/grad_{c}.npy")); Yp.append(l[0] - l[1]); Y.append(l[1] - l[2])
    q, Z, ext, bm, gr, Y, Yp = map(np.concatenate, (q, Z, ext, bm, gr, Y, Yp)); w = np.array(w); wq = np.array(wq); have = np.isfinite(gr).all(1)
    if SET == "main" and not have.all(): sys.exit(f"REFUSED: {(~have).sum()} pairs have no gradient scores yet")
    assert np.isfinite(Y).all() and np.isfinite(Yp).all()
    print(f"sd of loss fall {Y.std():.3f}, clipped {clean_loss(Y, wq).std():.3f}; {len(q)} pairs, {have.sum()} with gradient scores")
    rng = np.random.default_rng(12345); k = np.bincount(q); swap = np.zeros(len(q)); first = np.r_[0, np.cumsum(k)][:-1]     # swapped: the BM25 list of another query of the same size
    for c in CFG["c1"]:
        for kk in np.unique(k):
            u = rng.permutation(np.nonzero((k == kk) & (wq == c))[0]); v = np.roll(u, 1)
            for a, b in zip(u, v): swap[first[a]:first[a] + kk] = rng.permutation(bm[first[b]:first[b] + kk])
    def make(sel, y, g=None):                     # one Test2 on the selected pairs; losses cleaned on the queries used
        uq, qi = np.unique(q[sel], return_inverse=True); return Test2(qi if g is None else qi * 10 + g[sel], qi, Z[sel], clean_loss(y[uq], wq[uq]))
    ns = lambda s, sel: normal_scores(s[sel], w[sel]); al = np.ones(len(q), bool); T = make(al, Y); res = {}
    cheap = {"shared_text": ext, "bm25": bm, "useless: bm25 of another query": swap}; sc = [ns(s, al) for s in cheap.values()]
    pv = T.p(sc, 10000, 1); print("\nALL PAIRS (one-sided p from 10,000 redraws; b in nats/token per within-query sd)")
    for (n, _), s, p in zip(cheap.items(), sc, pv): b, _, e = T.b(s); res[n] = p; print(f"  {n:32s} b {b:+.4f} +- {e:.4f}  p={p:.4f}")
    Tp = make(al, Yp); b, _, e = Tp.b(sc[0]); res["placebo"] = Tp.p([sc[0]], 10000, 2)[0]; print(f"  {'shared_text on placebo outcome':32s} b {b:+.4f} +- {e:.4f}  p={res['placebo']:.4f}")
    R = [ns(rng.random(len(q)), al) for _ in range(200)]; rp = T.p(R, 2000, 3); print(f"  random scores with p<=0.05: {(rp <= .05).sum()} of 200")
    H = make(have, Y); hs = {n: ns(gr[:, i], have) for i, n in enumerate(names)}; hs |= {"shared_text": ns(ext, have), "bm25": ns(bm, have)}
    pv = dict(zip(hs, H.p(list(hs.values()), 10000, 4))); bt, pt, _ = H.b(hs["shared_text"]); z9 = q_(1 - .0125); clear = False
    print("\nPAIRS WITH GRADIENT SCORES. D = b minus half of b(shared text), paired by query; upper = 98.75% one-sided limit")
    for n, s in hs.items():
        b, ps, e = H.b(s); d = b - bt / 2; se = float(np.sqrt(((ps - pt / 2) ** 2).sum())); up = d + z9 * se; v = ""
        if n in GRAD_SCORES: good, weak = pv[n] <= .0125, up < 0; clear |= bool(good or weak); v = "  <- " + (" and ".join([x for x, y in (("PASSES test 2", good), ("WEAKER than half of shared text", weak)) if y]) or "no clear verdict")
        print(f"  {n:12s} b {b:+.4f} +- {e:.4f}  p={pv[n]:.4f}  D {d:+.4f} +- {se:.4f} upper {up:+.4f}{v}")
    print("\nREPORTED, NOT PART OF THE MARK. Shared-text length held fixed (labels redrawn within query x length bin 0, 1-7, 8-31, 32)")
    bins = np.digitize(ext, [1, 8, 32]); HF = make(have, Y, bins); rest = [n for n in hs if n != "shared_text"]; pf = HF.p([hs[n] for n in rest], 10000, 5)
    for n, p in zip(rest, pf): b, _, e = HF.b(hs[n]); print(f"  {n:12s} b {b:+.4f} +- {e:.4f}  p={p:.4f}")
    print("per window")
    for c in CFG["c1"]:
        sel = have & (w == c); Tw = make(sel, Y); print(f"  {c}: " + "; ".join(f"{n} {Tw.b(ns(s, sel))[0]:+.4f}+-{Tw.b(ns(s, sel))[2]:.4f}" for n, s in [("shared_text", ext), ("bm25", bm)] + [(n, gr[:, names.index(n)]) for n in GRAD_SCORES + ["rep", "own_fit"]]))
    P1 = res["shared_text"] <= .01; P2 = res["useless: bm25 of another query"] > .01 and res["placebo"] > .01 and (rp <= .05).sum() <= 18
    print(f"\ngate {gate}  P1 {P1}  P2 {P2}  P3 {clear}"); print("RESULT:", "INCONCLUSIVE (gate)" if not gate else "FAIL" if not (P1 and P2) else "PASS" if clear else "INCONCLUSIVE")
