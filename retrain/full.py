"""The shuffle test against retraining, at real scale: our own pretraining run of a Pythia model on Pythia's public data
order, with windows of it retrained under fresh shuffles. Plan: PLAN.md. Reuses rt.py (matching, analysis) and the parent's core.py.

  python full.py NAME init --size 160m --c1 12000,16000,20000,24000,28000     writes runs/NAME/cfg.json
  python full.py NAME fetch [H]          downloads the public token order for every step the run needs (H: also for horizon H)
  python full.py NAME prep               text only: queries, pairs, text scores for each window                      (CPU)
  python full.py NAME base               trains from step `start` to the last c1 in the public order; resumable     (GPU)
  python full.py NAME rerun W R0 R1 [H]  retrains window W under shuffles R0..R1-1; H > 0 also trains H more steps  (GPU)
  python full.py NAME analyse [H] [w=W,W]  shuffle test on every run against the retraining figures (H: at horizon H) (CPU)
  python full.py NAME cmp                our weights against the public checkpoint at each c1, where that file is on disk

A window with boundary c1: scores fixed at c0 = c1 - gap; pool = the sequences of steps c1-k .. c1+k-1; early = before c1.
Shuffle 0 is the public order itself. Shuffle r > 0 reorders the pool at random and retrains the k steps before c1.
"""
import sys, os, json, math, time, argparse, subprocess, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); IDEA = os.path.dirname(HERE); sys.path.insert(0, IDEA); sys.path.insert(0, HERE)
import torch, torch.nn.functional as F
import rt
from rt import query_strings, find, choose, GRAD_NAMES
from core import steps, N, CTX

# layers, width, heads, peak learning rate (Pythia paper, Table 1; 70M and 160M also read from the public config files)
SIZES = {"tiny": (2, 64, 4, 1e-3), "70m": (6, 512, 8, 1e-3), "160m": (12, 768, 12, 6e-4), "410m": (24, 1024, 16, 3e-4)}
VOCAB, B1, B2, EPS, TOTAL, WARM, PSG = 50304, 0.9, 0.95, 1e-8, 143000, 1430, 257


# ------------------------------------------------------------------ data: Pythia's public order
def rows(c, s0, s1):
    """The sequences of public steps s0 .. s1-1 (the first `batch` of each step's 1,024), in order."""
    out = []
    for s in range(s0, s1):
        a = s - s % 40; out.append(np.array(steps(a, a + 40)[(s - a) * 1024:(s - a) * 1024 + c["batch"]]))
    return np.concatenate(out)


def needed(c, H=0):
    """40-step files the run reads: training up to the last c1, each window's pool and queries, and H more steps after them."""
    k = c["k"]; S = set(range(c["start"], max(c["c1"])))
    for c1 in c["c1"]: S |= set(range(c1 - k, c1 + 2 * k + H))
    return sorted({s - s % 40 for s in S})


def perm(c, w, r):
    """Shuffle r of window w's pool; the first half is trained on before c1. Shuffle 0 is the public order."""
    n = 2 * c["k"] * c["batch"]
    return np.arange(n) if r == 0 else np.random.default_rng([c["seed"], c["c1"][w], r]).permutation(n)


# ------------------------------------------------------------------ model: GPT-NeoX as in neox.py, plus initialisation
def init_params(size, seed):
    """gpt-neox 'small_init' (std sqrt(2/(5 d))) for embeddings and the first linear of each block part, 'wang_init'
    (std 2/(layers sqrt(d))) for the linear that writes to the residual stream; biases 0, norms 1 and 0."""
    L, D, H, _ = SIZES[size]; g = torch.Generator().manual_seed(seed); small, wang = math.sqrt(2 / (5 * D)), 2 / L / math.sqrt(D)
    n = lambda a, b, std: torch.randn(a, b, generator=g) * std; p = {"gpt_neox.embed_in.weight": n(VOCAB, D, small)}
    for i in range(L):
        a = f"gpt_neox.layers.{i}."
        for ln in ("input_layernorm", "post_attention_layernorm"): p[a + ln + ".weight"] = torch.ones(D); p[a + ln + ".bias"] = torch.zeros(D)
        for name, o, i_, std in (("attention.query_key_value", 3 * D, D, small), ("attention.dense", D, D, wang),
                                 ("mlp.dense_h_to_4h", 4 * D, D, small), ("mlp.dense_4h_to_h", D, 4 * D, wang)):
            p[a + name + ".weight"] = n(o, i_, std); p[a + name + ".bias"] = torch.zeros(o)
    p["gpt_neox.final_layer_norm.weight"] = torch.ones(D); p["gpt_neox.final_layer_norm.bias"] = torch.zeros(D)
    p["embed_out.weight"] = n(VOCAB, D, small); return p


def hidden(p, size, x):
    """Final hidden states. Same arithmetic as the parent's neox.hidden (checked in check_full.py); the casts let it run in mixed precision."""
    L, D, H, _ = SIZES[size]; d = D // H; r = d // 4; B, T = x.shape
    f = 1 / (10000 ** (torch.arange(0, r, 2, device=x.device).float() / r)); t = torch.arange(T, device=x.device).float()[:, None] * f[None]
    e = torch.cat((t, t), -1); cos, sin = e.cos(), e.sin()
    def rot(z): a, b = z.chunk(2, -1); return z * cos + torch.cat((-b, a), -1) * sin
    h = F.embedding(x, p["gpt_neox.embed_in.weight"])
    for i in range(L):
        g = lambda n: p[f"gpt_neox.layers.{i}.{n}"]; ln = lambda y, n: F.layer_norm(y.float(), (D,), g(n + ".weight"), g(n + ".bias"), 1e-5)
        q, k, v = F.linear(ln(h, "input_layernorm"), g("attention.query_key_value.weight"), g("attention.query_key_value.bias")).view(B, T, H, 3 * d).transpose(1, 2).chunk(3, -1)
        q = torch.cat((rot(q[..., :r]), q[..., r:]), -1).to(v.dtype); k = torch.cat((rot(k[..., :r]), k[..., r:]), -1).to(v.dtype)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(B, T, D)
        a = F.linear(a, g("attention.dense.weight"), g("attention.dense.bias"))
        m = F.linear(F.gelu(F.linear(ln(h, "post_attention_layernorm"), g("mlp.dense_h_to_4h.weight"), g("mlp.dense_h_to_4h.bias"))), g("mlp.dense_4h_to_h.weight"), g("mlp.dense_4h_to_h.bias"))
        h = h + a + m
    return F.layer_norm(h.float(), (D,), p["gpt_neox.final_layer_norm.weight"], p["gpt_neox.final_layer_norm.bias"], 1e-5)


def lr_at(c, t):
    """Learning rate of step t: linear warm-up over 1,430 steps, then cosine from the peak to a tenth of it at step 143,000."""
    peak = SIZES[c["size"]][3]
    if t < WARM: return peak * (t + 1) / WARM
    return .1 * peak + .5 * .9 * peak * (1 + math.cos(math.pi * (t - WARM) / (TOTAL - WARM)))


class Run:
    """Weights and Adam state. t = the next step of the public order; n = updates made so far (they differ only in tests that start late)."""
    def __init__(s, c, dev, state=None):
        s.c, s.dev, s.size = c, dev, c["size"]; s.amp = bool(c["amp"]) and dev != "mps"
        if state is None:
            s.p = {k: v.to(dev) for k, v in init_params(s.size, c["seed"]).items()}; s.t, s.n = c["start"], 0
            s.m = {k: torch.zeros_like(v) for k, v in s.p.items()}; s.v = {k: torch.zeros_like(v) for k, v in s.p.items()}
        else:
            s.p, s.m, s.v = ({k: v.to(dev).float().clone() for k, v in state[n].items()} for n in "pmv"); s.t, s.n = state["t"], state["n"]
        s.keys = list(s.p); [s.p[k].requires_grad_(True) for k in s.keys]

    def state(s):
        return dict(p={k: v.detach().cpu() for k, v in s.p.items()}, m={k: v.cpu() for k, v in s.m.items()}, v={k: v.cpu() for k, v in s.v.items()}, t=s.t, n=s.n)

    def step(s, x):
        """One optimizer step on a batch of sequences: mean loss over all predicted tokens, gradients summed over micro-batches,
        global-norm clipping, Adam with decoupled weight decay on matrices and embeddings. Returns the loss."""
        c = s.c; lr = lr_at(c, s.t); W = s.p["embed_out.weight"]; n = x.shape[0] * (x.shape[1] - 1); tot = 0.
        for k in s.keys: s.p[k].grad = None
        for a in range(0, len(x), c["micro"]):
            xb = torch.from_numpy(x[a:a + c["micro"]].astype(np.int64)).to(s.dev); y = xb[:, 1:].reshape(-1)
            with torch.autocast("cuda" if s.dev.startswith("cuda") else "cpu", dtype=torch.bfloat16, enabled=s.amp):
                h = hidden(s.p, s.size, xb[:, :-1]); hd = h.detach().reshape(len(y), -1).requires_grad_(True)
                for i in range(0, len(y), 8192):      # logits in blocks; the loss itself in single precision
                    l = F.cross_entropy((hd[i:i + 8192] @ W.T).float(), y[i:i + 8192], reduction="sum") / n; l.backward(); tot += l.item()
            h.backward(hd.grad.view_as(h))
        with torch.no_grad():
            gn = math.sqrt(sum((s.p[k].grad ** 2).sum().item() for k in s.keys)); sc = min(1., c["clip"] / (gn + 1e-6)) if c["clip"] else 1.
            s.n += 1; s.t += 1
            for k in s.keys:
                g = s.p[k].grad * sc; s.m[k].mul_(B1).add_(g, alpha=1 - B1); s.v[k].mul_(B2).addcmul_(g, g, value=1 - B2)
                if c["wd"] and s.p[k].ndim >= 2: s.p[k].mul_(1 - lr * c["wd"])
                s.p[k].addcdiv_(s.m[k], (s.v[k] / (1 - B2 ** s.n)).sqrt_().add_(EPS), value=-lr / (1 - B1 ** s.n))
        return tot

    def qloss(s, X):
        """Mean loss over the last 7 tokens of each query's string, after 32 tokens of context. Single precision."""
        out = []
        with torch.no_grad():
            for b in range(0, len(X), 256):
                x = torch.from_numpy(X[b:b + 256]).to(s.dev); h = hidden(s.p, s.size, x[:, :-1])[:, -(N - 1):]
                out.append(F.cross_entropy((h @ s.p["embed_out.weight"].T).transpose(1, 2), x[:, -(N - 1):], reduction="none").mean(1).cpu())
        return torch.cat(out).numpy().astype(float)

    def seqloss(s, x):
        with torch.no_grad():
            x = torch.from_numpy(x.astype(np.int64)).to(s.dev); h = hidden(s.p, s.size, x[:, :-1])
            return sum(F.cross_entropy(h[i] @ s.p["embed_out.weight"].T, x[i, 1:]).item() for i in range(len(x))) / len(x)


def score(run, z):
    """Scores of every pair at the present state (c0), in single precision. Positive = predicts a fall in the query's loss.
    Columns as rt.GRAD_NAMES. dot: g_q . g_d (g_d: summed loss of the 257-token passage; g_q: mean loss of the 7 query tokens).
    adam: predicted fall in nats from one step holding the passage, lr g_q . g_d / (tokens in a batch) / (sqrt(v) + eps), v from the
    run's own Adam state. out_layer: the output-matrix part of dot. out_str: output-matrix gradients at the 7 aligned string
    positions, no backward pass. own_fit: minus the passage's loss. rep: cosine of mean final hidden states."""
    p, W = run.p, run.p["embed_out.weight"]; par = [p[k] for k in run.keys]; iW = run.keys.index("embed_out.weight")
    pre = [1 / ((run.v[k] / (1 - B2 ** run.n)).sqrt() + EPS) for k in run.keys]; cst = lr_at(run.c, run.t) / (run.c["batch"] * 2048)

    def one(x, idx, s7, mean):       # idx: predicted positions in the loss; s7: positions that predict the string's last 7 tokens
        x = torch.from_numpy(x.astype(np.int64)).to(run.dev); h = hidden(p, run.size, x[None, :-1])[0]; y = x[1:]
        lg = h @ W.T; l = F.cross_entropy(lg, y, reduction="none"); g = torch.autograd.grad(l[idx].mean() if mean else l[idx].sum(), par)
        with torch.no_grad():
            R = lg[s7].softmax(-1); R[torch.arange(len(s7)), y[s7]] -= 1
            return g, l.detach().mean(), F.normalize(h.detach().mean(0), dim=0), R, h.detach()[s7]

    out = np.zeros((len(z["q"]), len(GRAD_NAMES))); X, last = z["X"], np.arange(CTX, CTX + N - 1)
    for u in range(len(X)):
        gq, _, rq, Rq, Hq = one(X[u], last, last, True); aq = [a * b for a, b in zip(gq, pre)]
        for i in np.nonzero(z["q"] == u)[0]:
            a = int(z["ppos"][i]); gd, ld, rd, Rd, Hd = one(z["psg"][i], slice(None), np.arange(a, a + N - 1), False)
            dots = torch.stack([(x * y).sum() for x, y in zip(gq, gd)])
            out[i] = [dots.sum().item(), cst * sum((x * y).sum() for x, y in zip(aq, gd)).item(), dots[iW].item(),
                      ((Hq * Hd).sum(1) * (Rq * Rd).sum(1)).sum().item() / (N - 1), -ld.item(), (rq * rd).sum().item()]
    assert np.isfinite(out).all(); return out


# ------------------------------------------------------------------ stages
def prep(c, O):
    """Queries from steps c1+k .. c1+2k-1; a query's string must be in 2 to 8 pool sequences, counted without the early/late split."""
    k, B = c["k"], c["batch"]
    for w, c1 in enumerate(c["c1"]):
        rng = np.random.default_rng([c["seed"], c1]); pool = rows(c, c1 - k, c1 + k); C = rows(dict(c, batch=1024), c1 + k, c1 + 2 * k)
        hs, at = query_strings(C, rng); q, d = find(hs, pool); sel = choose(q, d, at, len(hs), rng)
        X = np.stack([C[at[a, 0], at[a, 1] - CTX:at[a, 1] + N] for a, _ in sel]).astype(np.int64); Q, D, ext, pos, psg = [], [], [], [], []
        for i, (_, e) in enumerate(sel):
            for x in e:              # longest shared text to the left of the string; the passage is the 257 tokens around that match
                s = pool[x].astype(np.int64); best = (-1, 0)
                for p_ in np.nonzero((np.lib.stride_tricks.sliding_window_view(s, N) == X[i, CTX:]).all(1))[0]:
                    n = 0
                    while n < CTX and p_ - n - 1 >= 0 and s[p_ - n - 1] == X[i, CTX - 1 - n]: n += 1
                    if n > best[0]: best = (n, p_)
                if best[0] < 0: continue                                                     # a hash collision is dropped
                a = min(max(0, best[1] - 128), 2049 - PSG)
                if best[1] - a < 1: a = max(0, best[1] - 1)
                Q.append(i); D.append(x); ext.append(best[0]); pos.append(best[1] - a); psg.append(s[a:a + PSG])
        Q, D = np.array(Q), np.array(D); ok = np.bincount(Q, minlength=len(X))[Q] >= 2
        Q, D, ext, pos, psg = Q[ok], D[ok], np.array(ext)[ok], np.array(pos)[ok], np.array(psg)[ok]; u, Q = np.unique(Q, return_inverse=True); X = X[u]
        r = rng.integers(0, len(C), 8192); o = rng.integers(0, 2049 - PSG, 8192); df = np.zeros(65536)      # BM25; passages share one length
        for i, j in zip(r, o): df[np.unique(C[i, j:j + PSG])] += 1
        idf = np.log(1 + (8192 - df + .5) / (df + .5)); bm = np.zeros(len(Q))
        for i in range(len(Q)):
            t = np.unique(X[Q[i]]); tf = (psg[i][None] == t[:, None]).sum(1); bm[i] = (idf[t] * tf * 2.5 / (tf + 1.5)).sum()
        np.savez(f"{O}/prep_{w}.npz", X=X, q=Q, d=D, ext=ext, ppos=pos, psg=psg, bm25=bm)
        e = (D < k * B).sum(); print(f"c1 {c1}: {len(X)} queries, {len(Q)} pairs, {e} early ({e / max(len(Q), 1):.3f})", flush=True)


def base(c, O, dev):
    k, B, t0 = c["k"], c["batch"], time.time(); ev = {}
    for w, c1 in enumerate(c["c1"]): ev.setdefault(c1 - c["gap"], []).append(("c0", w)); ev.setdefault(c1 - k, []).append(("start", w)); ev.setdefault(c1, []).append(("c1", w))
    assert min(ev) >= c["start"], "the first c0 lies before the start of training"
    run = Run(c, dev, torch.load(f"{O}/last.pt", weights_only=True) if os.path.exists(f"{O}/last.pt") else None); first = run.t; log = open(f"{O}/train.log", "a")
    print(f"training {c['size']} from step {run.t} to {max(c['c1'])} on {dev}, mixed precision {run.amp}", flush=True)
    while True:
        for what, w in ev.get(run.t, []):        # the state before step t is 'checkpoint t'
            z = np.load(f"{O}/prep_{w}.npz"); L = run.qloss(z["X"])
            if what == "c0": np.save(f"{O}/L0_{w}.npy", L); t1 = time.time(); np.save(f"{O}/scores_{w}.npy", score(run, z)); print(f"window {w}: {len(z['q'])} pairs scored at step {run.t} in {time.time() - t1:.0f}s", flush=True)
            if what == "start": np.save(f"{O}/loss_{w}.npy", np.stack([np.load(f"{O}/L0_{w}.npy"), L])); torch.save(run.state(), f"{O}/start_{w}.pt")
            if what == "c1": np.save(f"{O}/Y_{w}_0.npy", L); torch.save({a: b.detach().cpu().half() for a, b in run.p.items()}, f"{O}/ck_{w}.pt")
        if run.t >= max(c["c1"]): break
        l = run.step(rows(c, run.t, run.t + 1)); log.write(f"{run.t} {l:.4f} {lr_at(c, run.t - 1):.3e}\n")
        if run.t % 10 == 0: log.flush()
        if run.t % c["save"] == 0 or run.t == first + 3:
            torch.save(run.state(), f"{O}/last.tmp"); os.replace(f"{O}/last.tmp", f"{O}/last.pt")
            print(f"step {run.t} loss {l:.3f}; {(time.time() - t0) / (run.t - first):.2f} s per step", flush=True)
    print("done", flush=True)


def rerun(c, O, dev, w, r0, r1, H=0):
    k, B, c1 = c["k"], c["batch"], c["c1"][w]; z = np.load(f"{O}/prep_{w}.npz"); st = torch.load(f"{O}/start_{w}.pt", weights_only=True)
    pool = rows(c, c1 - k, c1 + k); OL = f"{O}/long_{H}"; os.makedirs(OL, exist_ok=True) if H else None; t0 = time.time()
    for r in range(r0, r1):
        f, fl = f"{O}/Y_{w}_{r}.npy", f"{OL}/Y_{w}_{r}.npy"
        if os.path.exists(f) and r and (not H or os.path.exists(fl)): continue
        run = Run(c, dev, st); pm = perm(c, w, r)
        for j in range(k): run.step(pool[pm[j * B:(j + 1) * B]])
        y = run.qloss(z["X"])
        if r == 0 and os.path.exists(f):   # the public order again: how far two runs of identical inputs drift apart on this device
            d = np.abs(y - np.load(f)); print(f"window {w} repeat of shuffle 0: largest gap {d.max():.2e} nats, mean {d.mean():.2e}", flush=True)
        else: np.save(f, y)
        if H:       # the late half and the query steps are skipped, so 'early' now means 'trained on at all'
            for j in range(H): run.step(rows(c, c1 + 2 * k + j, c1 + 2 * k + j + 1))
            np.save(fl, run.qloss(z["X"]))
        print(f"window {w} shuffle {r}{f' +{H} steps' if H else ''}: {time.time() - t0:.0f}s", flush=True)


def analyse(c, O, H, wins, draws):
    """Builds a folder of links in rt.py's layout for the chosen windows (and horizon), then runs rt.analyse on it."""
    wins = wins or list(range(len(c["c1"]))); V = f"{O}/view_{H}_{'-'.join(map(str, wins))}"; os.makedirs(V, exist_ok=True)
    for i, w in enumerate(wins):
        for a, b in [(f"prep_{w}.npz", f"prep_{i}.npz"), (f"loss_{w}.npy", f"loss_{i}.npy"), (f"scores_{w}.npy", f"scores_{i}.npy")]:
            if not os.path.exists(f"{V}/{b}"): os.symlink(f"{O}/{a}", f"{V}/{b}")
        r = 0
        while os.path.exists(f"{O}/long_{H}/Y_{w}_{r}.npy" if H else f"{O}/Y_{w}_{r}.npy"):
            if not os.path.exists(f"{V}/Y_{i}_{r}.npy"): os.symlink(f"{O}/long_{H}/Y_{w}_{r}.npy" if H else f"{O}/Y_{w}_{r}.npy", f"{V}/Y_{i}_{r}.npy")
            r += 1
    rt.perm = lambda c_, i, r: perm(c, wins[i], r)
    print(f"{c['size']}, windows c1 = {[c['c1'][w] for w in wins]}, outcome read {'at c1' if not H else f'{H} steps after the pool'}")
    rt.analyse(dict(c, windows=len(wins)), V, draws)


def cmp(c, O, dev):
    from neox import load
    for w, c1 in enumerate(c["c1"]):
        f = f"{IDEA}/downloads/ck/{c['size']}_{c1}.bin"
        if not (os.path.exists(f) and os.path.exists(f"{O}/ck_{w}.pt")): print(f"c1 {c1}: no pair of files"); continue
        x = rows(dict(c, batch=64), c1 + c["k"], c1 + c["k"] + 1); run = Run(c, dev, dict(p=torch.load(f"{O}/ck_{w}.pt", weights_only=True), m={}, v={}, t=c1, n=0)); a = run.seqloss(x)
        run.p = load(c["size"], c1, dev); print(f"c1 {c1}: loss on 64 unseen sequences, ours {a:.4f}, public checkpoint {run.seqloss(x):.4f}", flush=True)


if __name__ == "__main__":
    name, stage, rest = sys.argv[1], sys.argv[2], sys.argv[3:]; O = f"{HERE}/runs/{name}"; os.makedirs(O, exist_ok=True)
    dev = os.environ.get("DEV", "cuda" if torch.cuda.is_available() else "mps")
    if stage == "init":
        a = argparse.ArgumentParser()
        for k, v in dict(size="70m", c1="12000,16000,20000,24000,28000", k=40, batch=1024, gap=1000, micro=32, start=0, seed=1, wd=0.1, clip=1.0, save=250, amp=1).items(): a.add_argument("--" + k, type=type(v), default=v)
        c = vars(a.parse_args(rest)); c["c1"] = [int(x) for x in c["c1"].split(",")]; assert not os.path.exists(f"{O}/cfg.json"), "this name is taken; settings are fixed once written"
        assert all(b - a_ >= c["gap"] + 2 * c["k"] for a_, b in zip(c["c1"], c["c1"][1:])), "windows overlap"
        json.dump(c, open(f"{O}/cfg.json", "w")); print(c); sys.exit()
    c = json.load(open(f"{O}/cfg.json")); ints = [int(x) for x in rest if x.isdigit()]
    if stage == "fetch":
        miss = [a for a in needed(c, ints[0] if ints else 0) if not os.path.exists(f"{IDEA}/downloads/data/steps_{a}_{a + 40}.bin")]; print(len(miss), "files to fetch,", round(len(miss) * .168, 1), "GB", flush=True)
        for i in range(0, len(miss), 25): subprocess.run([sys.executable, f"{IDEA}/get_data.py"] + [f"{a}-{a + 40}" for a in miss[i:i + 25]], check=True)
    elif stage == "prep": prep(c, O)
    elif stage == "base": base(c, O, dev)
    elif stage == "rerun": rerun(c, O, dev, *ints)
    elif stage == "analyse": analyse(c, O, ints[0] if ints else 0, next(([int(x) for x in r[2:].split(",")] for r in rest if r.startswith("w=")), None), 2000)
    elif stage == "cmp": cmp(c, O, dev)
    else: sys.exit(__doc__)
