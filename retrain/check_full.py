"""Checks of full.py that need no training run. python check_full.py   (CPU, about a minute)
1 our forward pass equals the parent's on the public 70M checkpoint; 2 our fresh weights have the public checkpoint's names and shapes;
3 a training step in mixed precision gives nearly the single-precision loss and gradients; 4 the step equals torch.optim.AdamW with clipping;
5 the learning-rate schedule's key values."""
import numpy as np, torch, full, neox
from core import steps
torch.manual_seed(0); x = torch.from_numpy(np.array(steps(11960, 12000)[:2, :200]).astype(np.int64))
p = neox.load("70m", 50000, "cpu"); a = neox.hidden(p, "70m", x); b = full.hidden(p, "70m", x); print("1 forward pass, largest gap from the parent's:", f"{(a - b).abs().max():.1e}")
q = full.init_params("70m", 1); print("2 names and shapes match the public checkpoint:", {k: tuple(v.shape) for k, v in p.items()} == {k: tuple(v.shape) for k, v in q.items()}, "; embed sd", round(q["embed_out.weight"].std().item(), 4), "expected", round((2 / 2560) ** .5, 4), "; residual-writing sd", round(q["gpt_neox.layers.0.attention.dense.weight"].std().item(), 4), "expected", round(2 / 6 / 512 ** .5, 4))
c = dict(size="tiny", seed=3, start=20000, micro=2, clip=1.0, wd=0.1, amp=0, batch=4); xb = np.array(steps(11960, 12000)[:4, :257])
r0 = full.Run(c, "cpu"); r1 = full.Run(dict(c, amp=1), "cpu"); ref = {k: v.detach().clone().requires_grad_(True) for k, v in r0.p.items()}
opt = torch.optim.AdamW([{"params": [v for v in ref.values() if v.ndim >= 2], "weight_decay": .1}, {"params": [v for v in ref.values() if v.ndim < 2], "weight_decay": 0}], lr=1, betas=(.9, .95), eps=1e-8)
for i in range(3):
    l0 = r0.step(xb); l1 = r1.step(xb); t = torch.from_numpy(xb.astype(np.int64)); opt.zero_grad()
    lr = full.lr_at(c, 20000 + i); [g.__setitem__("lr", lr) for g in opt.param_groups]
    l = torch.nn.functional.cross_entropy((full.hidden(ref, "tiny", t[:, :-1]) @ ref["embed_out.weight"].T).reshape(-1, full.VOCAB), t[:, 1:].reshape(-1)); l.backward()
    torch.nn.utils.clip_grad_norm_(list(ref.values()), 1.0); opt.step()
    print(f"  step {i}: loss ours {l0:.5f}, torch {l.item():.5f}, mixed precision {l1:.5f}")
gap = max((r0.p[k] - ref[k]).abs().max().item() for k in ref); mv = max((r0.p[k] - full.init_params('tiny', 3)[k]).abs().max().item() for k in ref)
print(f"4 after 3 steps, largest weight gap from torch.optim.AdamW: {gap:.1e} (weights moved by up to {mv:.1e})")
print(f"3 mixed against single precision, largest weight gap: {max((r0.p[k] - r1.p[k]).abs().max().item() for k in ref):.1e}")
print("5 learning rate, 160m, steps 0, 1429, 1430, 50000, 142999:", [f"{full.lr_at(dict(size='160m'), t):.3e}" for t in (0, 1429, 1430, 50000, 142999)])
worst = sorted(((r0.p[k] - ref[k]).abs().max().item(), k) for k in ref)[-3:]; D = 64
print("  where the gap from torch sits:", [(k.replace("gpt_neox.layers.", "L"), f"{g:.1e}") for g, k in worst])
kb = "gpt_neox.layers.0.attention.query_key_value.bias"; d = (r0.p[kb] - ref[kb]).abs().view(4, 48); print("  layer 0 attention bias gap by part (query, key, value):", [f"{d[:, i * 16:(i + 1) * 16].max():.1e}" for i in range(3)], "; the key bias has no effect on the output, so its gradient is rounding noise that Adam turns into full-size steps")
print(f"  largest gap leaving out attention biases: {max((r0.p[k] - ref[k]).abs().max().item() for k in ref if 'query_key_value.bias' not in k):.1e}")
