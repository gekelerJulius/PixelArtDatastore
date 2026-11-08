"""EAM's trainer (todo/186): the guided LoRA regressed onto eam.target, which tilts the frozen teacher by exp(lam r).

The policy is the LoRA *under guidance*, the teacher's own sampler, and it starts as the teacher. The reward head was
fitted on that teacher's draws, so its logit estimates log p_data / p_teacher, and the tilt it asks for is from where
the policy starts. The other route, the distilled student at cfg 1, starts 0.15 short of the teacher on both realism
C2STs (rereading-the-last-results.md) and would spend the run catching up to its own leash.

A sample:
  1. x1: seeds draws of one prompt, on-policy, through deploy's projected sampler at sampler.steps, no grad. Raw ODE
     output is off the grid, and the head never saw an off-grid image: its gradient there is about images it was
     never fitted on. The cost is that (eps - x1) teaches the projection into the weights.
  2. grad r(x1) through avg_pool (the native image the head read) and the frozen features
  3. n_t states x_t = (1 - t) x1 + t eps; at each, the teacher's guided velocity (distill.Teacher's swap) and the
     policy's. Only the caption row carries a gradient, as in rollout.py: the guided mix's three rows on one graph
     ran out of memory there. Its target is the caption row's share of the gap, (tgt - v) / style_cfg.
An optimizer step every `samples` x1. No best.pt: nothing cheap is left to judge on that the reward does not already
read, so each half hour of train time keeps a snapshot, and the bench picks."""
import os
import time

import numpy as np

SAVE_S = 1800   # the 30-minute clock of train time


def t_pairs(n_t, g, shift):
    """n_t training t: half from the clean 40% of Iris's shifted 1000-step grid, half from the noisy 60% (EAM's code)."""
    import torch
    u = torch.arange(1, 1001, device="cuda") / 1000
    grid = shift * u / (1 + (shift - 1) * u)
    lo = grid[torch.randint(0, 400, (n_t // 2,), generator=g, device="cuda")]
    hi = grid[torch.randint(400, 1000, (n_t - n_t // 2,), generator=g, device="cuda")]
    return torch.cat([lo, hi])


class Reward:
    """r(x) = head(features(native x)); grad with respect to display x."""

    def __init__(self, path):
        import torch

        from pad.gen import reward
        self.feats = reward.Feats("cuda")
        self.head = reward._head()().cuda()
        self.head.load_state_dict(torch.load(path)["head"])
        self.head.requires_grad_(False)

    def __call__(self, x1, k, e):
        """One image at a time: SigLIP's backward at 384 for four seeds at once ran out of memory beside the DiT."""
        import torch
        import torch.nn.functional as F
        out = []
        for x in x1.detach().float():
            x = x[None].requires_grad_()
            s, d = self.feats(list(F.avg_pool2d(x, k).clamp(-1, 1)))
            r = self.head(s, d, e[None])
            g, = torch.autograd.grad(r.sum(), x)
            out.append((r.detach(), g, s.detach(), d.detach()))
        return (torch.cat(o) for o in zip(*out))


def train(e, out, hours):
    import torch

    from pad import util
    from pad.gen import checkpoint, config, eam, iris
    from pad.gen.distill import Teacher
    from pad.gen.draw import prompts
    from pad.gen.palette import budget
    from pad.gen.reward import load
    from pad.gen.solver import guide, make
    s, k = e.sampler, e.k
    assert e.samples % e.seeds == 0
    caps, sizes = prompts(e.prompts)
    E = torch.from_numpy(np.load(e.text)).float().cuda()
    mu_r = [torch.from_numpy(a.mean(0)).cuda() for a in load("reals")]  # the statistics monitor's target

    cfg = iris.config()
    enc = iris.encoder(cfg, "cpu")
    null = enc.to("cuda").null("")
    ny = null.embeddings[0][null.mask[0].bool()].to(torch.bfloat16).cpu()
    enc.to("cpu")
    sd = torch.load(e.warm)["lora"]
    model = iris.add_lora(iris.load(cfg, e.quant).cpu(), iris.rank_of(sd), sd)
    names = [n for n, p in model.named_parameters() if "lora_" in n]
    lora = [p for n, p in model.named_parameters() if "lora_" in n]
    for p in lora:
        p.data = p.data.float()
    model.activation_checkpointing = "full"
    os.makedirs(out, exist_ok=True)
    state = {"step": 0, "x1": 0, "train_s": 0.0, "pos": 0, "log": []}
    opt = torch.optim.AdamW(lora, lr=e.lr, weight_decay=e.wd)
    ck = checkpoint.resume(out, e)
    if ck is not None:
        model.load_state_dict(ck["lora"], strict=False)
        opt.load_state_dict(ck["opt"])
        state = ck["state"]
        print(f"resumed at step {state['step']}, {state['train_s']:.0f}s", flush=True)
    del ck, sd
    teacher = Teacher(e, names, lora)
    reward = Reward(e.head)
    ny = ny.cuda()

    def save(path, full=True):
        torch.save({"lora": {n: p.detach().to(torch.bfloat16 if not full else p.dtype) for n, p in zip(names, lora)},
                    **({"opt": opt.state_dict(), "config": config.as_dict(e)} if full else {}), "state": state}, path)

    def feats_to(dev):
        for m in (reward.feats.sig, reward.feats.dino):
            m.to(dev)
        reward.feats.mean, reward.feats.std = reward.feats.mean.to(dev), reward.feats.std.to(dev)
        reward.feats.dev = dev

    def park(dev):
        """The 8 GB encoder comes onto the card per chunk; everything else steps off it."""
        model.to(dev)
        teacher.park(dev)
        for st in opt.state.values():
            for kk, v in st.items():
                if kk != "step" and torch.is_tensor(v):
                    st[kk] = v.to(dev)
        torch.cuda.empty_cache()

    def encode(cs):
        park("cpu")
        enc.to("cuda")
        got = iris.real_tokens(enc, cs)
        enc.to("cpu")
        torch.cuda.empty_cache()
        return got

    feats_to("cpu")
    model.train()  # activation checkpointing applies in train mode only: without it every regress step ran out of memory
    last_ck, t_log, acc = state["train_s"], time.time(), []
    target_s = hours * 3600
    while state["train_s"] < target_s:
        epoch, at = divmod(state["pos"], len(caps))
        idx = np.random.default_rng(epoch).permutation(len(caps))[at:at + e.chunk]
        cs = [caps[i] for i in idx]
        ys, yns = encode(cs), encode([c.rsplit("\n\n", 1)[0] for c in cs])
        park("cuda")
        for n, p in enumerate(idx):
            t0 = time.time()
            y, yn = ys[n].cuda(), yns[n].cuda()
            g = torch.Generator("cuda").manual_seed(state["pos"])
            nh, nw = sizes[p]
            b = e.seeds
            z = torch.randn(b, 3, nh * k, nw * k, generator=g, device="cuda")

            def fn(x, tm, _, b=b, y=y, yn=yn):
                x, tt = x[:b], tm[:b] / 1000
                c = iris.forward(model, x, tt, y).float()
                if len(tm) > b:
                    c = guide(iris.forward(model, x, tt, ny).float(), c, iris.forward(model, x, tt, yn).float(), s)
                return c if len(tm) == b else torch.cat([c, c])
            try:
                dummy = torch.zeros(b, 1, device="cuda")
                phase = "x1"
                with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
                    x1 = make(fn, s, k, budget(caps[p], s)).rollout(z, dummy, dummy).float()
                phase = "reward"
                feats_to("cuda")
                r, gr, fs, fd = reward(x1, k, E[p])
                # off the card for the regression, which ran out of memory at 128x144 with them on (10.2 GB peak)
                feats_to("cpu")
                phase = "regress"
                logs = []
                for j in range(b):  # x1's n_t states in one batch: one at a time was 12.5 s an x1 at 192x288
                    tt = t_pairs(e.n_t, g, s.shift)
                    x = x1[j:j + 1].expand(e.n_t, -1, -1, -1)
                    eps = torch.randn(x.shape, generator=g, device="cuda")
                    xt = (1 - tt.view(-1, 1, 1, 1)) * x + tt.view(-1, 1, 1, 1) * eps
                    v_base = teacher.target(model, xt, tt, y, ny, yn)
                    gj = gr[j:j + 1].expand_as(x)
                    with torch.no_grad():
                        u, m = iris.forward(model, xt, tt, ny).float(), iris.forward(model, xt, tt, yn).float()
                    c = iris.forward(model, xt, tt, y).float()
                    v = guide(u, c, m, s)
                    own = v.detach() if e.self_v else None
                    tgt, w = eam.target(v_base, x, eps, tt, gj, e.lam, e.c, self_v=own)
                    rest = eam.target(v_base, x, eps, tt, gj, 0.0, e.c, self_v=own)[0]
                    w = w.view(-1, 1, 1, 1)
                    loss = (w * (c - (c.detach() + (tgt - v.detach()) / s.style_cfg)) ** 2).mean() / e.samples
                    loss.backward()
                    # the reward term's size against the rest of the target: todo/186's calibration, per t
                    rl = (w * (v.detach() - tgt) ** 2).mean((1, 2, 3))
                    rn = (tgt - rest).flatten(1).norm(dim=1) / rest.flatten(1).norm(dim=1)
                    logs += list(zip(tt.tolist(), rl.tolist(), rn.tolist()))
                    del v_base, tgt, rest, u, m, c, v, loss
                acc.append((r.mean().item(), fs.mean(0), fd.mean(0), logs))
            except torch.OutOfMemoryError:
                opt.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()
                print(f"x1 {state['x1']} OOM in {phase} at {nw}x{nh}, skipped "
                      f"({torch.cuda.max_memory_allocated() / 2**30:.1f} GB peak)", flush=True)
            state["pos"] += 1
            state["x1"] += b
            state["train_s"] += time.time() - t0
            if state["x1"] % e.samples < b:
                torch.nn.utils.clip_grad_norm_(lora, e.clip)
                opt.step()
                opt.zero_grad(set_to_none=True)
                state["step"] += 1
                if acc:
                    gs = [float(torch.linalg.norm(sum(a[i] for a in acc) / len(acc) - mu_r[i - 1])) for i in (1, 2)]
                    ls = [l for a in acc for l in a[3]]
                    row = {"step": state["step"], "x1": state["x1"], "s": round(state["train_s"]),
                           "r": float(np.mean([a[0] for a in acc])), "gap_sig": gs[0], "gap_dino": gs[1],
                           **{f"{q}_{side}": float(np.mean([l[i] for l in ls if (l[0] < 0.5) == (side == "clean")]
                                                           or [0]))
                              for i, q in ((1, "loss"), (2, "rew")) for side in ("clean", "noisy")}}
                    state["log"].append(row)
                    print(" ".join(f"{a} {v:.4g}" if isinstance(v, float) else f"{a} {v}" for a, v in row.items())
                          + f"  smi {util.smi()}  mem {torch.cuda.max_memory_allocated() / 2**30:.1f}", flush=True)
                    torch.cuda.reset_peak_memory_stats()
                acc = []
            if state["train_s"] - last_ck >= SAVE_S:
                save(f"{out}/last.pt")
                save(f"{out}/s{state['train_s'] / 3600:.1f}h.pt", full=False)
                last_ck = state["train_s"]
            if time.time() - t_log > 60:
                print(f"x1 {state['x1']} {state['train_s']:.0f}s {(time.time() - t0) / b:.1f}s/x1 {nw}x{nh}", flush=True)
                t_log = time.time()
            if state["train_s"] >= target_s:
                break
    save(f"{out}/last.pt")
    save(f"{out}/s{state['train_s'] / 3600:.1f}h.pt", full=False)
