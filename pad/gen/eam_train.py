"""EAM's trainer (todo/186): a guided LoRA regressed onto eam.target, which tilts its frozen base by exp(lam r).

The policy is the LoRA *under guidance*, its model's own sampler, and it starts as the base. The reward head is fitted
on that base's draws, so its logit estimates log p_data / p_base, and the tilt it asks for is from where the policy
starts. One loop (`run`) serves both generators; a policy is what differs between them, and only that: where x1 comes
from, the base and policy velocities, and how a snapshot is written. `Iris` is below; the student's is
probes/student_eam.py, since pad/ imports nothing from probes/. Everything that decides what the run learns - the t
draw, the reward's gradient, the target, the loss, the step and the save clock - is the code both share, so an
Iris-vs-student difference is the generator's and not the trainer's.

A sample:
  1. x1: seeds draws of one prompt, on-policy, through the policy's deploy sampler, no grad. Raw ODE output is off
     the grid, and the head never saw an off-grid image: its gradient there is about images it was never fitted on.
     The cost is that (eps - x1) teaches the projection into the weights.
  2. grad r(x1) through avg_pool (the native image the head read) and the frozen features
  3. n_t states x_t = (1 - t) x1 + t eps; at each, the base's guided velocity and the policy's. Only the caption row
     carries a gradient, as in rollout.py: Iris's guided mix's three rows on one graph ran out of memory there. Its
     target is the caption row's share of the gap, (tgt - v) / share, share being the caption row's guidance weight.
An optimizer step every `samples` x1. No best.pt: nothing cheap is left to judge on that the reward does not already
read, so each half hour of train time keeps a snapshot, and the bench picks."""
import os
import time

import numpy as np

SAVE_S = 1800   # the 30-minute clock of train time


def t_pairs(n_t, g, shift):
    """n_t training t: half from the clean 40% of a shifted 1000-step grid, half from the noisy 60% (EAM's code)."""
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

    def to(self, dev):
        f = self.feats
        for m in (f.sig, f.dino):
            m.to(dev)
        f.mean, f.std, f.dev = f.mean.to(dev), f.std.to(dev), dev


class Iris:
    """Iris's LoRA under deploy guidance (u + cfg (n - u) + style_cfg (c - n)); the base is the warm LoRA, swapped in
    by distill.Teacher. The 8 GB text encoder comes onto the card per chunk, so everything else steps off it then."""
    tight = True   # the reward's features also leave the card for the regression (10.2 GB peak at 128x144 with them)

    def __init__(self, e):
        import torch

        from pad.gen import iris
        self.e, self.s, self.k = e, e.sampler, e.k
        cfg = iris.config()
        self.enc = iris.encoder(cfg, "cpu")
        null = self.enc.to("cuda").null("")
        self.ny = null.embeddings[0][null.mask[0].bool()].to(torch.bfloat16).cpu()
        self.enc.to("cpu")
        sd = torch.load(e.warm)["lora"]
        self.model = iris.add_lora(iris.load(cfg, e.quant).cpu(), iris.rank_of(sd), sd)
        self.names = [n for n, p in self.model.named_parameters() if "lora_" in n]
        self.params = [p for n, p in self.model.named_parameters() if "lora_" in n]
        for p in self.params:
            p.data = p.data.float()
        self.model.activation_checkpointing = "full"

    def ready(self):
        """After a resume has loaded the adapter: the frozen base, and train mode (activation checkpointing applies
        in train mode only: without it every regress step ran out of memory)."""
        from pad.gen.distill import Teacher
        self.teacher = Teacher(self.e, self.names, self.params)
        self.ny = self.ny.cuda()
        self.model.train()

    def park(self, dev, opt):
        import torch
        self.model.to(dev)
        self.teacher.park(dev)
        for st in opt.state.values():
            for kk, v in st.items():
                if kk != "step" and torch.is_tensor(v):
                    st[kk] = v.to(dev)
        torch.cuda.empty_cache()

    def chunk(self, idx, caps, opt):
        """-> one condition per prompt: its caption tokens and their style-less form."""
        import torch

        from pad.gen import iris

        def encode(cs):
            self.park("cpu", opt)
            self.enc.to("cuda")
            got = iris.real_tokens(self.enc, cs)
            self.enc.to("cpu")
            torch.cuda.empty_cache()
            return got
        cs = [caps[i] for i in idx]
        ys, yns = encode(cs), encode([c.rsplit("\n\n", 1)[0] for c in cs])
        self.park("cuda", opt)
        return [(y.cuda(), yn.cuda()) for y, yn in zip(ys, yns)]

    def shift(self, nh, nw):
        return self.s.shift

    def draw(self, cond, cap, size, g, seed):
        """-> (x1 (seeds, 3, H, W) on the display canvas, (h, w) of the picture on it, its mask or None)."""
        import torch

        from pad.gen import iris
        from pad.gen.palette import budget
        from pad.gen.solver import guide, make
        (y, yn), (nh, nw), b, s = cond, size, self.e.seeds, self.s
        z = torch.randn(b, 3, nh * self.k, nw * self.k, generator=g, device="cuda")

        def fn(x, tm, _):
            x, tt = x[:b], tm[:b] / 1000
            c = iris.forward(self.model, x, tt, y).float()
            if len(tm) > b:
                c = guide(iris.forward(self.model, x, tt, self.ny).float(), c, iris.forward(self.model, x, tt, yn).float(), s)
            return c if len(tm) == b else torch.cat([c, c])
        dummy = torch.zeros(b, 1, device="cuda")
        with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
            x1 = make(fn, s, self.k, budget(cap, s)).rollout(z, dummy, dummy).float()
        return x1, (nh * self.k, nw * self.k), None

    def velocities(self, xt, tt, cond, m):
        """-> (base's guided v, the policy's guided v, its caption row with grad, that row's guidance weight)."""
        import torch

        from pad.gen import iris
        from pad.gen.solver import guide
        y, yn = cond
        v_base = self.teacher.target(self.model, xt, tt, y, self.ny, yn)
        with torch.no_grad():
            u, n = iris.forward(self.model, xt, tt, self.ny).float(), iris.forward(self.model, xt, tt, yn).float()
        c = iris.forward(self.model, xt, tt, y).float()
        return v_base, guide(u, c, n, self.s), c, self.s.style_cfg

    def snapshot(self, state):
        import torch
        return {"lora": {n: p.detach().to(torch.bfloat16) for n, p in zip(self.names, self.params)}, "state": state}


def train(e, out, hours):
    run(e, out, hours, Iris(e))


def run(e, out, hours, pol):
    import torch

    from pad import util
    from pad.gen import checkpoint, config, eam
    from pad.gen.draw import prompts
    from pad.gen.reward import load
    assert e.samples % e.seeds == 0
    caps, sizes = prompts(e.prompts)
    E = torch.from_numpy(np.load(e.text)).float().cuda()
    mu_r = [torch.from_numpy(a.mean(0)).cuda() for a in load("reals")]  # the statistics monitor's target
    names, lora = pol.names, pol.params
    os.makedirs(out, exist_ok=True)
    state = {"step": 0, "x1": 0, "train_s": 0.0, "pos": 0, "log": []}
    opt = torch.optim.AdamW(lora, lr=e.lr, weight_decay=e.wd)
    ck = checkpoint.resume(out, e)
    if ck is not None:
        with torch.no_grad():
            for n, p in zip(names, lora):
                p.copy_(ck["lora"][n])
        opt.load_state_dict(ck["opt"])
        state = ck["state"]
        print(f"resumed at step {state['step']}, {state['train_s']:.0f}s", flush=True)
    del ck
    pol.ready()
    reward = Reward(e.head)

    def save(path):
        torch.save({"lora": {n: p.detach() for n, p in zip(names, lora)}, "opt": opt.state_dict(),
                    "config": config.as_dict(e), "state": state}, path)

    def snap():
        save(f"{out}/last.pt")
        torch.save(pol.snapshot(state), f"{out}/s{state['train_s'] / 3600:.1f}h.pt")

    def masked(a, m):
        """Per-state mean over the picture: the whole canvas when there is no mask (Iris draws to its edges)."""
        return a.mean((1, 2, 3)) if m is None else (a * m).sum((1, 2, 3)) / (a.shape[1] * m.sum((1, 2, 3)))

    def regress(x1j, tt, eps, grj, cond, m):
        """-> (LoRA grads, logs) for some of one x1's states. autograd.grad, not backward: an OOM part-way leaves
        p.grad as it was."""
        x = x1j.expand(len(tt), -1, -1, -1)
        xt = (1 - tt.view(-1, 1, 1, 1)) * x + tt.view(-1, 1, 1, 1) * eps
        v_base, v, c, share = pol.velocities(xt, tt, cond, m)
        gj = grj.expand_as(x)
        own = v.detach() if e.self_v else None
        tgt, w = eam.target(v_base, x, eps, tt, gj, e.lam, e.c, self_v=own)
        rest = eam.target(v_base, x, eps, tt, gj, 0.0, e.c, self_v=own)[0]
        w = w.view(-1, 1, 1, 1)
        # the mean over this part's states, weighted to its share of n_t so a split sums to the unsplit loss
        loss = masked(w * (c - (c.detach() + (tgt - v.detach()) / share)) ** 2, m).mean() * len(tt) / e.n_t / e.samples
        # allow_unused: a whole student trains, and the weights only the no-grad unconditional branch reads get none
        gs = torch.autograd.grad(loss, lora, allow_unused=True)
        # the reward term's size against the rest of the target: todo/186's calibration, per t
        rl = masked(w * (v.detach() - tgt) ** 2, m)
        mk = 1 if m is None else m
        rn = ((tgt - rest) * mk).flatten(1).norm(dim=1) / (rest * mk).flatten(1).norm(dim=1)
        return gs, list(zip(tt.tolist(), rl.tolist(), rn.tolist()))

    if pol.tight:
        reward.to("cpu")
    last_ck, t_log, acc = state["train_s"], time.time(), []
    target_s = hours * 3600
    while state["train_s"] < target_s:
        epoch, at = divmod(state["pos"], len(caps))
        idx = np.random.default_rng(epoch).permutation(len(caps))[at:at + e.chunk]
        conds = pol.chunk(idx, caps, opt)
        for n, p in enumerate(idx):
            t0 = time.time()
            g = torch.Generator("cuda").manual_seed(state["pos"])
            nh, nw = sizes[p]
            b = e.seeds
            try:
                phase = "x1"
                x1, (h, w), m = pol.draw(conds[n], caps[p], sizes[p], g, state["pos"])
                phase = "reward"
                if pol.tight:
                    reward.to("cuda")
                r, gr, fs, fd = reward(x1[..., :h, :w], e.k, E[p])
                gr = torch.nn.functional.pad(gr, (0, x1.shape[-1] - w, 0, x1.shape[-2] - h))
                if pol.tight:
                    reward.to("cpu")
                phase = "regress"
                logs = []
                for j in range(b):
                    tt = t_pairs(e.n_t, g, pol.shift(nh, nw))
                    eps = torch.randn((e.n_t, *x1.shape[1:]), generator=g, device="cuda")
                    # x1's n_t states in one batch (one at a time was 12.5 s an x1 at 192x288), halved on OOM:
                    # skipping the prompt instead left the large scenes, the priority, out of training
                    per = e.n_t
                    while True:
                        try:
                            got = [regress(x1[j:j + 1], tt[a:a + per], eps[a:a + per], gr[j:j + 1], conds[n], m)
                                   for a in range(0, e.n_t, per)]
                            break
                        except torch.OutOfMemoryError:
                            torch.cuda.empty_cache()
                            if per == 1:
                                raise
                            per //= 2
                            print(f"x1 {state['x1']} OOM in regress at {nw}x{nh}, {per} states a batch", flush=True)
                    for gs, lg in got:  # added only once all of x1 j's states fit, so a retry never counts one twice
                        for q, gq in zip(lora, gs):
                            if gq is not None:
                                q.grad = gq if q.grad is None else q.grad.add_(gq)
                        logs += lg
                acc.append((r.mean().item(), fs.mean(0), fd.mean(0), logs))
            except torch.OutOfMemoryError:
                # no zero_grad: a step's earlier x1 are sound, and this one added nothing (zeroing threw away
                # 64 x1 of the first smoke's step 1)
                torch.cuda.empty_cache()
                print(f"x1 {state['x1']} OOM in {phase} at {nw}x{nh}, skipped "
                      f"({torch.cuda.max_memory_allocated() / 2**30:.1f} GB peak)", flush=True)
            state["pos"] += 1
            state["x1"] += b
            state["train_s"] += time.time() - t0
            if state["x1"] % e.samples < b:
                torch.nn.utils.clip_grad_norm_(lora, e.clip)
                for gr_ in opt.param_groups:  # Iris's Eam has no warmup: its adapter resumes warm
                    gr_["lr"] = e.lr * min(1.0, (state["step"] + 1) / max(getattr(e, "warmup", 0), 1))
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
                snap()
                last_ck = state["train_s"]
            if time.time() - t_log > 60:
                print(f"x1 {state['x1']} {state['train_s']:.0f}s {(time.time() - t0) / b:.1f}s/x1 {nw}x{nh}", flush=True)
                t_log = time.time()
            if state["train_s"] >= target_s:
                break
    snap()
