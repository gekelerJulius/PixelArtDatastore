"""The trainer: a rank-`rank` LoRA on Iris, learning the flow loss on pixel-art rows while its own deploy draws are
pulled toward the reals by the critics (DUO). One call trains until --hours of cumulative train time, resuming
OUT/last.pt; checkpoint.py says what it writes.

A step, in the order its random draws are made (a resume or an equivalence test replays them exactly):
  1. the row, flipped at random; rot90 too when Train.rot and the row is square
  2. caption dropout (DROP) for the flow loss
  3. t and the noise, from the step's CUDA generator
  4. on every ADT_G-th step past adt_dwarm critic steps (a G step): the head's palette with grad, the rollout with
     grad through adt_k of its calls, and the pull terms (pull.terms); a distilled (distill.py) or flow_only run draws nothing
     here and its critics never step
  5. flow loss backward, the pull weighed in (pull.weigh), the LoRA step
  6. the palette head's step (palhead_train), then the critics' (critic_step)"""
import json
import time

import numpy as np

N_EVAL = 64     # held-out rows: the first of the data order, never trained on
DROP = 0.1      # caption dropout, so the null caption stays a usable cfg baseline
EVAL_S = 1800   # train seconds between evals and checkpoints (the 30-minute clock)
ADT_G = 2       # a G step every ADT_G steps
MAX_BAD = 20    # non-finite losses before the run is called broken


def train(t, out, hours):
    import os

    import torch
    import torch.nn.functional as F

    from pad import util
    from pad.gen import checkpoint, data, iris, style
    from pad.gen.captions import Captions
    from pad.gen.critic_step import critic_step
    from pad.gen.critics import Critics
    from pad.gen.distill import Teacher
    from pad.gen.dpo import DPO, rank
    from pad.gen.evaluate import evaluate
    from pad.gen.palhead_train import PalHead
    from pad.gen.pull import terms, weigh
    from pad.gen.reals import Reals
    from pad.gen.rollout import rollout

    target_s = hours * 3600
    assert t.accum == 1 or t.distill or t.flow_only, "accum steps the LoRA only; the pull and DPO step their heads per row"
    area = t.tokens * 256 // (t.k * t.k)
    ds = style.tagged([r for r in data.load(t.min_side, t.max_side, t.pref) if r[1].shape[0] * r[1].shape[1] <= area])
    os.makedirs(out, exist_ok=True)
    ev, tr = ds[:N_EVAL], ds[N_EVAL:]
    if t.hold:  # drawn128's reals are training rows; a long run must not pass it by memorising them
        with open(t.hold) as f:
            hold = set(json.load(f))
        tr = [r for r in tr if r[0] not in hold]
        print(f"hold: {len(tr)} training images", flush=True)
    captions = Captions(t, tr)

    cfg = iris.config()
    enc = iris.encoder(cfg, "cpu")
    null = enc.to("cuda").null("")
    ny = null.embeddings[0][null.mask[0].bool()].to(torch.bfloat16).cpu()
    enc.to("cpu")  # the DiT loads onto the card next

    def encode(caps):
        enc.to("cuda")
        got = iris.real_tokens(enc, caps)
        enc.to("cpu")
        torch.cuda.empty_cache()
        return got

    model = iris.add_lora(iris.load(cfg, t.quant).cpu(), t.rank)
    names = [n for n, p in model.named_parameters() if "lora_" in n]
    lora = [p for n, p in model.named_parameters() if "lora_" in n]
    for p in lora:
        p.data = p.data.float()
    model.activation_checkpointing = "full"  # the only policy that fits (§ 14jr)
    state = {"step": 0, "train_s": 0.0, "best": float("inf"), "evals": [], "pos": 0}
    ck = checkpoint.resume(out, t)
    if ck is not None:
        model.load_state_dict(ck.get("lora_raw", ck["lora"]), strict=False)
        state = ck["state"]
        print(f"resumed at step {state['step']}, {state['train_s']:.0f}s", flush=True)
    else:
        # into the leading slice, so a wider rank starts as WARM exactly: the new columns of lora_B keep peft's
        # zeros and the new rows of lora_A its random init, which gives them a gradient
        sd = dict(model.named_parameters())
        for k, v in torch.load(t.warm)["lora"].items():
            sd[k].data[tuple(slice(0, n) for n in v.shape)] = v.float()
    ev_y = encode([c for _, _, c in ev])
    ev_yn = encode([c.rsplit("\n\n", 1)[0] for _, _, c in ev]) if t.distill else None
    critics, head, reals = Critics(t, state), PalHead(t), Reals(tr, t.ncol_cap)
    model.cuda()
    dpo = DPO(t, names, lora) if t.dpo else None
    teacher = Teacher(t, names, lora) if t.distill else None
    opt = torch.optim.AdamW(lora, lr=t.lr)

    def park_opt(dev):
        """AdamW's moments, 0.85 GB at rank 64, beside the 8 GB encoder: distill OOM'd twice at the first in-loop
        encode (step ~1000, chunk 1024). 'step' stays a host scalar, which non-capturable AdamW requires."""
        for st in opt.state.values():
            for k, v in st.items():
                if k != "step" and torch.is_tensor(v):
                    st[k] = v.to(dev)
    # on the host: 0.42 GB of card the rollout needs more (DUO skipped 8% of steps, all big scenes, at 11.8 GB),
    # for a host update every 4th step (below)
    ema = [(ck["lora"][n] if ck is not None and "lora_raw" in ck else p.detach()).float().clone().cpu()
           for n, p in zip(names, lora)]
    if ck is not None:
        opt.load_state_dict(ck["opt"])
        for g in opt.param_groups:
            g["lr"] = t.lr
        if "disc" in ck:
            critics.load_state_dict(ck)
        if "palhead" in ck:
            head.net.load_state_dict(ck["palhead"])
            head.opt.load_state_dict(ck["p_opt"])
    del ck

    def run_eval():
        score, m = evaluate(model, lora, ema, ev, ev_y, t.k,
                            teacher and (lambda xt, tt, j: teacher.target(model, xt, tt, ev_y[j], ny, ev_yn[j])))
        print(f"eval step {state['step']} {state['train_s']:.0f}s held-out flow loss {m}", flush=True)
        return score, m

    def save(name):
        checkpoint.save(f"{out}/{name}", names, lora, ema, opt, state, critics, head, t)

    if state["step"] == 0:
        state["evals"].append((0, run_eval()[1]))
    model.train()
    last_ck, t_log, bad = state["train_s"], time.time(), 0
    while state["train_s"] < target_s:
        # one shuffle per pass, seeded by the pass, so a resume rebuilds the order
        epoch, at = divmod(state["pos"], len(tr))
        idx = np.random.default_rng(epoch).permutation(len(tr))[at:at + t.chunk]
        # a chunk's text states are (L, 12, 2560) bf16 per caption: held across the next encode, two chunks plus
        # the model parked on the host passed the job's 48 GB (scene DDO r1, r2)
        ys = nys = y = None
        model.cpu()
        for frozen in (teacher, dpo):
            if frozen is not None:
                frozen.park("cpu")
        park_opt("cpu")
        torch.cuda.empty_cache()
        caps = captions.chunk([tr[i] for i in idx], state["pos"])
        ys = encode(caps)
        tpool = torch.stack([v.float().mean((0, 1)) for v in ys]).cuda()  # token- and layer-mean caption vectors
        rpal = head.real_palettes([tr[i][1] for i in idx])
        if "palhead" not in state:
            head.init_from(rpal)
            state["palhead"] = 1
        nys = encode([c.rsplit("\n\n", 1)[0] for c in caps])
        model.cuda()
        for frozen in (teacher, dpo):
            if frozen is not None:
                frozen.park("cuda")
        park_opt("cuda")
        for n, (i, y) in enumerate(zip(idx, ys)):
            t0 = time.time()
            rng = np.random.default_rng(10**7 + state["step"])
            a = tr[i][1]
            if t.rot and a.shape[0] == a.shape[1]:
                a = np.rot90(a, int(rng.integers(4)))
            if rng.random() < 0.5:
                a = a[:, ::-1]
            a = np.ascontiguousarray(a)
            x = iris.up(a, t.k)
            g = torch.Generator("cuda").manual_seed(state["step"])
            tt = torch.sigmoid(torch.randn(1, generator=g, device="cuda") + t.t_mu)
            eps = torch.randn(x.shape, generator=g, device="cuda")
            xt = (1 - tt) * x + tt * eps
            try:
                drop = rng.random() < DROP
                v = iris.forward(model, xt, tt, ny if drop else y)
                # distilled: the caption row learns the teacher's guided velocity; a dropped row keeps the flow loss,
                # so the null stays the data's unconditional velocity
                tgt = eps - x if teacher is None or drop else teacher.target(model, xt, tt, y, ny, nys[n])
                loss = F.mse_loss(v.float(), tgt)
                tgt = None
                extra, advs, hg = {}, {}, None
                gen = state["step"] % ADT_G == 0 and state.get("d_steps", 0) >= t.adt_dwarm
                fake = None
                if teacher is not None or t.flow_only:  # no fake: the critics neither pull nor train
                    gen = False
                elif dpo is not None:  # deploy's own draw: a fitted palette, no gradient through the sampler (dpo.py)
                    fakes = [rollout(model, t, x, y, ny, nys[n], g, False, caps[n], None)[0]
                             for _ in range(t.dpo if gen else 1)]
                    fake, raw = fakes[0], None
                    if gen:
                        iw, il, ls = rank(critics, fakes, rng)
                        extra.update({f"d_{k}": float(v.mean()) for k, v in ls.items()})
                else:
                    with torch.set_grad_enabled(gen):
                        pal = head(tpool[n][None])
                    fake, raw = rollout(model, t, x, y, ny, nys[n], g, gen, caps[n], pal)
                    pal = None
                if gen and dpo is None:
                    advs = terms(critics, fake, raw, reals(i), caps[n], tpool, n, rng, extra)
                raw = None
                if not torch.isfinite(loss):  # one bad step is skipped; a run of them is a broken run
                    bad += 1
                    assert bad < MAX_BAD, f"{MAX_BAD} non-finite losses by step {state['step']}"
                    state["step"] += 1
                    state["pos"] += 1
                    continue
                if state["step"] % t.accum == 0:
                    opt.zero_grad(set_to_none=True)
                (loss / t.accum).backward()
                if dpo is not None and gen:
                    xw, xl = (fakes[j].detach().repeat_interleave(t.k, 2).repeat_interleave(t.k, 3) for j in (iw, il))
                    extra.update(dpo.backward(model, xw, xl, tt, eps, y))
                    xw = xl = fakes = None
                if advs:
                    hg = weigh(lora, advs, head.net, state, extra)
                if (state["step"] + 1) % t.accum == 0:
                    opt.step()
                head.step(tpool, rpal, rng, hg, extra)
                hg = None
                if fake is not None:
                    extra.update(critic_step(critics, fake, rng, reals, idx, tpool, state,
                                             tpool[n].clone() if t.w_mat else None))
                    state["d_steps"] = state.get("d_steps", 0) + 1
                extra["ts"] = 1.0
            except torch.OutOfMemoryError:  # the rollout's kept steps run at 11.77 of the card's 11.86 GB
                opt.zero_grad(set_to_none=True)
                critics.d_opt.zero_grad(set_to_none=True)
                # every name that can hold a graph or a LoRA-sized buffer: after DUO's first OOM with term and gm
                # alive, all 100+ steps after it OOMed, small scenes included
                v = loss = fake = fakes = raw = advs = hg = pal = xw = xl = None
                torch.cuda.empty_cache()
                bad += 1
                # rank 128 OOMs on ~2.5% of steps, the biggest scenes; a run comparing ranks would rather lose those
                assert bad < t.max_skip, f"{t.max_skip} skipped steps by step {state['step']}"
                print(f"step {state['step']} OOM at {a.shape[1]}x{a.shape[0]}, skipped", flush=True)
                state["step"] += 1
                state["pos"] += 1
                continue
            with torch.no_grad():
                if state["step"] % 4 == 0:  # 0.22 s a host update; every 4th at EMA^4 is the same window at 1%
                    torch._foreach_lerp_(ema, [p.detach().cpu() for p in lora], 1 - t.ema ** 4)
            state["step"] += 1
            state["pos"] += 1
            state["train_s"] += time.time() - t0
            if time.time() - t_log > 60:
                # resident between steps / peak since the last line: a resident that grows is a leak, not a big scene
                print(f"step {state['step']} {state['train_s']:.0f}s loss {loss.item():.4f}"
                      + "".join(f" {k} {v:.4f}" for k, v in extra.items())
                      + f" {a.shape[1]}x{a.shape[0]} smi {util.smi()}"
                      + f" mem {torch.cuda.memory_allocated() / 2**30:.2f}/{torch.cuda.max_memory_allocated() / 2**30:.2f}",
                      flush=True)
                torch.cuda.reset_peak_memory_stats()
                t_log = time.time()
            if state["train_s"] - last_ck >= EVAL_S:
                score, m = run_eval()
                state["evals"].append((state["step"], m))
                if score < state["best"]:
                    state["best"] = score
                    save("best.pt")
                save("last.pt")
                h = int(state["train_s"] // 3600)
                if h > int(last_ck // 3600):
                    checkpoint.save_ema(f"{out}/s{h}h.pt", names, ema, state)
                last_ck = state["train_s"]
            if state["train_s"] >= target_s:
                break
    save("last.pt")
    if state["train_s"] % 3600 < EVAL_S:  # a run that stops on the hour stops before the in-loop s{h}h.pt: hours 11
        # and 12 were overwritten in last.pt and a bench regression at hour 12 had no hour to roll back to
        checkpoint.save_ema(f"{out}/s{round(state['train_s'] / 3600)}h.pt", names, ema, state)
    torch.save({**{k: v for k, v in critics.state_dict().items() if k in ("disc", "mat")}, "state": state},
               f"{out}/crit_{state['train_s'] / 3600:.1f}h.pt")
    run_eval()
