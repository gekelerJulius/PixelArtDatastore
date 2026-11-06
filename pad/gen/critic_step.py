"""One round of critic updates after a generator step: each critic takes its own number of steps (Critics.n_steps)
on the newest fake plus replay, against reals of the chunk, with R1 on the pixel critics' reals. The controller
reads only the first pass, on the newest fake and fresh reals: the replay's fakes were trained on before, and
accuracy on them reads memory, not whether the critic catches today's generator."""
import numpy as np

from pad.gen.excess import orphans

REPLAY = 512     # fakes kept for the critics to revisit
PIX_CHUNK = 16   # crops per backward: ResNet-18 at 4x is 1.55 GB per 32 crops under R1's double backward


def _ema(acc, k, real, fake):
    """One fresh fake a step, so a slower EMA than a batch reading would need."""
    acc[k] = 0.95 * acc[k] + 0.05 * float(((real > 0).float().mean() + (fake < 0).float().mean()) / 2)


def critic_step(cr, fake, rng, reals, idx, tpool, state, tv=None):
    """CR a Critics; FAKE (1, 3, h, w) the step's finished draw; IDX the chunk's training rows, REALS serves them;
    TPOOL the chunk's caption vectors and TV the fake's (w_mat). -> log fields."""
    import torch
    import torch.nn.functional as F
    t, acc = cr.t, cr.acc
    cr.replay.append(fake[0].detach().cpu())
    del cr.replay[:-REPLAY]
    if t.w_mat:
        cr.replay_t.append(tv)
        del cr.replay_t[:-REPLAY]
    n = {k: cr.n_steps(k) for k in acc}
    out = {f"n_{k}": v for k, v in n.items()}
    for j in range(max(1, *n.values())):
        old = rng.choice(len(cr.replay) - 1, min(len(cr.replay) - 1, t.duo_b - 1), replace=False)  # not the newest twice
        fs = [fake[0].detach()] + [cr.replay[i].cuda() for i in old]
        if t.w_mat:  # reals from the chunk, whose captions are encoded
            ri = rng.choice(len(idx), len(fs), replace=False)
            rs = [reals(idx[k]) for k in ri]
        else:
            rs = [reals(i) for i in rng.choice(len(reals.tr), len(fs), replace=False)]
        fs, rs = cr.aug(fs), cr.aug(rs)
        terms = []
        cr.d_opt.zero_grad(set_to_none=True)
        if j < n["pix"] or j == 0:
            cf, cq = cr.pix_crops(fs, rng, 4), cr.pix_crops(rs, rng, 4)  # in order: the newest fake's crops first
            lf, lr = [], []
            for s in range(0, len(cf), PIX_CHUNK):  # each chunk's backward on its own: 64 at once OOMed
                qf, qr = cf[s:s + PIX_CHUNK], [q.detach().requires_grad_(j < n["pix"]) for q in cq[s:s + PIX_CHUNK]]
                a_f, a_r = cr.pix_logit(qf), cr.pix_logit(qr)
                lf.append(a_f.detach())
                lr.append(a_r.detach())
                if j < n["pix"]:
                    r1 = torch.autograd.grad(a_r.sum(), qr, create_graph=True)
                    (len(qf) / len(cf) * (F.softplus(-a_r).mean() + F.softplus(a_f).mean()
                                          + t.r1_pix / 2 * sum(g.pow(2).sum() for g in r1) / len(qr))).backward()
            if j == 0:
                _ema(acc, "pix", torch.cat(lr), torch.cat(lf)[:4])
        if t.w_full and (j < n["full"] or j == 0):
            lf, lr = [], []
            for f_, r_ in zip(fs, rs):  # a pair at a time, its graph freed before the next
                qr = r_.detach().requires_grad_(j < n["full"])
                qf = f_.detach().requires_grad_(bool(t.r2_pix) and j < n["full"])
                a_f, a_r = cr.full_logit([qf], rng), cr.full_logit([qr], rng)
                lf.append(a_f.detach())
                lr.append(a_r.detach())
                if j < n["full"]:
                    r1 = torch.autograd.grad(a_r.sum(), qr, create_graph=True)[0]
                    adv = F.softplus(cr.full_logit([cr.full_adv(f_)], rng)).mean() if t.full_adv else 0.0
                    r2 = torch.autograd.grad(a_f.sum(), qf, create_graph=True)[0].pow(2).sum() if t.r2_pix else 0.0
                    ((F.softplus(-a_r).mean() + F.softplus(a_f).mean() + adv + t.r1_pix / 2 * r1.pow(2).sum()
                      + t.r2_pix / 2 * r2) / len(fs)).backward()
            if j == 0:
                _ema(acc, "full", torch.cat(lr), torch.cat(lf)[:1])
        if t.w_col and (j < n["col"] or j == 0):
            lc_f, lc_r = cr.col_logit(fs), cr.col_logit(rs)
            if j == 0:
                _ema(acc, "col", lc_r, lc_f[:1])
            if j < n["col"]:
                terms.append(F.softplus(-lc_r).mean() + F.softplus(lc_f).mean())
        if j < n["sig"] or j == 0 or (t.w_mat and j < n["mat"]):
            (ls_f, p_f), (ls_r, p_r) = cr.sig_logit(fs, False, True), cr.sig_logit(rs, False, True)
            if j == 0:
                _ema(acc, "sig", ls_r, ls_f[:1])
            if j < n["sig"]:
                terms.append(F.softplus(-ls_r).mean() + F.softplus(ls_f).mean())
            if t.sig_cr and (j < n["sig"] or j == 0):  # also on a skipped step (acc > hi): a critic held at 0.92 would otherwise never be smoothed
                noisy = {"adv": lambda xs: cr.sig_adv(xs, t.sig_cr_sigma), "flip": lambda xs: cr.flip(xs, t.sig_cr_sigma),
                         "noise": lambda xs: [x + t.sig_cr_sigma * torch.randn_like(x) for x in xs]}[t.sig_cr_kind]
                cr_pen = ((cr.sig_logit(noisy(fs), False) - ls_f) ** 2).mean() + ((cr.sig_logit(noisy(rs), False) - ls_r) ** 2).mean()
                terms.append(t.sig_cr * cr_pen)  # consistency under noise: the head reads what the backbone holds steady
                out["cr_sig"] = float(cr_pen)
            if t.w_mat:
                tf = torch.stack([tv] + [cr.replay_t[i] for i in old])
                lm_f = cr.mat_logit(p_f, tf, tpool[rng.integers(len(idx), size=len(fs))])
                lm_r = cr.mat_logit(p_r, tpool[ri], tpool[rng.integers(len(idx), size=len(rs))])
                if j == 0:
                    _ema(acc, "mat", lm_r, lm_f[:1])
                    out["mat_r"] = float((lm_r > 0).float().mean())  # reals beating a wrong caption: is it reading t
                if j < n["mat"]:
                    cr.m_opt.zero_grad(set_to_none=True)
                    (F.softplus(-lm_r).mean() + F.softplus(lm_f).mean()).backward()
                    cr.m_opt.step()
        if terms:
            sum(terms).backward()
        if terms or j < n["pix"] or (t.w_full and j < n["full"]):
            cr.d_opt.step()
    torch.cuda.empty_cache()  # the critic step's cached blocks go back before the next rollout needs them
    out.update({f"acc_{k}": v for k, v in acc.items()})
    # EMAs: one image's orphan share is noise (the reals' p10/50/90 are 0.004/0.034/0.19)
    o = state.setdefault("duo_orph", {"f": None, "r": None})
    for k, v in (("f", orphans(fake.detach())), ("r", float(np.mean([orphans(r[None]) for r in rs])))):
        o[k] = v if o[k] is None else 0.98 * o[k] + 0.02 * v
    out["orph_f"], out["orph_r"] = o["f"], o["r"]
    return out
