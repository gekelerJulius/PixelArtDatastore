"""todo/192, the sampled form: a palette one colour at a time, each drawn from a distribution conditioned on the
caption and every colour so far (owner, 2026-11-09). palette_complete.py predicts all missing colours at once and
deterministically, so where several answers fit it learns their mean, a muddy desaturated colour - the blur MSE KD
gave few-step students.

Order-agnostic autoregression: each palette in a fresh random order, a causal mask over [caption, c1 .. c(n-1)], and
position j predicts c(j+1) as a mixture of K Gaussians in Oklab. One pass trains every prefix length, so "given k,
what comes next" is learned for every k at once. At draw time the given colours are the prefix and the rest are
sampled.

The eval samples the missing colours of the same 4,000 held-out palettes at the same k as palette_complete, and
reports the matched Oklab distance beside the caption-NN baseline, plus mean chroma of what was drawn against the
true missing colours: a sampler that matches the distance but not the chroma is averaging. Distance is the harder
yardstick for a sampler than for a mean predictor, since a mean minimises it. Beside them (gen.evaluate): plausibility
against another caption's neighbours (what the caption buys), draw-to-draw spread (a collapse), the near-duplicate
share, L range and chroma of the whole palette against the true one's, and the share of drawn colours out of gamut.
  taskset -c 8-19 nice -n 19 ionice -c 3 env -u PYTHONPATH PYTHONPATH=. .venv/bin/python probes/palette_ar.py"""
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn

from pad.gen import evaluate as ge
from pad.gen.colour import from_oklab, oklab
from probes import palette_complete as pc

OUT = os.environ.get("OUT", "scratchpad/palette_ar")
MAX_H, EVAL_S = float(os.environ.get("MAX_H", "3")), float(os.environ.get("EVAL_S", "900"))
K = 16  # mixture components
# the eval samples at temperature 1 and projects each drawn colour into sRGB, as a drawing shows it. Neither knob
# fixes the model's over-wide chroma (0.0828 whole-palette against the true 0.0789 at T 1): lowering T trades it for
# sameness (T 0.7: chroma 0.0787 but near-duplicates 0.127 against 0.080, L range 0.724 against 0.795), and the
# projection at T 1 lands where T 0.9 does (chroma 0.0812, near-dup 0.086, L range 0.758). probes/palette_temp.py
TEMP = float(os.environ.get("TEMP", "1.0"))
# a caption admits many palettes, so distance to the one true palette punishes a right answer that is another one
# (owner, 2026-11-10): `plausible` asks whether a draw is a palette some image with a similar caption has, and
# `coverage` whether any of DRAWS draws is near the true one, each beside the same number for real palettes
NBR, DRAWS = 20, 8
L = pc.NMAX + 1


class AR(nn.Module):
    def __init__(s, d=256, layers=6):
        super().__init__()
        s.txt, s.col = nn.Linear(1024, d), nn.Linear(3, d)
        s.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, 4, 4 * d, 0.0, batch_first=True, norm_first=True), layers)
        s.out = nn.Linear(d, K * 7)
        with torch.no_grad():  # start each Gaussian at sigma e^-3 = 0.05 (Oklab L spans 1): at sigma 1 every draw left the gamut
            s.out.bias.view(K, 7)[:, 4:] = -3.0
            # and the means spread over the gamut (L 0.1-0.9, a/b +-0.1), not wherever a unit-scale init threw them
            s.out.weight.mul_(0.1)
            s.out.bias.view(K, 7)[:, 1:4] = torch.rand(K, 3) * torch.tensor([0.8, 0.2, 0.2]) + torch.tensor([0.1, -0.1, -0.1])
        s.register_buffer("causal", torch.triu(torch.ones(L, L, dtype=torch.bool), 1), persistent=False)

    def forward(s, v, seq, n):
        """v (b, 1024), seq (b, 32, 3) Oklab in order, n (b,) length -> mixture params for each next colour, (b, 33, ...)"""
        x = torch.cat([s.txt(v)[:, None], s.col(seq)], 1)
        pad = torch.arange(L)[None] > n[:, None]  # token j > n is past the palette
        h = s.enc(x, mask=s.causal, src_key_padding_mask=pad)
        o = s.out(h).view(len(v), L, K, 7)
        return o[..., 0].log_softmax(-1), o[..., 1:4], o[..., 4:7].clamp(-7, 1)

    def nll(s, v, seq, n):
        lp, mu, ls = s(v, seq, n)
        tgt = seq  # position j (the caption at 0, then c1 ..) predicts seq[j]
        lp, mu, ls = lp[:, :pc.NMAX], mu[:, :pc.NMAX], ls[:, :pc.NMAX]
        g = (-0.5 * ((tgt[:, :, None] - mu) / ls.exp()) ** 2 - ls - 0.5 * math.log(2 * math.pi)).sum(-1)
        ll = torch.logsumexp(lp + g, -1)
        live = torch.arange(pc.NMAX)[None] < n[:, None]
        return -(ll * live).sum() / live.sum()

    @torch.no_grad()
    def sample(s, v, given, k, n, temp=1.0):
        """given (b, 32, 3) with its first k[j] rows real -> (b, 32, 3) whose rows k .. n-1 are drawn."""
        seq = given.clone()
        for j in range(int(k.min()), int(n.max())):
            lp, mu, ls = s(v, seq, torch.full_like(n, j))
            c = torch.distributions.Categorical(logits=lp[:, j] / temp).sample()
            ar = torch.arange(len(v))
            draw = mu[ar, j, c] + ls[ar, j, c].exp() * temp * torch.randn_like(mu[ar, j, c])
            fill = (j >= k) & (j < n)
            seq[fill, j] = draw[fill]
        return seq


def main():
    torch.set_num_threads(int(os.environ.get("THREADS", "10")))
    pal, n, v = pc.load()
    rng = np.random.default_rng(0)
    perm = rng.permutation(len(pal))
    te, tr = perm[:pc.HOLD], perm[pc.HOLD:]
    vt = torch.from_numpy(v.astype(np.float32))
    vt = vt / vt.norm(dim=1, keepdim=True)
    # the same held-out palettes, ks and given/missing split as palette_complete, so the numbers compare
    erng = np.random.default_rng(1)
    eks = np.array([erng.integers(0, n[i]) for i in te])
    eg, egm, em, emm, enq = pc.split(pal[te], n[te], np.random.default_rng(2), eks)
    nbr = tr[(vt[te] @ vt[tr].T).topk(NBR, 1).indices.numpy()]  # (HOLD, NBR) the captions' nearest training palettes
    nn_idx = nbr[:, 0]
    base_nn = pc.matched(torch.from_numpy(pal[nn_idx]), em, enq, n[nn_idx]).numpy()

    def near(cols, nb=nbr):
        """-> per row, the matched distance of its missing colours COLS to the nearest of its caption's NBR
        neighbours' palettes: is this a palette an image with that caption has, if not this image's own"""
        return np.min([pc.matched(cols, torch.from_numpy(pal[nb[:, j]]), enq, n[nb[:, j]]).numpy()
                       for j in range(NBR)], 0)
    near_true = near(em)  # what the true palette scores, the bar for a plausible one
    # the same against another row's caption neighbours: plausible minus this is what the caption buys; a model
    # that ignores its caption draws palettes as near another caption's as its own
    nbr_shuf = np.roll(nbr, 1, 0)
    true_full = torch.from_numpy(pal[te])
    st_true = ge.palette_stats(true_full, n[te]).mean(0)
    # coverage baseline: the best of the 8 nearest captions' palettes, as the model gets the best of 8 draws
    cov_nn = np.min([pc.matched(torch.from_numpy(pal[nbr[:, j]]), em, enq, n[nbr[:, j]]).numpy()
                     for j in range(DRAWS)], 0)
    frac = eks / n[te]
    buckets = [("k=0", frac == 0), ("<=1/2", (frac > 0) & (frac <= 0.5)), (">1/2", frac > 0.5)]
    ek, en = torch.from_numpy(eks), torch.from_numpy(n[te])

    def chroma(x, mask):
        c = x[..., 1:].norm(dim=-1)
        return float((c * mask).sum() / mask.sum())

    net = AR()
    opt = torch.optim.AdamW(net.parameters(), 3e-4, weight_decay=0.01)
    os.makedirs(OUT, exist_ok=True)
    state = {"step": 0, "train_s": 0.0, "best": 1e9, "next_eval": 0.0, "next_save": 1800.0}
    if os.path.exists(f"{OUT}/last.pt"):
        ck = torch.load(f"{OUT}/last.pt")
        net.load_state_dict(ck["net"]); opt.load_state_dict(ck["opt"]); state = ck["state"]
        print(f"resumed at step {state['step']}", flush=True)

    def save(name):
        torch.save({"net": net.state_dict(), "opt": opt.state_dict(), "state": state}, f"{OUT}/{name}.tmp")
        os.replace(f"{OUT}/{name}.tmp", f"{OUT}/{name}.pt")

    def evaluate():
        net.eval()
        torch.manual_seed(0)
        gots, dr = [], []
        for d in range(DRAWS):
            drawn = torch.cat([net.sample(vt[te][i:i + 500], eg[i:i + 500], ek[i:i + 500], en[i:i + 500], temp=TEMP)
                               for i in range(0, pc.HOLD, 500)])
            drawn = oklab(from_oklab(drawn))
            # the drawn rows k .. n-1, moved to the front so `matched` reads them as the n - k candidates
            c = torch.zeros_like(drawn)
            for j in range(len(drawn)):
                c[j, :int(enq[j])] = drawn[j, int(ek[j]):int(en[j])]
            dr.append(c)
            gots.append(pc.matched(c, em, enq).numpy())
            if d == 0:
                cand, got = c, gots[0]
        cov = np.min(gots, 0)
        plaus, shuf = near(cand), near(cand, nbr_shuf)
        full = eg.clone()  # the given colours plus draw 0's, the palette a draw would hand the generator
        for j in range(len(full)):
            full[j, int(ek[j]):int(en[j])] = cand[j, :int(enq[j])]
        st = ge.palette_stats(full, n[te]).mean(0)
        gam = ge.out_of_gamut(torch.cat([cand[j, :int(enq[j])] for j in range(len(cand))]))
        # spread between draws of one row (the first 500 rows, draws 0-3): falling towards 0 is a collapse onto one
        # palette a caption, the failure a sampler has where a mean predictor blurs
        spread = np.mean([pc.matched(dr[a][:500], dr[b][:500], enq[:500]).numpy().mean()
                          for a in range(4) for b in range(a + 1, 4)])
        with torch.no_grad():
            ho = float(net.nll(vt[te], torch.from_numpy(pal[te]), en))
        net.train()
        qm = (torch.arange(pc.NMAX)[None] < enq[:, None]).float()
        print(f"EVAL step {state['step']} {state['train_s'] / 3600:.2f} h  held-out nll {ho:.3f}  matched Oklab "
              f"distance, sampled | caption-NN palette:  " + "   ".join(
                  f"{nm} {got[b].mean():.4f} | {base_nn[b].mean():.4f}" for nm, b in buckets)
              + f"   all {got.mean():.4f}   chroma drawn {chroma(cand, qm):.4f} true {chroma(em, qm):.4f}"
              f"   plausible (to the nearest of {NBR} caption neighbours' palettes) {plaus.mean():.4f} | true "
              f"{near_true.mean():.4f} | another caption's {shuf.mean():.4f}   draw-to-draw spread {spread:.4f}"
              f"   near-duplicate share {st[0]:.3f} | true {st_true[0]:.3f}   L range {st[1]:.3f} | {st_true[1]:.3f}"
              f"   chroma (whole palette) {st[2]:.4f} | {st_true[2]:.4f}   out of gamut {gam:.4f}   coverage (best of {DRAWS} draws) {cov.mean():.4f} | best of {DRAWS} "
              f"neighbours {cov_nn.mean():.4f}", flush=True)
        return ho

    trng = np.random.default_rng(3 + state["step"])
    t0 = time.time()
    while state["train_s"] < MAX_H * 3600:
        if state["train_s"] >= state["next_eval"]:
            e = evaluate()
            # an eval is ~18 min of CPU: counted as train time it pushed the clock past the next eval, and step 2064
            # re-scored step 2063's weights
            t0 = time.time()
            state["next_eval"] = state["train_s"] + EVAL_S
            if e < state["best"]:
                state["best"] = e
                save("best")
        idx = trng.choice(tr, 256)
        seq = np.zeros((256, pc.NMAX, 3), np.float32)
        for j, i in enumerate(idx):
            seq[j, :n[i]] = pal[i, trng.permutation(n[i])]
        loss = net.nll(vt[idx], torch.from_numpy(seq), torch.from_numpy(n[idx]))
        opt.zero_grad(); loss.backward(); opt.step()
        state["step"] += 1
        now = time.time(); state["train_s"] += now - t0; t0 = now
        if state["step"] % 200 == 0:  # held-out beside train, ~1 s: an overfit shows here before the next eval
            with torch.no_grad():
                net.eval()
                ho = float(net.nll(vt[te], torch.from_numpy(pal[te]), en))
                net.train()
            print(f"step {state['step']} {state['train_s'] / 3600:.2f} h nll {loss.item():.4f} held-out {ho:.4f}",
                  flush=True)
        if state["train_s"] >= state["next_save"]:
            save("last"); state["next_save"] += 1800
    evaluate(); save("last")
    print("PALAR DONE", flush=True)


if __name__ == "__main__":
    main()
