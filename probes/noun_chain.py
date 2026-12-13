"""Does the noun head rank better if it commits to a noun and re-reads the rest?
(owner, 2026-10-11, entry 140: pick the likeliest noun, hold it true, pick the
next under that assumption.)

That is a classifier chain, and its cheapest form needs no new model: the head
(`content_heads.py`, one logit per noun off the stored vector) plus a noun x
noun bias,

    logit(j | image, committed S) = z_j + sum over k in S of B[k, j]

B is fit by teacher forcing on the head's own training captions - a random
subset of a caption's nouns is "committed" and the rest are the target - so it
holds exactly what a chain can add to the head: how nouns keep company in the
captions, beyond what the vector already says. That is also the mechanism of an
invented noun (a knight, so a sword), which is why the ruler is the owner's
chips and not the caption label.

Arms, all scored on `content_chips.judged`, paired against the head alone, by
same-noun pairs (one noun across images: what a filter thresholds) and by
`within` (one image's own list: what a chain is meant to improve):

* **oracle first / oracle all** - commit one, or every, *other* noun the owner
  marked present. No decoder does better than the truth, so if these do not
  beat the head the chain is dead and greedy against beam is not a question.
* **greedy k** - commit the top k in turn (the owner's proposal).
* **beam k** - the same over BEAM partial sets, each noun's score averaged
  over the beams by their probability: a wrong first pick is one beam, not
  the answer.
* **suppress** - the same B fit with no positive entry: a commitment can push
  a noun down (blade under sword) and never pull one in (shield).

    taskset -c 8-19 env -u PYTHONPATH PYTHONPATH=. PAD_DEVICE=cpu OMP_NUM_THREADS=12 \\
        .venv/bin/python probes/noun_chain.py
"""
import sys
import time
from pathlib import Path

import numpy as np

from pad import db as dbmod

sys.path.insert(0, str(Path(__file__).parent))
import content_chips as cc  # noqa: E402
import content_heads as ch  # noqa: E402

OUT = ch.HEADS.with_name("noun_chain.npz")
KS = (1, 3, 12)
BEAM = 4
EPOCHS, BATCH, LR = 40, 4096, 0.02
LAMS = (1e-5, 1e-4, 1e-3, 1e-2)


def fit(Z, Y, lam, suppress=False):
    """(B [|V|, |V|] with a zero diagonal, held-out loss with it, and without).
    Adam over (logits, caption nouns), each row committing a random share of
    its own nouns; the last `content_heads.HELD` of the rows, which the head
    was not fit on either, are the held-out loss `lam` is chosen by.

    The penalty is not optional. A pair that never shares a caption has a
    gradient of one sign and no floor, and Adam moves every such entry a full
    step whatever its size: the first fit (no penalty, 352 steps) put four
    million entries at the -0.7 its step budget allowed, and "the owner's own
    present nouns, committed" then read -0.086 against the head alone."""
    import torch
    from pad import util
    torch.manual_seed(0)
    dev = util.device()
    cut, v = int(len(Y) * (1 - ch.HELD)), Y.shape[1]
    B = torch.zeros(v, v, requires_grad=True, device=dev)
    opt = torch.optim.Adam([B], lr=LR)
    steps = EPOCHS * -(-cut // BATCH)
    sched = torch.optim.lr_scheduler.LinearLR(opt, 1.0, 0.0, steps)
    eye = torch.eye(v, dtype=torch.bool, device=dev)
    Zt, Yt = torch.from_numpy(Z), torch.from_numpy(Y)

    def loss(ix, g=None):
        """Summed over nouns, so `lam` weighs one entry against one caption."""
        y, z = Yt[ix].to(dev), Zt[ix].to(dev)
        s = y * (torch.rand(y.shape, generator=g).to(dev) < torch.rand(len(ix), 1, generator=g).to(dev))
        f = torch.nn.functional.binary_cross_entropy_with_logits   # fp32: BCE refuses autocast
        return (f(z + s @ B.masked_fill(eye, 0), y, weight=1 - s, reduction="sum") / len(ix),
                f(z, y, weight=1 - s, reduction="sum") / len(ix))

    t0 = time.time()
    for e in range(EPOCHS):
        for ix in torch.randperm(cut).split(BATCH):
            opt.zero_grad()
            (loss(ix)[0] + lam * B.pow(2).sum()).backward()
            opt.step()
            sched.step()
            if suppress:
                B.data.clamp_(max=0)
    with torch.no_grad():
        g = torch.Generator().manual_seed(0)      # the same commitments for every fit
        got = [loss(ix, g) for ix in torch.arange(cut, len(Y)).split(BATCH)]
        n = [len(ix) for ix in torch.arange(cut, len(Y)).split(BATCH)]
        held, base = (float(sum(a[k] * m for a, m in zip(got, n)) / sum(n)) for k in (0, 1))
    print(f"    lam {lam:g}{' suppress' if suppress else ''}: held-out loss {held:.4f} against the head's"
          f" {base:.4f}, |B| > 0.5 on {int((B.abs() > 0.5).sum()):,} entries ({time.time() - t0:.0f}s on {dev})",
          flush=True)
    return B.detach().masked_fill(eye, 0).cpu().numpy(), held, base


def calib(Z, Y):
    """Per-noun offset that makes the head's mean probability the noun's rate
    in the captions, by bisection. The head's biases never arrived: 300 Adam
    steps at 1e-2 from zero travel at most 3.0 and a noun in 0.4% of captions
    needs -5.5, so it reads 241.8 summed loss a caption where its own logits
    shifted read a fraction of that. Per-noun rulers (AUC, same-noun pairs)
    cannot see an offset; an argmax across nouns, which a chain starts with,
    can - and a B fit on the raw logits spends itself repairing it, every
    commitment pushing all 2,000 nouns down."""
    import torch
    from pad import util
    dev = util.device()
    # a batch at a time: llama-swap keeps ~10 GB of the card with the pipeline stopped
    Zt, rate = torch.from_numpy(Z), torch.from_numpy(Y.mean(0)).to(dev)
    lo, hi = torch.full_like(rate, -20), torch.full_like(rate, 20)
    for _ in range(30):
        mid = (lo + hi) / 2
        over = torch.cat([torch.sigmoid(z.to(dev) + mid).sum(0, keepdim=True) for z in Zt.split(BATCH)]).sum(0) / len(Zt) > rate
        lo, hi = torch.where(over, lo, mid), torch.where(over, mid, hi)
    return ((lo + hi) / 2).cpu().numpy()


def greedy(z, B, k):
    """Every noun's logit after committing the top `k` in turn; a committed
    noun keeps the logit it was picked at."""
    adj, out, free = z.astype(np.float64).copy(), np.empty(len(z)), np.ones(len(z), bool)
    for _ in range(k):
        j = int(np.where(free, adj, -np.inf).argmax())
        out[j], free[j] = adj[j], False
        adj += B[j]
    out[free] = adj[free]
    return out


def beam(z, B, k, width=BEAM):
    """`greedy` over the `width` likeliest committed sets, averaged by each
    set's probability under the chain."""
    beams = {(): 0.0}
    for _ in range(k):
        nxt = {}
        for s, lp in beams.items():
            adj = z + B[list(s)].sum(0)
            adj[list(s)] = -np.inf
            for j in np.argpartition(-adj, width)[:width]:
                nxt[tuple(sorted(s + (int(j),)))] = lp - np.logaddexp(0, -adj[j])   # log sigmoid
        beams = dict(sorted(nxt.items(), key=lambda t: -t[1])[:width])
    lp = np.array(list(beams.values()))
    w = np.exp(lp - lp.max())
    return sum(a * (z + B[list(s)].sum(0)) for a, s in zip(w / w.sum(), beams))


def within(asked, cards, arm, boots=1000):
    """Share of one image's (present, absent) chip pairs the arm orders right,
    pooled, and its bootstrap over images: the list a chain is meant to
    improve, where `content_chips.pairs` compares a noun across images."""
    hit, tot = [], []
    for i, a in asked.items():
        sc = cards[i]["chain"][arm]
        P, N = [sc[n] for n, ok in a.items() if ok], [sc[n] for n, ok in a.items() if not ok]
        hit.append(sum((x > y) + 0.5 * (x == y) for x in P for y in N))
        tot.append(len(P) * len(N))
    hit, tot = np.array(hit), np.array(tot)
    ix = np.random.default_rng(0).integers(0, len(hit), (boots, len(hit)))   # the same images for every arm
    return hit.sum() / tot.sum(), hit[ix].sum(1) / tot[ix].sum(1)


def main():
    db = dbmod.connect()
    h = np.load(ch.HEADS)
    V = list(h["vocab"])
    col = {w: j for j, w in enumerate(V)}
    if OUT.exists():
        Bs = dict(np.load(OUT))
    else:
        X, Y, _ = ch.data(db, V, ch.N)
        Z = (X @ h["plain_W"] + h["plain_b"]).astype(np.float32)
        del X
        # ponytail: the head was fit on the first 90% of these rows, so its
        # logits there are in-sample and B's company terms come out a little
        # small; cross-fit the head if the chain turns out to be worth keeping
        cut = int(len(Y) * (1 - ch.HELD))
        c = calib(Z[:cut], Y[:cut])
        print(f"  the head's mean P over nouns {1 / (1 + np.exp(-Z[:cut])).mean():.4f} against the captions'"
              f" {Y[:cut].mean():.4f}; offset median {np.median(c):+.2f}, 5-95% {np.quantile(c, .05):+.2f}"
              f" to {np.quantile(c, .95):+.2f}", flush=True)
        Z += c
        print(f"  fit on {len(Z):,} captions", flush=True)
        fits = {lam: fit(Z, Y, lam) for lam in LAMS}
        lam = min(fits, key=lambda k: fits[k][1])
        Bs = {"chain": fits[lam][0], "suppress": fit(Z, Y, lam, True)[0], "offset": c}
        np.savez(OUT, **Bs)
    off = Bs.pop("offset")
    for name, B in Bs.items():
        top = np.dstack(np.unravel_index(np.argsort(B, None), B.shape))[0]
        print(f"  {name}: " + ", ".join(f"{V[a]}>{V[b]} {B[a, b]:+.1f}" for a, b in top[:8]) + " ... "
              + ", ".join(f"{V[a]}>{V[b]} {B[a, b]:+.1f}" for a, b in top[-8:]))

    rows = [r for r in cc.judged(db) if r[1] in col]
    cc.heads(db, rows)
    db.rollback()
    rows = [r for r in rows if "heads" in r[3]]
    cards = {i: c for i, _, _, c in rows}
    asked = {}
    for i, n, ok, _ in rows:
        asked.setdefault(i, {})[n] = ok
    print(f"{len(rows):,} chips on {len(cards):,} images, {sum(r[2] for r in rows):,} present", flush=True)
    first = []
    for i, c in cards.items():
        z = np.asarray(c["heads"]["plain"], np.float64) + off
        ns = list(asked[i])
        js = [col[n] for n in ns]
        yes = [col[n] for n in ns if asked[i][n]]
        if V[int(z.argmax())] in asked[i]:
            first.append(asked[i][V[int(z.argmax())]])
        # same-noun pairs cannot see the offset, so this row is content_chips' head:plain
        # ...but an image's own list does, so the head as stored is its own row there
        s = c["chain"] = {"head": dict(zip(ns, z[js])), "head, no offset": dict(zip(ns, (z - off)[js]))}
        for name, B in Bs.items():
            for k in KS:
                s[f"{name} greedy {k}"] = dict(zip(ns, greedy(z, B, k)[js]))
                s[f"{name} beam {k}"] = dict(zip(ns, beam(z, B, k)[js]))
            one, every = {}, {}
            for n, j in zip(ns, js):
                true = [t for t in yes if t != j]
                every[n] = z[j] + B[true, j].sum()
                one[n] = z[j] + (B[max(true, key=lambda t: z[t]), j] if true else 0.0)
            s[f"{name} oracle first"], s[f"{name} oracle all"] = one, every
    k, n = sum(first), len(first)
    from pad import util
    print(f"the head's top noun is a chip on {n} images and present on {k}: {k / n:.3f}"
          " [{:.3f}, {:.3f}]".format(*util.ci(k, n)))
    wb = {}
    print(f"{'arm':26s} within-image pairs           against the head, paired")
    for arm in next(iter(cards.values()))["chain"]:
        v, wb[arm] = within(asked, cards, arm)
        d = wb[arm] - wb["head"]
        print(f"{arm:26s} {v:.4f}" + ("" if arm == "head" else
              "   {:+.4f} [{:+.4f}, {:+.4f}]".format(v - within(asked, cards, "head")[0], *np.percentile(d, [2.5, 97.5]))),
              flush=True)
    for name in Bs:
        print("  beam over greedy, within-image: " + ", ".join(
            "{} {} {:+.4f} [{:+.4f}, {:+.4f}]".format(name, k, np.mean(d), *np.percentile(d, [2.5, 97.5]))
            for k in KS for d in [wb[f"{name} beam {k}"] - wb[f"{name} greedy {k}"]]))
    d = wb["chain beam 3"] - wb["suppress beam 3"]
    print("  chain over suppress, beam 3, within-image: {:+.4f} [{:+.4f}, {:+.4f}]".format(
        np.mean(d), *np.percentile(d, [2.5, 97.5])))
    # the offset costs the list more than any chain on top of it wins back
    for arm in ("chain beam 3", "chain oracle all"):
        d = wb[arm] - wb["head, no offset"]
        print("  {} against the head with no offset, within-image: {:+.4f} [{:+.4f}, {:+.4f}]".format(
            arm, np.mean(d), *np.percentile(d, [2.5, 97.5])))
    lo, hi = np.percentile(wb["head"], [2.5, 97.5])
    print(f"  head within-image [95%]: [{lo:.4f}, {hi:.4f}] on {sum(1 for a in asked.values() if 0 < sum(a.values()) < len(a))} images with both")
    boot = {}
    print(f"{'arm':26s} same-noun pairs [95%]        against the head, paired")
    for arm in next(iter(cards.values()))["chain"]:
        v, k, lo, hi, boot[arm] = cc.pairs(rows, lambda n, c, a=arm: float(c["chain"][a][n]))
        d = boot[arm] - boot["head"]
        print(f"{arm:26s} {v:.4f} [{lo:.4f}, {hi:.4f}]" + ("" if arm == "head" else
              "   {:+.4f} [{:+.4f}, {:+.4f}]".format(np.nanmean(d), *np.nanpercentile(d, [2.5, 97.5]))),
              flush=True)


    return asked, cards


if __name__ == "__main__":
    main()
