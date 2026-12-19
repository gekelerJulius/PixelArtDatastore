"""todo/192: palette completion. From a real palette, keep a random k of its n colours plus the caption's emb_text
vector, and predict the n - k missing ones. k = 0 is the zero-shot palette, so one model is both.

A set transformer: one token for the caption, one per given colour, one learned query per missing colour (DETR's
slots). The loss Hungarian-matches the predictions to the missing colours in Oklab, since a palette has no order,
and is the matched Euclidean distance, which is also the yardstick (Oklab 0.06 is colour.SOFT, the step under which
two neighbours read as a ramp).

The eval holds out 4,000 palettes at a fixed k each and reports the mean matched distance by the fraction given,
against two baselines that each pick their best n - k of a full palette by rectangular matching, which flatters them:
the caption's nearest emb_text neighbour's palette, and this model's own k = 0 palette (the value of the given
colours). CPU only, beside the card's job:
  taskset -c 8-19 nice -n 19 ionice -c 3 env -u PYTHONPATH PYTHONPATH=. .venv/bin/python probes/palette_complete.py"""
import os
import time

import numpy as np
import torch
import torch.nn as nn

OUT = os.environ.get("OUT", "scratchpad/palette_complete")
SAMPLE = int(os.environ.get("SAMPLE", "1"))  # 1 in SAMPLE ids; 1 is all ~150k gated palettes with a caption vector
MAX_H = float(os.environ.get("MAX_H", "3"))
EVAL_S = float(os.environ.get("EVAL_S", "900"))
NMAX, HOLD = 32, int(os.environ.get("HOLD", "4000"))


def load():
    """-> (N, 32, 3) Oklab palettes zero-padded, (N,) counts, (N, 1024) fp16 caption vectors. Opaque colours only:
    `true_palette` is RGBA and alpha 0 is not a colour (transparency belongs to the model as an index, not here)."""
    f = f"{OUT}/data.npz"
    if os.path.exists(f):
        z = np.load(f)
        return z["pal"], z["n"], z["v"]
    from pad import db, pg
    from pad.gen.colour import oklab
    c = db.connect()
    # named cursor: an unnamed one buffers the whole result set (CLAUDE.md, vector tables)
    cur = c.cursor("palcomp")
    cur.itersize = 20000
    cur.execute(f"""SELECT s.true_palette, t.v FROM images i JOIN image_side s ON s.image_id = i.id
        JOIN emb_text t ON t.image_id = i.id WHERE i.state = 'live' AND {pg.gate_sql()}
        AND i.true_colors BETWEEN 3 AND 32 AND i.id % {SAMPLE} = 0""")
    pals, ns, vs = [], [], []
    for k, (tp, v) in enumerate(cur):
        cols = [int(h[1:], 16) for h in tp]
        rgb = [((x >> 24) & 255, (x >> 16) & 255, (x >> 8) & 255) for x in cols if x & 255 == 255]
        if len(rgb) < 3:
            continue
        p = np.zeros((NMAX, 3), np.float32)
        p[:len(rgb)] = oklab(torch.tensor(rgb, dtype=torch.float32) / 127.5 - 1).numpy()
        pals.append(p); ns.append(len(rgb)); vs.append(np.asarray(v.to_numpy() if hasattr(v, "to_numpy") else v, np.float16))
        if k % 50000 == 0:
            print(f"loaded {k}", flush=True)
    os.makedirs(OUT, exist_ok=True)
    pal, n, v = np.stack(pals), np.array(ns), np.stack(vs)
    np.savez(f, pal=pal, n=n, v=v)
    return pal, n, v


class Net(nn.Module):
    def __init__(s, d=256, layers=4):
        super().__init__()
        s.txt, s.col = nn.Linear(1024, d), nn.Linear(3, d)
        s.slot = nn.Parameter(torch.randn(NMAX, d) * 0.02)  # one learned query per missing colour, as DETR's
        s.kind = nn.Parameter(torch.randn(3, d) * 0.02)    # caption / given / query
        s.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, 4, 4 * d, 0.0, batch_first=True, norm_first=True), layers)
        s.out = nn.Linear(d, 3)

    def forward(s, v, given, gmask, nq):
        """v (b, 1024), given (b, 32, 3) Oklab with gmask (b, 32) True where real, nq (b,) queries -> (b, 32, 3)."""
        b = len(v)
        qmask = torch.arange(NMAX)[None] < nq[:, None]
        x = torch.cat([(s.txt(v) + s.kind[0])[:, None], s.col(given) + s.kind[1], s.slot.expand(b, -1, -1) + s.kind[2]], 1)
        pad = ~torch.cat([torch.ones(b, 1, dtype=torch.bool), gmask, qmask], 1)
        return s.out(s.enc(x, src_key_padding_mask=pad)[:, 1 + NMAX:])


def split(pal, n, rng, ks=None):
    """-> given, gmask, missing, mmask, nq for a batch; k uniform in [0, n - 1] unless KS fixes it."""
    b = len(pal)
    given, missing = np.zeros_like(pal), np.zeros_like(pal)
    gmask, mmask = np.zeros((b, NMAX), bool), np.zeros((b, NMAX), bool)
    nq = np.zeros(b, np.int64)
    for j in range(b):
        p = pal[j, rng.permutation(n[j])]
        k = rng.integers(0, n[j]) if ks is None else ks[j]
        given[j, :k], gmask[j, :k] = p[:k], True
        missing[j, :n[j] - k], mmask[j, :n[j] - k] = p[k:], True
        nq[j] = n[j] - k
    return (torch.from_numpy(given), torch.from_numpy(gmask), torch.from_numpy(missing), torch.from_numpy(mmask),
            torch.from_numpy(nq))


from pad.gen.evaluate import matched  # noqa: E402,F401  moved; palette_ar reads it as pc.matched


def main():
    torch.set_num_threads(int(os.environ.get("THREADS", "10")))
    pal, n, v = load()
    print(f"{len(pal)} palettes, colours p50 {np.median(n):.0f}", flush=True)
    rng = np.random.default_rng(0)
    perm = rng.permutation(len(pal))
    te, tr = perm[:HOLD], perm[HOLD:]
    vt = torch.from_numpy(v.astype(np.float32))
    vt = vt / vt.norm(dim=1, keepdim=True)
    erng = np.random.default_rng(1)
    eks = np.array([erng.integers(0, n[i]) for i in te])
    eg, egm, em, emm, enq = split(pal[te], n[te], np.random.default_rng(2), eks)
    # baseline: the caption's nearest training neighbour's whole palette
    nn_idx = tr[(vt[te] @ vt[tr].T).argmax(1).numpy()]
    base_nn = matched(torch.from_numpy(pal[nn_idx]), em, enq, n[nn_idx]).numpy()
    frac = eks / n[te]
    buckets = [("k=0", frac == 0), ("<=1/2", (frac > 0) & (frac <= 0.5)), (">1/2", frac > 0.5)]

    net = Net()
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
        with torch.no_grad():
            got = torch.cat([matched(net(vt[te][i:i + 500], eg[i:i + 500], egm[i:i + 500], enq[i:i + 500]),
                                     em[i:i + 500], enq[i:i + 500]) for i in range(0, HOLD, 500)]).numpy()
            nt = torch.from_numpy(n[te])
            z = torch.zeros_like(eg)
            zs = torch.cat([net(vt[te][i:i + 500], z[i:i + 500], torch.zeros_like(egm[i:i + 500]), nt[i:i + 500])
                            for i in range(0, HOLD, 500)])
            base0 = matched(zs, em, enq, nt).numpy()
        net.train()
        print(f"EVAL step {state['step']} {state['train_s'] / 3600:.2f} h  matched Oklab distance, model | own k=0 | "
              f"caption-NN palette:  " + "   ".join(f"{nm} {got[b].mean():.4f} | {base0[b].mean():.4f} | "
                                                   f"{base_nn[b].mean():.4f}" for nm, b in buckets)
              + f"   all {got.mean():.4f}", flush=True)
        return float(got.mean())

    trng = np.random.default_rng(3 + state["step"])
    t0 = time.time()
    while state["train_s"] < MAX_H * 3600:
        if state["train_s"] >= state["next_eval"]:
            e = evaluate()
            state["next_eval"] += EVAL_S
            if e < state["best"]:
                state["best"] = e
                save("best")
        idx = trng.choice(tr, 256)
        g, gm, m, mm, nq = split(pal[idx], n[idx], trng)
        loss = matched(net(vt[idx], g, gm, nq), m, nq).mean()
        opt.zero_grad(); loss.backward(); opt.step()
        state["step"] += 1
        now = time.time(); state["train_s"] += now - t0; t0 = now
        if state["step"] % 200 == 0:
            print(f"step {state['step']} {state['train_s'] / 3600:.2f} h loss {loss.item():.4f}", flush=True)
        if state["train_s"] >= state["next_save"]:
            save("last"); state["next_save"] += 1800
    evaluate(); save("last")
    print("PALCOMP DONE", flush=True)


if __name__ == "__main__":
    main()
