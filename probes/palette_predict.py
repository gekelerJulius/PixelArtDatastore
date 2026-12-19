"""Can a prompt predict a pixel-art palette? (TODO 180, palette-conditioned Iris.) Off-the-shelf text-to-palette
models (Text2Colors, PaletteLab, CyberAgent text2palette) are trained on ~10k five-colour design palettes, not on
16-128 colour ramps, so the question is asked of our own captions.

Input is the stored caption vector (emb_text, Qwen3-Embedding - what a prompt is encoded with too), so nothing but
the targets reads a file. A palette is an image's alpha-masked colours weighted by pixel count, in Oklab x100 (~dE).
Every method emits K colours and is scored on held-out images by
  cover:   pixel-weighted distance from each true colour to its nearest predicted one (the error of repainting the
           real image in the predicted palette)
  foreign: mean distance from each predicted colour to its nearest true one (colours the image does not use)
against the floor (the image's own weighted k-means) and the best prompt-free answer (one global k-means palette).
`gap` is the share of global -> floor that a method closes on cover: what reading the prompt is worth. A random
image's palette is no baseline - on 3,000 images it covered at 10.9 against the global palette's 5.7, because a
spread of 16 generic colours repaints anything better than one artist's specific ramps."""
import os
import sys
from pathlib import Path

import numpy as np

K = 16
N = int(os.environ.get("N", 60000))
CACHE = Path(f"scratchpad/palette_predict_{N}.npz")


def palette(path, top=256):
    from PIL import Image
    a = np.asarray(Image.open(path).convert("RGBA"))  # P with a transparency index must go through RGBA
    px = a[a[..., 3] > 0][:, :3]  # alpha is not a colour
    if not len(px):
        return None
    u, n = np.unique(px.astype(np.uint32) @ np.array([65536, 256, 1], np.uint32), return_counts=True)
    o = np.argsort(-n)[:top]
    rgb = np.stack([u[o] >> 16, (u[o] >> 8) & 255, u[o] & 255], 1)
    return rgb.astype(np.uint8), (n[o] / n[o].sum()).astype(np.float32)


def lab(rgb):
    import torch

    from probes.pixcolor import oklab
    return (oklab(torch.from_numpy(rgb.astype(np.float32) / 127.5 - 1)) * 100).numpy()


def build():
    from pad import db, dupes, pg, util
    conn = db.connect()
    ids = [r[0] for r in conn.execute(
        f"SELECT id FROM images TABLESAMPLE SYSTEM (20) REPEATABLE (0) WHERE {pg.LIVE} AND {pg.gate_sql()}"
        f" AND text_at IS NOT NULL LIMIT {N}").fetchall()]
    paths = dict(conn.execute(f"SELECT id, COALESCE(clean_path, path) FROM images WHERE id IN ({','.join(map(str, ids))})").fetchall())
    vid, V = dupes.vectors(conn, "emb_text", device="cpu", where=f"image_id IN ({','.join(map(str, ids))})")
    conn.close()
    V = dict(zip(vid, V.float().numpy()))
    keep, vec, cols, ws, off = [], [], [], [], [0]
    for k, (i, p) in enumerate(zip(ids, util.tmap(lambda i: _safe(paths[i]), ids, workers=12))):
        if p is not None and i in V:
            keep.append(i); vec.append(V[i]); cols.append(lab(p[0])); ws.append(p[1]); off.append(off[-1] + len(p[1]))
        if k % 5000 == 0:
            print("palettes", k, len(ids), flush=True)
    np.savez(CACHE, ids=keep, vec=np.stack(vec).astype(np.float16), col=np.concatenate(cols), w=np.concatenate(ws), off=off)


def _safe(path):
    try:
        return palette(path)
    except Exception:  # an unreadable file is not this probe's question
        return None


def kmeans(c, w, k=K):
    from sklearn.cluster import KMeans
    if len(c) <= k:
        return np.concatenate([c, np.repeat(c[:1], k - len(c), 0)])
    return KMeans(k, n_init=1, random_state=0).fit(c, sample_weight=w).cluster_centers_


def score(P, c, w):
    d = np.linalg.norm(c[:, None] - P[None], axis=-1)
    return float((w * d.min(1)).sum()), float(d.min(0).mean())


def main():
    import torch
    if not CACHE.exists():
        build()
    z = np.load(CACHE)
    vec, col, w, off = z["vec"].astype(np.float32), z["col"], z["w"], z["off"]
    n = len(vec)
    get = lambda i: (col[off[i]:off[i + 1]], w[off[i]:off[i + 1]])  # noqa: E731
    rng = np.random.default_rng(0)
    perm = rng.permutation(n)
    te, tr = perm[:2000], perm[2000:]
    print(f"{n} images, {len(tr)} train, {len(te)} held out; true colours p50 {int(np.median(np.diff(off)))} (top 256 kept)")

    oracle = {i: kmeans(*get(i)) for i in te}
    pool = rng.choice(tr, min(4000, len(tr)), replace=False)  # chance and the global palette need only a sample of train
    floor = {i: kmeans(*get(i)) for i in pool}
    allc = np.concatenate([get(i)[0] for i in pool]); allw = np.concatenate([get(i)[1] for i in pool]) / len(pool)
    glob = kmeans(allc, allw)

    # nearest training caption's palette: always a real artist's palette, the bar a learned head has to clear
    T = torch.from_numpy(vec[tr]); Q = torch.from_numpy(vec[te])
    nn_ = tr[(Q @ T.T).argmax(1).numpy()]

    # a set head: K Oklab colours from the caption vector, trained on cover + foreign directly. The min over slots
    # lets different slots take different modes, where a plain regression would average a sunset into brown.
    torch.manual_seed(0)
    net = torch.nn.Sequential(torch.nn.Linear(vec.shape[1], 1024), torch.nn.GELU(), torch.nn.Linear(1024, 1024),
                              torch.nn.GELU(), torch.nn.Linear(1024, K * 3))
    with torch.no_grad():
        net[-1].bias.copy_(torch.from_numpy(glob.astype(np.float32)).reshape(-1)); net[-1].weight.mul_(0.01)
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-4)
    tc = [torch.from_numpy(get(i)[0]) for i in range(n)]; tw = [torch.from_numpy(get(i)[1]) for i in range(n)]
    for ep in range(int(os.environ.get("EPOCHS", 8))):
        rng.shuffle(tr); tot = 0
        for b in range(0, len(tr) - 255, 256):
            idx = tr[b:b + 256]
            P = net(torch.from_numpy(vec[idx])).view(-1, K, 3)
            loss = 0
            for j, i in enumerate(idx):
                d = torch.cdist(tc[i], P[j])
                loss = loss + (tw[i] * d.min(1).values).sum() + d.min(0).values.mean()
            loss = loss / len(idx)
            opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item()
        print(f"epoch {ep} train loss {tot / (len(tr) // 256):.2f}", flush=True)
    with torch.no_grad():
        learned = net(Q).view(-1, K, 3).numpy()

    arms = {"floor (own k-means)": lambda j, i: oracle[i], "global palette": lambda j, i: glob,
            "random train image": lambda j, i: floor[pool[j % len(pool)]],
            "nearest caption": lambda j, i: kmeans(*get(nn_[j])), "learned head": lambda j, i: learned[j]}
    res = {}
    for name, f in arms.items():
        s = np.array([score(f(j, i), *get(i)) for j, i in enumerate(te)])
        res[name] = s
    lo, hi = res["floor (own k-means)"][:, 0].mean(), res["global palette"][:, 0].mean()
    for name, s in res.items():
        b = rng.integers(0, len(s), (1000, len(s)))
        gap = ((hi - s[b, 0].mean(1)) / (hi - lo))
        print(f"{name:22s} cover {s[:, 0].mean():6.2f}  foreign {s[:, 1].mean():6.2f}  gap {gap.mean():+.3f}"
              f" [{np.percentile(gap, 2.5):+.3f}, {np.percentile(gap, 97.5):+.3f}]")
    np.savez("scratchpad/palette_predict_out.npz", te=te, nn=nn_, learned=learned, glob=glob)


if __name__ == "__main__":
    main()
