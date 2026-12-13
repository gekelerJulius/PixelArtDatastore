"""How well does the caption the one model trains on describe the pixels it trains on? (todo/219, caption following;
owner 2026-12-12)

data v3's text for a row is its source image's: the SigLIP2 image vector of the whole source (one_data) and the
segments of that source's captions (v3_side), composed per visit by Data.caption. Four in five rows are 128 px windows
of a larger source, so a window is captioned as the whole picture it was cut from. Here held rows (whole images and
windows apart) are rendered as the model sees them and put through SigLIP2's image tower, and each text variant is
scored against that crop: mean cos, and the share whose own text ranks first / in the top 5 among the N rows' texts
(follow(), as the eval's real_follow_* reads it). Variants: each part alone (title, view, desc, tags, author; rows
that have it), the composed caption as trained (KEEP), every part, title + view as one string through the text
tower (rather than an average of segment vectors), and the source's image vector (what the image-vector rows see).
--show K prints K rows' texts beside a sheet of their crops.

    taskset -c 8-19 env -u PYTHONPATH HF_HUB_OFFLINE=1 .venv/bin/python probes/palette/v3_cap_quality.py [--n 512] [--show 16]
"""
import argparse
import sys

import numpy as np
import torch
from torch.nn import functional as F

sys.path[:0] = [".", "probes/palette"]
from pad.gen import one3 as O  # noqa: E402
from v3_side import PARTS  # noqa: E402

ROOT = "scratchpad/v3"


def score(V, T):
    """V (n, d) crop vectors, T (n, d) texts (zero rows: no text, left out) -> (rows, cos, top1, top5)"""
    has = np.abs(T).sum(1) > 0
    if has.sum() < 10:
        return int(has.sum()), np.nan, np.nan, np.nan
    S = V[has] @ T[has].T
    rank = (S > S.diagonal()[:, None]).sum(1)
    return int(has.sum()), float(S.diagonal().mean()), float((rank == 0).mean()), float((rank < 5).mean())


def texts(D, rows):
    """-> per row {part: [strings]} rebuilt from the store as v3_side --prep built them (tags off the source vector)"""
    from pad import db
    from pad.gen import caption_match as cm
    ids = [int(i) for i in np.load(f"{ROOT}/ids.npy", mmap_mode="r")[rows]]
    conn = db.connect()
    q = lambda sql: dict(conn.execute(sql, (ids,)).fetchall())
    qw = q("SELECT image_id, text FROM captions WHERE model = 'qwen3-vl' AND image_id = ANY(?)")
    f2 = q("SELECT image_id, text FROM captions WHERE model = 'florence2' AND image_id = ANY(?)")
    au = q("SELECT image_id, meta->>'title' FROM image_side WHERE image_id = ANY(?)")
    conn.close()
    X = F.normalize(torch.from_numpy(D.sig[rows].astype(np.float32)), dim=-1).numpy()
    tg = cm.ranked_tags(X)
    out = []
    for i, t in zip(ids, tg):
        ps = (qw.get(i) or "").strip().split("\n\n")
        out.append({"title": ps[0].strip(), "view": [s.strip() for s in ps[1:] if s.strip()], "desc": f2.get(i),
                    "tags": t, "author": (au.get(i) or "").strip()})
    return out


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=512, help="held rows of each kind")
    ap.add_argument("--show", type=int, default=0)
    a = ap.parse_args()
    torch.set_num_threads(12)
    from transformers import AutoModel, AutoTokenizer

    from pad.gen.siglip import REPO, Sig
    D = O.Data(ROOT, "cpu")
    kind = np.load(f"{ROOT}/kind.npy", mmap_mode="r")
    rng = np.random.default_rng(0)
    cand = D.held[np.diff(D.tx["off"])[D.row_img[D.held]] > 0]
    sig_img = Sig("cpu")
    tm, tok = AutoModel.from_pretrained(REPO).text_model.eval(), AutoTokenizer.from_pretrained(REPO)

    def enc(strs):
        out = []
        for i in range(0, len(strs), 64):
            b = tok(strs[i:i + 64], padding="max_length", max_length=64, truncation=True, return_tensors="pt")
            out.append(F.normalize(tm(**b).pooler_output.float(), dim=-1))
        return torch.cat(out).numpy()

    for kn, kv in (("whole", 0), ("window", 1)):
        rows = np.sort(rng.choice(cand[kind[cand] == kv], a.n, replace=False))
        V = []
        for i in range(0, len(rows), 32):
            m, pal, *_ = D.batch(rows[i:i + 32], rng, flip=False)
            for j, r in enumerate(rows[i:i + 32]):
                rgba = O.render(m[j].numpy(), pal[j].numpy(), *(int(v) for v in D.ix[r][2:4]))[1]
                rgb = (rgba[..., :3] * (rgba[..., 3:] >= 128)).astype(np.float32)
                V.append(sig_img.vec(torch.from_numpy(rgb).permute(2, 0, 1) / 127.5 - 1, False).numpy())
        V = np.concatenate(V).reshape(len(rows), -1)
        V /= np.linalg.norm(V, axis=1, keepdims=True)
        var = {}
        for k, name in enumerate(PARTS):
            T = np.zeros_like(V)
            for j, r in enumerate(rows):
                u = D.row_img[r]
                sg, pt = D.tx["seg"][D.tx["off"][u]:D.tx["off"][u + 1]], D.tx["part"][D.tx["off"][u]:D.tx["off"][u + 1]]
                if (pt == k).any():
                    T[j] = D.tx["vecs"][sg[pt == k]].astype(np.float32).mean(0)
            var[name] = T
        nz = lambda T: T / np.maximum(np.linalg.norm(T, axis=1, keepdims=True), 1e-9)
        var = {k: nz(v) for k, v in var.items()}
        var["composed (KEEP)"] = D.caption(rows, np.random.default_rng(0)).numpy()
        var["every part"] = nz(sum(var[k] for k in PARTS))
        tx = texts(D, rows)
        var["title+view string"] = enc([" ".join([t["title"], *t["view"]]) for t in tx])
        var["source image vec"] = nz(D.sig[rows].astype(np.float32))
        lens = [len(tok(" ".join([t["title"], *t["view"]]))["input_ids"]) for t in tx]
        print(f"\n{kn}: {len(rows)} held rows; title+view tokens median {np.median(lens):.0f}, over 64 "
              f"{np.mean(np.array(lens) > 64):.2f}; crop vs source vector cos {float((V * var['source image vec']).sum(1).mean()):.3f}")
        print(f"{'text':>20} {'rows':>5} {'cos':>7} {'top1':>6} {'top5':>6}")
        for k, T in var.items():
            n, c, t1, t5 = score(V, T)
            print(f"{k:>20} {n:5d} {c:7.4f} {t1:6.3f} {t5:6.3f}")
        print(f"{'chance':>20} {'':5} {'':7} {1 / len(rows):6.3f} {5 / len(rows):6.3f}")
        if a.show:
            from PIL import Image
            sel = rng.choice(len(rows), a.show, replace=False)
            tiles = []
            for j in sel:
                m, pal, *_ = D.batch(rows[j:j + 1], rng, flip=False)
                im = O.render(m[0].numpy(), pal[0].numpy(), *(int(v) for v in D.ix[rows[j]][2:4]))[0]
                t = np.full((136, 136, 3), 255, np.uint8)
                t[4:4 + im.shape[0], 4:4 + im.shape[1]] = im
                tiles.append(t)
                own = float(V[j] @ var["composed (KEEP)"][j])
                print(f"--- {kn} #{len(tiles) - 1} row {rows[j]} place {tuple(int(v) for v in D.place[rows[j]])} "
                      f"cos(crop, composed) {own:.3f}\n  title: {tx[j]['title']}\n  view: {' | '.join(tx[j]['view'])}"
                      f"\n  desc: {tx[j]['desc']}\n  tags: {', '.join(tx[j]['tags'])}\n  author: {tx[j]['author']}")
            g = np.concatenate([np.concatenate(tiles[i:i + 4], 1) for i in range(0, len(tiles), 4)], 0)
            Image.fromarray(g).resize((g.shape[1] * 2, g.shape[0] * 2), Image.NEAREST).save(
                f"scratchpad/v3_cap_quality_{kn}.png")


if __name__ == "__main__":
    main()
