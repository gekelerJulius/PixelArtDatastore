"""Does a pixel-art-correct SigLIP input change the vectors, and is it better?

The stored `emb_image` vectors come from caption.prepare (a uniform integer
NEAREST upscale until the *long* side reaches 384) followed by
SiglipImageProcessor, which squashes to 384x384 with BILINEAR. For any sprite
that is not square, or whose side does not divide 384, that last step
*upsamples* an axis bilinearly, and every hard edge becomes a ramp. RGBA is
flattened by convert("RGB"), which shows whatever RGB sits under alpha=0.

Candidates, all uint8 and normalised on the card as x/127.5-1 (the processor's
rescale 1/255 then mean=std=0.5, folded into one affine):

  old     the stored path, recomputed - its cos to the stored vector is the
          noise floor (fp16, batch composition)
  box     per-axis integer NEAREST up to >=384, then BOX (area) to 384x384:
          "sharp bilinear". An edge is blended across at most one output pixel
          and no axis is ever upsampled by an averaging filter.
  box_k   box, with alpha composited onto black (what convert("RGB") shows for
          the usual zeroed RGB, so the transparent-but-clean majority keeps its
          vector and only junk-under-alpha files move)

Yardsticks: per-image cos to the stored vector (drop-in or re-embed?), and
retrieval on bench's label-free `variants` set (proved families), paired
bootstrap over items for the difference. Plus single-thread CPU per image.

    env -u PYTHONPATH PYTHONPATH=. .venv/bin/python probes/embed_prep.py [N]
    ... probes/embed_prep.py more [N]   # + old_k, and the zero-shot subject set
"""
import sys
import time

import numpy as np
import torch
from PIL import Image

from pad import bench, embed
from pad.caption import MAX_PX, prepare
from pad.db import connect

SIDE = 384


def _load(path):
    im = Image.open(path)
    im.thumbnail((MAX_PX, MAX_PX), Image.NEAREST)
    return im


def box(path, flatten=False):
    im = _load(path)
    if flatten and (im.mode in ("RGBA", "LA", "PA") or "transparency" in im.info):
        im = im.convert("RGBA")
        bg = Image.new("RGBA", im.size, (0, 0, 0, 255))
        im = Image.alpha_composite(bg, im)
    im = im.convert("RGB")
    kx, ky = -(-SIDE // im.width), -(-SIDE // im.height)
    if kx > 1 or ky > 1:
        im = im.resize((im.width * kx, im.height * ky), Image.NEAREST)
    if im.size != (SIDE, SIDE):
        im = im.resize((SIDE, SIDE), Image.BOX)
    return np.asarray(im)


def old_px(proc, path, flatten=False):
    im = prepare(path)
    if flatten:     # old resample, alpha composited onto black first
        im = _load(path)
        if im.mode in ("RGBA", "LA", "PA") or "transparency" in im.info:
            im = Image.alpha_composite(Image.new("RGBA", im.size, (0, 0, 0, 255)),
                                       im.convert("RGBA"))
        im = im.convert("RGB")
        k = max(1, -(-SIDE // max(im.size)))
        im = im.resize((im.width * k, im.height * k), Image.NEAREST)
    return proc(images=[im], return_tensors="np")["pixel_values"][0]


@torch.inference_mode()
def vectors(model, batches):
    out = []
    for x in batches:
        x = torch.from_numpy(np.stack(x)).to(embed.DEVICE)
        if x.dtype == torch.uint8:     # HWC uint8 -> CHW in [-1, 1]
            x = x.permute(0, 3, 1, 2).to(model.dtype) / 127.5 - 1
        out.append(embed._norm(model.get_image_features(pixel_values=x.to(model.dtype))))
    return np.vstack(out)


def run(model, proc, paths, fn, batch=32):
    def gen():
        for i in range(0, len(paths), batch):
            yield [fn(p) for p in paths[i:i + batch]]
    return vectors(model, gen())


def boot(a, b, n=2000, seed=0):
    d = a - b
    rng = np.random.default_rng(seed)
    m = d[rng.integers(0, len(d), (n, len(d)))].mean(1)
    return d.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5)


def zeroshot(db, model, proc, fns):
    """Image -> its hand-written subject (gt-opus/gt-human), among every subject
    in the set: does the input read *what* is drawn? The variants set cannot
    see that, since a family shares its geometry and so its resample error."""
    rows = db.execute("SELECT COALESCE(i.clean_path, i.path) p, c.text FROM images i"
                      " JOIN captions c ON c.image_id = i.id"
                      " AND c.model IN ('gt-opus','gt-human')"
                      " WHERE i.state='live' AND c.text <> '?' ORDER BY i.id").fetchall()
    paths = [r["p"] for r in rows]
    subj = sorted({r["text"] for r in rows})
    lab = np.array([subj.index(r["text"]) for r in rows])
    t = embed.query_text([f"pixel art of {s}" for s in subj])
    out = {}
    for name, fn in fns.items():
        sim = run(model, proc, paths, fn) @ t.T
        rank = (sim > sim[np.arange(len(lab)), lab][:, None]).sum(1)
        out[name] = ((rank == 0).astype(float), (rank < 5).astype(float))
        print(f"zeroshot {name}: n={len(paths)} subjects={len(subj)}"
              f" top1 {out[name][0].mean():.4f} top5 {out[name][1].mean():.4f}")
    for name in fns:
        if name != "old":
            for i, what in enumerate(("top1", "top5")):
                d, lo, hi = boot(out[name][i], out["old"][i])
                print(f"  {name} - old zeroshot {what}: {d:+.4f} [{lo:+.4f}, {hi:+.4f}]")


def more(n=2000):
    """Second pass: the alpha flatten on its own, and the semantic yardstick."""
    db = connect()
    torch.set_num_threads(1)
    model, proc = embed._load("siglip2")
    fns = {"old": lambda p: old_px(proc, p), "old_k": lambda p: old_px(proc, p, True),
           "box": box, "box_k": lambda p: box(p, flatten=True)}
    zeroshot(db, model, proc, fns)
    _, paths, _, lab, _ = bench.evalset(db, n, source="variants")
    hits = {k: bench.retrieval_hits(run(model, proc, paths, fns[k]), lab)
            for k in ("old", "old_k")}
    for i, what in enumerate(("top1", "mAP@10")):
        d, lo, hi = boot(hits["old_k"][i], hits["old"][i])
        print(f"  old_k - old variants {what}: {d:+.4f} [{lo:+.4f}, {hi:+.4f}]")


def main(n=2000):
    db = connect()
    torch.set_num_threads(1)
    model, proc = embed._load("siglip2")
    fns = {"old": lambda p: old_px(proc, p), "box": box,
           "box_k": lambda p: box(p, flatten=True)}

    # CPU per image, one thread, 200 images
    _, paths, _, lab, _ = bench.evalset(db, n, source="variants")
    for name, fn in fns.items():
        t = time.perf_counter()
        for p in paths[:200]:
            fn(p)
        print(f"cpu {name}: {(time.perf_counter() - t) / 200 * 1e3:.1f} ms/image")

    # vs stored
    ids = db.execute("SELECT image_id FROM emb_image TABLESAMPLE SYSTEM (0.05)"
                     " LIMIT 1000").fetchall()
    ids = [r[0] for r in ids]
    rows = db.execute("SELECT i.id, COALESCE(i.clean_path, i.path) p, e.v::text v"
                      " FROM images i JOIN emb_image e ON e.image_id = i.id"
                      " WHERE i.id = ANY(?) AND i.state='live'", (ids,)).fetchall()
    sp = [r["p"] for r in rows]
    stored = np.array([np.array(r["v"][1:-1].split(","), np.float32) for r in rows])
    stored /= np.linalg.norm(stored, axis=1, keepdims=True)
    cos = {}
    for name, fn in fns.items():
        cos[name] = (run(model, proc, sp, fn) * stored).sum(1)
        q = np.percentile(cos[name], [1, 5, 50])
        print(f"vs stored {name}: n={len(sp)} mean {cos[name].mean():.4f}"
              f" p1 {q[0]:.4f} p5 {q[1]:.4f} p50 {q[2]:.4f}")

    # retrieval on proved families
    hits = {}
    for name, fn in fns.items():
        v = run(model, proc, paths, fn)
        hits[name] = bench.retrieval_hits(v, lab)
        print(f"retrieval {name}: n={len(paths)} top1 {hits[name][0].mean():.4f}"
              f" mAP@10 {hits[name][1].mean():.4f}")
    for name in ("box", "box_k"):
        for i, what in enumerate(("top1", "mAP@10")):
            d, lo, hi = boot(hits[name][i], hits["old"][i])
            print(f"  {name} - old {what}: {d:+.4f} [{lo:+.4f}, {hi:+.4f}]")
    np.savez("probes/embed_prep.npz", **{f"cos_{k}": v for k, v in cos.items()},
             **{f"hit_{k}": np.stack(v) for k, v in hits.items()})


if __name__ == "__main__":
    if sys.argv[1:2] == ["more"]:
        more(*map(int, sys.argv[2:]))
    else:
        main(*map(int, sys.argv[1:]))
