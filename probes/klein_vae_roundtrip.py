"""TODO 158: which integer upscales of pixel art survive FLUX.2 klein's VAE
and `clean`, before any LoRA trains on them.

The klein route (the scene model, and its sprite arm that the from-scratch
sprite model has to beat) trains on `clean_path` upscaled NEAREST by an
integer and snaps its output back through `clean`. Nobody had measured
whether that loop is lossless, nor at which scale. This draws lossless gated
rows stratified by long side, composites each onto a flat background not in
its palette (the alpha rule in docs/generation/alpha.md - the VAE is RGB),
upscales by every integer that lands between MIN_PX and MAX_PX, and round
trips it through the VAE (`latent_dist.mode()`, no noise). Each output is
snapped two ways:

* `found` - clean's own lossy path: the tolerant `_detect`, then the palette
  merge at WEBP_MERGE (no JPEG table to read). What the real loop would do.
* `oracle` - told the true scale: block median, then the same merge. The gap
  between the two is detection, and what is left is the VAE.

Per (stratum, scale) it reports the share whose scale was found, the share
of native pixels that come back exact (all four channels equal; the
yardstick is a 0.99 lower bound on it) and within FLAT_TOL, and colours out
against colours in. Decoded images are written losslessly under OUT first,
so an interrupted run resumes and the CPU half can be re-run alone.

    systemctl --user stop pad-pipeline.scope
    ./gpu-job.sh vae158 env PYTHONPATH=$PWD .venv/bin/python probes/klein_vae_roundtrip.py
"""
import json
import os
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

from pad import clean, db, features, pg, util

REPO = "black-forest-labs/FLUX.2-klein-base-4B"
OUT = os.environ.get("VAE158_OUT", "scratchpad/vae158")
STRATA = ((8, 32), (33, 64), (65, 128), (129, 256))   # long side, native px
PER = 250
SCALES = (1, 2, 3, 4, 6, 8, 12, 16)
MIN_PX, MAX_PX = 128, 1024
PAD = 16     # VAE downsample x the transformer's 2x2 patch
# saturated candidates; the one farthest from every palette colour is the key
BGS = np.array([[255, 0, 255], [0, 255, 0], [0, 255, 255], [255, 255, 0],
                [255, 0, 0], [0, 0, 255], [128, 0, 255], [255, 128, 0]], np.int16)


def sample(conn):
    conn.execute("SELECT setseed(0.158)")
    rows = conn.execute(
        f"{pg.random_ids(400_000)} SELECT i.id, i.clean_path, i.native_w, i.native_h"
        f" FROM p JOIN images i USING (id) WHERE i.state = 'live' AND {pg.gate_sql()}"
        f" AND i.was_lossy = false AND i.clean_path IS NOT NULL"
        f" AND greatest(i.native_w, i.native_h) BETWEEN 8 AND 256"
        f" ORDER BY {pg.draw('i.id')}").fetchall()
    out = []
    for lo, hi in STRATA:
        got = [r for r in rows if lo <= max(r[2], r[3]) <= hi][:PER]
        print(f"stratum {lo}-{hi}: {len(got)} rows", flush=True)
        out += [(int(r[0]), r[1], (lo, hi)) for r in got]
    return out


def composite(path):
    """(native RGB the VAE sees, background colour). Semi-transparent pixels
    blend onto the key, as they would in the scene set. `path` may be an opened image (student's crops)."""
    a = np.asarray(features.fit(path if isinstance(path, Image.Image) else Image.open(path)).convert("RGBA")
                   ).astype(np.float32)
    pal = np.unique(a[a[..., 3] > 0][:, :3].astype(np.int16), axis=0)
    d = np.abs(BGS[:, None, :] - pal[None]).max(-1).min(-1) if len(pal) else np.ones(len(BGS))
    bg = BGS[int(d.argmax())].astype(np.float32)
    al = a[..., 3:] / 255
    return np.rint(a[..., :3] * al + bg * (1 - al)).astype(np.uint8), bg.astype(np.uint8)


def scales(h, w):
    return [k for k in SCALES if MIN_PX <= max(h, w) * k <= MAX_PX]


def gpu_pass(rows):
    import torch
    from diffusers import AutoencoderKLFlux2
    torch.set_float32_matmul_precision("high")
    vae = AutoencoderKLFlux2.from_pretrained(REPO, subfolder="vae",
                                             torch_dtype=torch.bfloat16).to("cuda").eval()
    print("vae config:", {k: vae.config[k] for k in vae.config
                          if k in ("block_out_channels", "latent_channels")}, flush=True)
    os.makedirs(OUT, exist_ok=True)
    done = 0
    for n, (id_, path, _) in enumerate(rows):
        try:
            rgb, bg = composite(path)
        except Exception as e:   # an unreadable file is a skipped row, said so
            print(f"skip {id_}: {e}", flush=True)
            continue
        np.save(f"{OUT}/{id_}.truth.npy", rgb)
        h, w = rgb.shape[:2]
        for k in scales(h, w):
            dst = f"{OUT}/{id_}.x{k}.png"
            if os.path.exists(dst):
                continue
            up = rgb.repeat(k, 0).repeat(k, 1)
            H, W = -(-up.shape[0] // PAD) * PAD, -(-up.shape[1] // PAD) * PAD
            canvas = np.empty((H, W, 3), np.uint8)
            canvas[:] = bg
            canvas[:up.shape[0], :up.shape[1]] = up
            x = torch.from_numpy(canvas).to("cuda").permute(2, 0, 1)[None]
            x = (x.to(torch.bfloat16) / 127.5 - 1)
            with torch.no_grad():
                y = vae.decode(vae.encode(x).latent_dist.mode()).sample
            y = ((y[0].float().clamp(-1, 1) + 1) * 127.5).round().byte().permute(1, 2, 0).cpu().numpy()
            Image.fromarray(y[:up.shape[0], :up.shape[1]]).save(dst)
            done += 1
        if n % 50 == 0:
            print(f"gpu {n}/{len(rows)} rows, {done} round trips", flush=True)


def snap(a, k):
    """clean's lossy path on an RGB array with the scale given (k) or found
    (k=None): (k, native RGB)."""
    a4 = np.dstack([a, np.full(a.shape[:2], 255, np.uint8)])
    if k is None:
        k, med = clean._detect(a4, clean.FLAT_TOL)
        if k == 1:
            return 1, a
    else:
        h, w = a.shape[0] // k, a.shape[1] // k
        med = np.median(a4[:h * k, :w * k].reshape(h, k, w, k, 4), axis=(1, 3))
    small = med.astype(np.uint8)
    cols = clean._colours(small)
    small = clean.quantize(small, clean.refine(small, clean.recover_palette(small, clean.WEBP_MERGE), cols), cols)
    return k, small[..., :3]


def structure(small, truth, tree, pal):
    """Share of native pixels whose recovered colour is nearest the true one.
    "exact" fails every row on the VAE's uniform 2-4 level drift, which no
    viewer sees and which `clean` re-palettes anyway; this asks whether the
    drawing - which pixel holds which palette entry - survived."""
    near = pal[tree.query(small.reshape(-1, 3).astype(float))[1]].reshape(truth.shape)
    return float((near == truth).all(-1).mean())


def score(job):
    id_, stratum, k = job
    truth = np.load(f"{OUT}/{id_}.truth.npy")
    out = np.asarray(Image.open(f"{OUT}/{id_}.x{k}.png").convert("RGB"))
    pal = np.unique(truth.reshape(-1, 3), axis=0).astype(float)
    tree = cKDTree(pal)
    h, w = truth.shape[:2]
    raw = np.median(out[:h * k, :w * k].reshape(h, k, w, k, 3).astype(np.float32), axis=(1, 3))
    r = {"id": id_, "stratum": stratum, "k": k,
         # the closest two palette entries, Chebyshev: what the drift can confuse
         "gap": float(tree.query(pal, k=2, p=np.inf)[0][:, 1].min()) if len(pal) > 1 else 255.0,
         # block median straight onto the true palette: the VAE alone, no merge
         "raw_structure": structure(raw, truth, tree, pal),
         "colours_in": len(np.unique(features._as_uint32(
             np.dstack([truth, np.full(truth.shape[:2], 255, np.uint8)]).reshape(-1, 4))))}
    for how in ("found", "oracle"):
        kk, small = snap(out, None if how == "found" else k)
        ok = kk == k and small.shape == truth.shape
        diff = np.abs(small.astype(np.int16) - truth).max(-1) if ok else None
        r[how] = {"k": int(kk), "scale_ok": bool(ok),
                  "exact": float((diff == 0).mean()) if ok else 0.0,
                  "near": float((diff <= clean.FLAT_TOL).mean()) if ok else 0.0,
                  "structure": structure(small, truth, tree, pal) if ok else 0.0,
                  "colours_out": len(np.unique(features._as_uint32(
                      np.dstack([small, np.full(small.shape[:2], 255, np.uint8)]).reshape(-1, 4))))}
    return r


def report(results):
    by = defaultdict(list)
    for r in results:
        by[(r["stratum"], r["k"])].append(r)
    print("\nstratum   k    n | found: scale  exact>=.99 [95% CI]   mean exact  near | "
          "oracle: exact>=.99 [95% CI]   mean exact | colours in/out (oracle, median)")
    for (s, k), rs in sorted(by.items()):
        n = len(rs)
        line = f"{s[0]:>3}-{s[1]:<4} {k:>2} {n:>4} |"
        for how in ("found", "oracle"):
            ok = sum(r[how]["scale_ok"] for r in rs)
            ex = sum(r[how]["exact"] >= 0.99 for r in rs)
            lo, hi = util.ci(ex, n)
            if how == "found":
                line += f" {ok / n:.3f}  {ex / n:.3f} [{lo:.3f}, {hi:.3f}]  {np.mean([r[how]['exact'] for r in rs]):.4f}  {np.mean([r[how]['near'] for r in rs]):.4f} |"
            else:
                line += f" {ex / n:.3f} [{lo:.3f}, {hi:.3f}]  {np.mean([r[how]['exact'] for r in rs]):.4f} |"
        line += f" {int(np.median([r['colours_in'] for r in rs]))}/{int(np.median([r['oracle']['colours_out'] for r in rs]))}"
        print(line)

    print("\nstructure (each pixel nearest its true palette entry) >= .99, share of rows [95% CI]")
    print("stratum   k    n | found (clean's own path)  | oracle scale            | VAE alone (no merge)")
    for (s, k), rs in sorted(by.items()):
        n, cells = len(rs), []
        for get in (lambda r: r["found"]["structure"], lambda r: r["oracle"]["structure"],
                    lambda r: r["raw_structure"]):
            m = sum(get(r) >= 0.99 for r in rs)
            lo, hi = util.ci(m, n)
            cells.append(f"{m / n:.3f} [{lo:.3f}, {hi:.3f}]")
        print(f"{s[0]:>3}-{s[1]:<4} {k:>2} {n:>4} | " + " | ".join(cells))

    for k in (6, 8):
        rs = [r for r in results if r["k"] == k]
        print(f"\nat x{k}, by the closest two palette entries (all strata), found path:")
        for lo, hi in ((0, 4), (4, 8), (8, 16), (16, 32), (32, 256)):
            g = [r for r in rs if lo <= r["gap"] < hi]
            if not g:
                continue
            m = sum(r["found"]["structure"] >= 0.99 for r in g)
            a, b = util.ci(m, len(g))
            print(f"  {lo:>2}-{hi:<3} levels  n={len(g):>4}  {m / len(g):.3f} [{a:.3f}, {b:.3f}]"
                  f"  mean {np.mean([r['found']['structure'] for r in g]):.3f}"
                  f"  median colours {int(np.median([r['colours_in'] for r in g]))}")


def main():
    conn = db.connect()
    rows = sample(conn)
    conn.close()
    if "--cpu-only" not in sys.argv:
        gpu_pass(rows)
    jobs = []
    for id_, _, s in rows:
        if not os.path.exists(f"{OUT}/{id_}.truth.npy"):
            continue
        h, w = np.load(f"{OUT}/{id_}.truth.npy", mmap_mode="r").shape[:2]
        jobs += [(id_, s, k) for k in scales(h, w) if os.path.exists(f"{OUT}/{id_}.x{k}.png")]
    print(f"scoring {len(jobs)} round trips", flush=True)
    results = []
    with ProcessPoolExecutor(12) as ex:
        for n, r in enumerate(ex.map(score, jobs, chunksize=8)):
            results.append(r)
            if n % 500 == 0:
                print(f"cpu {n}/{len(jobs)}", flush=True)
    with open(f"{OUT}/results.json", "w") as f:
        json.dump(results, f)
    report(results)


if __name__ == "__main__":
    main()
