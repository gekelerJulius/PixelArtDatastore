"""Entry 78's yardsticks for one or more checkpoints, against SigLIP2 on the same rows.

    env PAD_DEVICE=cuda .venv/bin/python probes/visreg_eval.py RUN/step-*.pt
    env PAD_DEVICE=cuda .venv/bin/python probes/visreg_eval.py embed:pixel_content

`embed:<name>` scores one of embed.IMAGE_MODELS in the checkpoint's place - a
SigLIP2 fine-tune is asked the same three questions on the same rows (its
column is still headed `visreg`).

Three label-free retrieval sets, each scored cat@1 and mAP@10 (bench.retrieval_hits)
for SigLIP2, the checkpoint, and the two stacked:

* authors - held-out pixilart authors (never trained on), one image per variant
  family so a copy is never the answer, AUTHORS authors x <= PER images;
* variants - bench's `--set variants` proved families: the regression guard,
  anything under ~0.98 means broken;
* frames - GIFS held-out animations, FRAMES frames each decoded from the file,
  the label being the file. No table records a frame relation (`groups` has no
  'animation' row and `pair_verdicts` no 'frame' one, 2026-09-25), and the
  cache stores frame 0 only, so the frames are written out as PNGs once and
  their SigLIP2 vectors are kept beside them: the only arm that changes per
  checkpoint is ours.

The difference to SigLIP2 gets a 95% interval from a bootstrap over the *labels*
(authors, families), since items of one label are not independent. Its half-width
is the bound a "no difference" is quoted against. Writes probes/visreg_eval.json.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, ".")

from pad import bench, db, dupes, viscache, visreg  # noqa: E402

AUTHORS, PER, FAMILIES, GIFS, FRAMES = 1500, 10, 5000, 1000, 4
OUT = Path(__file__).with_suffix(".json")


def authors(c, cache, held, seed=0, start=0, n=None):
    rows = np.flatnonzero(held & (cache.hw[:, 0] > 0))
    ids = cache.ids[rows]
    r = c.execute(
        "SELECT s.image_id, s.meta->>'author', coalesce(min(m.group_id), -s.image_id)"
        " FROM image_side s LEFT JOIN membership m ON m.image_id = s.image_id"
        f" WHERE s.image_id IN ({','.join(map(str, ids))}) GROUP BY 1, 2").fetchall()
    au = {i: a for i, a, _ in r}
    first = {}
    for i, _, g in sorted(r):
        first.setdefault(g, i)                  # one image per family, the oldest
    keep = sorted(set(first.values()))
    by = {}
    for i in keep:
        by.setdefault(au[i], []).append(i)
    rng = np.random.default_rng(seed)
    names = sorted(a for a, v in by.items() if len(v) >= 5)
    # `start` is entry 98's second sample: w is tuned on authors the scored
    # sample is not, so the first 1,500 (seed 0, start 0) are off limits.
    names = [names[k] for k in rng.permutation(len(names))[start:start + (n or AUTHORS)]]
    pick = [(i, a) for a in names for i in by[a][:PER]]
    return np.array([i for i, _ in pick]), np.array([a for _, a in pick])


def families(c):
    ids, _, _, fam, _ = bench.evalset(c, FAMILIES, source="variants")
    return np.array(ids), fam


def frames(c, cache, held):
    """(png paths, label = source image id) for FRAMES evenly spaced, pairwise
    different frames of each of GIFS held-out animations, written once."""
    from PIL import Image
    d = viscache.ROOT / "eval-frames"
    if (d / "frames.npz").exists():
        z = np.load(d / "frames.npz")
        return z["paths"], z["lab"]
    d.mkdir(parents=True, exist_ok=True)
    ids = cache.ids[held & (cache.hw[:, 0] > 0)]
    r = c.execute(f"SELECT id, path FROM images WHERE n_frames BETWEEN {FRAMES} AND 256"
                  f" AND id IN ({','.join(map(str, ids))}) ORDER BY md5(id::text)").fetchall()
    paths, lab = [], []
    for i, p in r:
        try:
            im = Image.open(p)
            got, seen = [], set()
            for f in np.linspace(0, im.n_frames - 1, FRAMES).round().astype(int):
                im.seek(f)
                a = np.asarray(im.convert("RGBA"))
                if a.tobytes() not in seen:
                    seen.add(a.tobytes())
                    got.append(a)
        except Exception:
            continue
        if len(got) < 2:
            continue
        for k, a in enumerate(got):
            paths.append(str(d / f"{i}-{k}.png"))
            Image.fromarray(a, "RGBA").save(paths[-1])
            lab.append(str(i))
        if len(set(lab)) >= GIFS:
            break
    paths, lab = np.array(paths), np.array(lab)
    np.savez(d / "frames.npz", paths=paths, lab=lab)
    return paths, lab


def _siglip_frames(paths):
    from pad import embed
    f = viscache.ROOT / "eval-frames" / "siglip2.npy"
    if not f.exists():
        np.save(f, embed.images(list(paths)))
    return np.load(f)


def _ours_frames(model, dev, paths):
    import torch
    out = []
    with torch.no_grad(), torch.autocast(dev.split(":")[0], torch.bfloat16, enabled=dev != "cpu"):
        for k in range(0, len(paths), 256):
            x = []
            for p in paths[k:k + 256]:
                frame, h, w, n, _ = viscache.encode(p)
                raw = np.frombuffer(frame, np.uint8)
                idx = raw[n * 4:].view(np.uint8 if n <= 256 else np.uint16).reshape(h, w)
                x.append(viscache.g1(idx, raw[:n * 4].reshape(n, 4)))
            out.append(model(torch.from_numpy(np.stack(x)).to(dev))[0].float().cpu().numpy())
    return np.vstack(out)


def _embed(paths, name):
    """[n, d] for `paths` under embed model `name`, aligned: image_batches
    drops what it cannot decode, and a dropped row would shift every label."""
    from pad import embed
    got = {}
    for chunk, v in embed.image_batches(list(paths), model_name=name):
        got.update(zip(chunk, v))
    return np.stack([got[p] for p in paths])


def _unit(v):
    v = np.asarray(v, np.float32)
    return v / np.linalg.norm(v, axis=1, keepdims=True).clip(1e-6)


def boot(d, lab, n=1000):
    """95% interval of mean(d) resampling whole labels."""
    u, inv = np.unique(lab, return_inverse=True)
    s, k = np.bincount(inv, d), np.bincount(inv)
    rng = np.random.default_rng(0)
    w = rng.multinomial(len(u), np.full(len(u), 1 / len(u)), n)
    m = (w @ s) / (w @ k)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def main(paths):
    c = db.connect()
    cache = viscache.Cache()
    held = viscache.held_out(c, cache)
    sets = {"authors": authors(c, cache, held), "variants": families(c),
            "frames": frames(c, cache, held)}
    res = json.loads(OUT.read_text()) if OUT.exists() else {}
    for p in paths:
        name = p[len("embed:"):] if p.startswith("embed:") else None
        model, dev = visreg.load(p) if not name else (None, None)
        for kind, (ids, lab) in sets.items():
            if kind == "frames":
                if len(set(lab)) < 2:
                    print("frames: no held-out animations")
                    continue
                arms = {"siglip2": _unit(_siglip_frames(ids)),
                        "visreg": _unit(_embed(ids, name) if name else _ours_frames(model, dev, ids))}
                score(res, p, kind, ids, lab, arms)
                continue
            j = np.searchsorted(cache.ids, ids).clip(0, len(cache) - 1)
            ok = (cache.ids[j] == ids) & (cache.hw[j, 0] > 0)
            if len(set(lab[ok])) < 2:
                print(f"{kind}: nothing to retrieve among {ok.sum()} cached rows")
                continue
            sid, sv = dupes.vectors(c, device="cpu",
                                    where=f"image_id IN ({','.join(map(str, ids[ok]))})")
            ok &= np.isin(ids, sid)
            ids, lab, j = ids[ok], lab[ok], j[ok]
            if name:
                path = dict(c.execute("SELECT id, COALESCE(clean_path, path) FROM images"
                                      " WHERE id = ANY(?)", (ids.tolist(),)).fetchall())
                ours = _embed([path[int(i)] for i in ids], name)
            else:
                ours = visreg.vectors(model, dev, cache, j)
            arms = {"siglip2": _unit(sv.numpy()[np.searchsorted(sid, ids)]), "visreg": _unit(ours)}
            score(res, p, kind, ids, lab, arms)
        OUT.write_text(json.dumps(res, indent=1))


def score(res, p, name, ids, lab, arms):
    arms["both"] = np.hstack([arms["siglip2"], arms["visreg"]]) / np.sqrt(2)
    hits = {a: bench.retrieval_hits(v, lab) for a, v in arms.items()}
    line = {"n": len(ids), "labels": len(set(lab))}
    for a, (t1, ap) in hits.items():
        line[a] = [float(t1.mean()), float(ap.mean())]
    for a in ("visreg", "both"):
        line[f"{a}-siglip2"] = {m: [float((hits[a][k] - hits["siglip2"][k]).mean()),
                                    *boot(hits[a][k] - hits["siglip2"][k], lab)]
                                for k, m in enumerate(("top1", "map"))}
    res.setdefault(str(p), {})[name] = line
    print(f"{Path(p).parent.name}/{Path(p).name} {name:9} n={line['n']:,}/{line['labels']:,}"
          + "".join(f"  {a} {line[a][0]:.3f}/{line[a][1]:.3f}" for a in arms)
          + "".join(f"  d({a}) mAP {d['map'][0]:+.3f} [{d['map'][1]:+.3f}, {d['map'][2]:+.3f}]"
                    for a in ("visreg", "both") for d in [line[f"{a}-siglip2"]]),
          flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
