"""Did llama.cpp 427291b's BILINEAR->BICUBIC change help or hurt the captioner?

#27594 switched Qwen3VL's mtmd preprocessing to a Pillow-accurate bicubic
resize, and the swap to that build (TODO entry 9) put it under the caption
stage mid-corpus. Agreement with the old caption is the wrong yardstick: its
best case is "identical", which cannot see an improvement. The referee is the
image, exactly as align.py argues - cos(emb_image, text_tower(phrase)) - and
the comparison is paired, because both captions describe the same picture.

`caption.llamaswap` sends temperature 0, so a difference between the two runs
is the build and not sampling. Every stored `qwen3-vl` caption was written
between 2026-09-02 and 2026-09-05 08:10 by dc72703f, so the stored side is
uniformly the old build with no date filter needed.

Two towers, for the reason verify.py keeps `cosine:siglip2`: `pixel` is
fine-tuned on this corpus and its captions, so it could prefer the phrasing it
was trained on. Base `siglip2` has never seen either build.

The captions are cached to CAPS: they are the half that needs the card, and
the scoring half wants the card *free* - llama-swap keeps 10.3 GB resident, so
the text tower only fits on the CPU, and losing 400 images of captioning to
that OOM once was enough.

Length is the known confound - align.py measured that a longer phrase fills
more of the 64-token tower and scores higher for it - so the phrase token
count is reported beside the cosine, and a win that arrives with a length
increase is not a win.
"""
import json, os, sys, time
import numpy as np
sys.path.insert(0, "/home/juli/PycharmProjects/PixelArtDatastore")
from pad import align, caption, db as padb, embed

N = int(sys.argv[1]) if len(sys.argv) > 1 else 400
SEED = int(sys.argv[2]) if len(sys.argv) > 2 else 0
CAPS = f"probes/resizeprobe-{N}-{SEED}.json"

d = padb.connect()
rows = d.execute(
    "SELECT c.image_id, i.clean_path, c.text FROM captions c JOIN images i"
    " ON i.id = c.image_id WHERE c.model = 'qwen3-vl'"
    " AND i.clean_path IS NOT NULL"
    " AND c.image_id IN (SELECT image_id FROM emb_image)").fetchall()
rng = np.random.default_rng(SEED)
rows = [rows[k] for k in rng.permutation(len(rows))[:N]]
print(f"{len(rows)} images with an old-build caption, an image vector and a clean file",
      flush=True)

ims, keep = [], []
for i, p, old in rows:
    im = caption.prepare(p)
    if im is not None:
        ims.append(im); keep.append((i, old))
print(f"{len(ims)} decoded; re-captioning on the new build", flush=True)

if os.path.exists(CAPS):
    new = json.load(open(CAPS))
    print(f"re-using {len(new)} cached new-build captions from {CAPS}\n", flush=True)
else:
    t0 = time.time()
    new = []
    for k, txt in enumerate(caption.llamaswap(ims)):
        new.append(txt)
        if k % 50 == 49:
            print(f"  [{k+1}/{len(ims)}] {(time.time()-t0)/(k+1):.2f}s/img", flush=True)
    rate = len(new) / (time.time() - t0) * 60
    print(f"{rate:.1f} img/min on the new build\n", flush=True)
    json.dump(new, open(CAPS, "w"))

ids = [i for i, _ in keep]
img = {r[0]: np.frombuffer(r[1], np.float32) for r in d.execute(
    "SELECT image_id, embedding FROM emb_image WHERE image_id IN"
    f" ({','.join(map(str, ids))})")}

po = [align.phrase("qwen3-vl", o) for _, o in keep]
pn = [align.phrase("qwen3-vl", t) for t in new]
tok = embed._text_tokenizer("siglip2")
nto = np.array([len(tok(p)["input_ids"]) for p in po])
ntn = np.array([len(tok(p)["input_ids"]) for p in pn])


def boot(delta, n=10_000):
    """Paired: resample images, not the two populations separately."""
    r = np.random.default_rng(0)
    m = delta[r.integers(len(delta), size=(n, len(delta)))].mean(1)
    return np.percentile(m, [2.5, 97.5])


print(f"{'tower':10} {'old':>8} {'new':>8} {'delta':>9} {'95% CI':>18} {'new wins':>9}")
for tower in (align.MODEL, "siglip2"):
    vo = embed.query_text(po, tower)
    vn = embed.query_text(pn, tower)
    a = np.array([img[i] @ v for (i, _), v in zip(keep, vo)])
    b = np.array([img[i] @ v for (i, _), v in zip(keep, vn)])
    dl = b - a
    lo, hi = boot(dl)
    print(f"{tower:10} {a.mean():8.4f} {b.mean():8.4f} {dl.mean():+9.4f}"
          f"  [{lo:+.4f}, {hi:+.4f}] {(b > a).mean():9.3f}")

same = sum(o.strip() == t.strip() for (_, o), t in zip(keep, new))
print(f"\nidentical captions: {same}/{len(new)} ({same/len(new):.1%})")
print(f"phrase tokens: old {nto.mean():.1f}  new {ntn.mean():.1f}"
      f"  delta {ntn.mean()-nto.mean():+.1f}")
print(f"caption chars:  old {np.mean([len(o) for _, o in keep]):.0f}"
      f"  new {np.mean([len(t) for t in new]):.0f}")
print(f"below align.GATE ({align.GATE}): old"
      f" {(np.array([img[i] @ v for (i,_),v in zip(keep, embed.query_text(po, align.MODEL))]) < align.GATE).mean():.3f}"
      f"  new {(np.array([img[i] @ v for (i,_),v in zip(keep, embed.query_text(pn, align.MODEL))]) < align.GATE).mean():.3f}")

for k in range(4):
    print(f"\n--- {keep[k][0]}\nold: {keep[k][1][:150]}\nnew: {new[k][:150]}")
