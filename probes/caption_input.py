"""Does qwen3-vl name the subject better from the input `caption.run` sends now?

Two changes to what the llama-swap path sees, each one a pixel-art rule
(CLAUDE.md) applied where it had not been:

* `bg`: composited onto black (`features.on_black`) rather than
  `convert("RGB")`, which shows the junk under alpha=0 and every glow at full
  strength - 17.8% of captioned scene rows have transparency.
* `cap`: the 768 ceiling shrinks with the model's own bicubic (llama.cpp's
  clip.cpp for QWEN3VL) rather than NEAREST at a non-integer factor, which
  drops rows and columns - 11.5% of captioned scene rows are over 768.

Paired on the hand-labelled subjects (`evalset` opus + corpus), only on rows
where the input differs - elsewhere the two arms send identical bytes. Score
is `bench.subject_hit` at the 12-word budget, with a bootstrap CI on the
difference per subset, and the background-colour count of § 14ew on the
transparent rows.

    PYTHONPATH=$PWD .venv/bin/python probes/caption_input.py
"""
import re

import numpy as np
from PIL import Image

from pad import bench, caption, db as dbmod

Image.MAX_IMAGE_PIXELS = None
BG = re.compile(r"\b(black|white|dark|solid)\b[^.]{0,20}background", re.I)


def old(p):
    """The input before 2026-10-22: alpha dropped, NEAREST to the cap."""
    im = caption.prepare(p)
    if im is not None and max(im.size) > caption.LLM_MAX_PX:
        im.thumbnail((caption.LLM_MAX_PX, caption.LLM_MAX_PX), Image.NEAREST)
    return im


def ci(d, seed=0):
    rng = np.random.default_rng(seed)
    bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
    return f"{d.mean():+.3f} [{np.percentile(bs, 2.5):+.3f}, {np.percentile(bs, 97.5):+.3f}]"


def main():
    db = dbmod.connect()
    rows = {}
    for src in ("opus", "corpus"):
        ids, paths, truth, _, _ = bench.evalset(db, 5000, source=src)
        for i, p, t in zip(ids, paths, truth):
            if bench.subject_words(t):
                rows.setdefault(int(i), (p, t))
    meta = {r["id"]: dict(r) for r in db.execute(
        "SELECT id, alpha_ratio, (SELECT s.meta->'grid' FROM image_side s"
        " WHERE s.image_id = i.id) grid, (SELECT f.value FROM image_facts f"
        " WHERE f.image_id = i.id AND f.attr = 'medium:kind'"
        " AND f.source = 'probe:siglip2') kind FROM images i WHERE id = ANY(?)",
        (list(rows),))}
    keep, big, clear = [], [], []
    for i, (p, _) in rows.items():
        with Image.open(p) as im:
            b, a = max(im.size) > caption.LLM_MAX_PX, (meta[i]["alpha_ratio"] or 0) > 0
        if b or a:
            keep.append(i)
            big.append(b)
            clear.append(a)
    big, clear = np.array(big), np.array(clear)
    print(f"{len(rows)} ruler rows, {len(keep)} whose input differs:"
          f" {big.sum()} over {caption.LLM_MAX_PX}, {clear.sum()} with transparency", flush=True)
    got = {}
    for arm, prep in (("old", old), ("new", lambda p: caption.prepare(p, bg=True))):
        ims = []
        for i in keep:
            im = prep(rows[i][0])
            im.info["prompt"] = caption.prompt_for(meta[i])
            ims.append(im)
        got[arm] = list(caption.llamaswap(ims))
        hit = np.array([bench.subject_hit(c, rows[i][1], bench.BUDGET)
                        for c, i in zip(got[arm], keep)], float)
        bgc = np.mean([bool(BG.search(c)) for c, a in zip(got[arm], clear) if a])
        got[arm + "_hit"] = hit
        print(f"{arm}: subject {hit.mean():.3f}  over-cap {hit[big].mean():.3f}"
              f"  transparent {hit[clear].mean():.3f}  bg-colour on transparent {bgc:.3f}",
              flush=True)
    d = got["new_hit"] - got["old_hit"]
    print(f"new - old: all {ci(d)}  over-cap {ci(d[big])}  transparent {ci(d[clear])}")


if __name__ == "__main__":
    main()
