"""Can either tower tell an animation frame from a different sprite?

The only question left in TODO entry 16. `variants.relation()` proves `copy`
and `recolour` from the files and the review deck has now agreed with it 79
times out of 79, so the deck's remaining value is the two classes no exact test
can reach - a frame and a different sprite from the same pack, which § 13 found
sitting on top of each other at cosine p50 0.98980. That measurement was on the
base model only, and it is the reason to ask before booking any more labelling:
if a tower separates these at all, more cards buy a threshold; if neither does,
no number of cards makes an embedding do it and the route is a VLM.
The answer was no, from both towers: § 14bk.

**The population is the hand labels themselves, and it is small.** 166
`pair_verdicts` rows, 82 of which still have both sides in `images` - the deck
serves both sides of the retirement boundary, so a pair whose keeper was
retired has no vectors left. That leaves 16 `frame` and 7 `different`, which is
an AUC with a very wide interval and is the point: the interval is what says
how many more cards a usable answer costs. `copy` and `recolour` ride along as
an anchor, free, because they are in the same table.

Note the join. A verdict is keyed by the path /pairs displayed, which is
`coalesce(clean_path, path)` for a live image and the original file for a
retired one, so matching `images.path` alone finds 3 of 166 and matching both
columns finds 82. The smaller number is what
§ 14bg concluded these labels were unusable from; § 14bj corrects it.

Instruments are `dupes_sep`'s - same `stored`, `fresh` and bootstrapped `auc`,
so the two probes' numbers can be read against each other. Its `auc` docstring
carries the caveat that matters most here: a resample of a perfectly separated
arm is still perfect, so read the n before the brackets.

CPU only, ~50 images through the fine-tune (§ 14b, 55.9 img/min):

  taskset -c 8-19 env PAD_DEVICE=cpu OMP_NUM_THREADS=12 \
      .venv/bin/python -m probes.pairs_sep
"""
import sys

import numpy as np

from pad import db as _db
from probes.dupes_sep import auc, cosines, fresh, report, stored


def labelled(db):
    """{kind: [(id_a, id_b)]} for every judged pair with both sides live."""
    db.execute("CREATE TEMP TABLE p(path TEXT PRIMARY KEY, id INT)")
    for col in ("coalesce(clean_path, path)", "path"):
        db.execute(f"INSERT OR IGNORE INTO p SELECT {col}, id FROM images"
                   " WHERE clean_path IS NOT NULL")
    out = {}
    for r in db.execute("SELECT v.kind, pa.id a, pb.id b FROM pair_verdicts v"
                        " JOIN p pa ON pa.path = v.a JOIN p pb ON pb.path = v.b"):
        out.setdefault(r["kind"], []).append((r["a"], r["b"]))
    return out


def main():
    db = _db.connect()
    pairs = labelled(db)
    ids = sorted({i for p in pairs.values() for pair in p for i in pair})
    print(f"{len(ids)} images over "
          f"{sum(len(p) for p in pairs.values())} judged pairs with both sides live")

    for name, vecs in (("emb_image (stored, base SigLIP2)", stored(db, ids)),
                       ("pixel_img (fine-tuned image tower)",
                        fresh(db, ids, "pixel_img"))):
        cos = cosines(pairs, vecs)
        report(name, cos)
        f, d = cos.get("frame", np.array([])), cos.get("different", np.array([]))
        a, (lo, hi) = auc(f, d)
        print(f"  frame vs different: AUC {a:.3f}  95% CI [{lo:.3f}, {hi:.3f}]"
              f"   (n={len(f)} vs {len(d)})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
