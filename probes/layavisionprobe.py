"""Laya Vision (SmolVLM-256M + typed decision head) against `human_medium`.

TODO entry 85, the vision half. The text checkpoints cannot see a sprite, so
the only interesting question for this corpus is whether a *typed decision over
the image itself* is worth anything zero-shot: one `choice` over `attrs.MEDIA`,
one forward pass, with a calibrated probability attached.

The answer key is `images.human_medium` and the number to beat is `medium.py`'s
fitted head - 0.877 balanced accuracy over the five kinds with 30+ labels,
against 0.53 for the nearest MEDIA name zero-shot on SigLIP2 cosines
(docs/measured/embedder.md § 4f). Zero-shot against zero-shot is the fair read;
0.877 is what a head trained on these same labels already gets for free from a
vector the corpus already stores.

The fork is a separate package that is also called `laya`, so it cannot share
an environment with the text checkpoint:

    uv venv lv && VIRTUAL_ENV=$PWD/lv uv pip install -e ./laya-vision torchvision \
        psycopg[binary] pillow
    lv/bin/python probes/layavisionprobe.py -n 300
"""
import argparse
import collections
import os
import time

MODEL = os.environ.get("PAD_LAYA_VISION", "thaitea/laya-vision-smolvlm-256m")
# attrs.MEDIA, minus `unclear`: a human who wrote a kind was not unsure, and
# leaving the escape hatch in only gives the model somewhere to hide.
MEDIA = ["pixel art", "digital painting", "vector or flat illustration",
         "line art or sketch", "3d render", "photograph", "screenshot",
         "user interface or text"]


def rows(n, seed):
    import psycopg
    dsn = (os.environ.get("PAD_PG") or "postgresql://juli@/pad").replace("+psycopg", "")
    with psycopg.connect(dsn) as c:
        return c.execute(
            "SELECT coalesce(clean_path, path), human_medium FROM images"
            " WHERE human_medium = ANY(%s) AND coalesce(clean_path, path) <> ''"
            f" ORDER BY (id * 2654435761 + {int(seed)}) %% 100000 LIMIT %s",
            (MEDIA, n)).fetchall()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("-n", type=int, default=300)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--model", default=MODEL)
    a = p.parse_args()

    import laya
    import numpy as np
    from PIL import Image

    agent = laya.load_vlm(a.model)
    q = {"medium": {"type": "choice",
                    "instructions": "What medium is this image? Answer with the"
                                    " technique that covers most of the frame.",
                    "criteria": MEDIA},
         "pixel": {"type": "noul",
                   "instructions": "This image is pixel art: a deliberate grid of"
                                   " hand-placed pixels you could redraw cell by cell."}}

    got, hit, conf, t0 = [], [], [], time.time()
    data = rows(a.n, a.seed)
    for path, label in data:
        try:
            im = Image.open(path).convert("RGB")
        except Exception:
            continue
        r = agent.predict({"image": im}, q)["answers"]
        got.append((label, r["medium"]["choice"], r["pixel"]["noul"]))
        hit.append(r["medium"]["choice"] == label)
        conf.append(r["medium"]["confidence"])
    dt = time.time() - t0

    per = collections.defaultdict(list)
    for lab, ch, _ in got:
        per[lab].append(ch == lab)
    bal = float(np.mean([np.mean(v) for v in per.values()]))
    print(f"{a.model}  n={len(got)} of {len(data)} drawn, seed={a.seed}")
    print(f"accuracy         {np.mean(hit):.3f}")
    print(f"balanced acc     {bal:.3f}   over {len(per)} kinds"
          "   (medium.py's head: 0.877 on 5 kinds, § 4f)")
    t = np.array([p for l, _, p in got if l == "pixel art"])
    f = np.array([p for l, _, p in got if l != "pixel art"])
    if len(t) and len(f):
        auc = float((np.greater.outer(t, f).sum() + .5 * np.equal.outer(t, f).sum())
                    / (len(t) * len(f)))
        print(f"noul P(pixel art) AUC {auc:.3f}   ({len(t)} pixel art, {len(f)} not)")
    print(f"{len(got) / max(dt, 1e-9):.2f} img/s")
    for lab in sorted(per):
        c = collections.Counter(ch for l, ch, _ in got if l == lab)
        print(f"  {lab:28}{np.mean(per[lab]):5.2f}  n={len(per[lab]):4d}  "
              + ", ".join(f"{k}:{v}" for k, v in c.most_common(3)))


if __name__ == "__main__":
    main()
