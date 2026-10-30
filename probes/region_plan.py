"""Kill-gate for the owner's region plan (2026-10-30): does a per-quadrant text plan put content where it says?

The owner's idea is an LLM that writes the image down region by region (a lumberjack top left, a stump bottom
right), with the generator then trained on a per-crop SigLIP loss against each region's text. Before any training,
two cheaper questions:

1. Can SigLIP read a quadrant at all? Score the bench reals against plans qwen3-vl wrote *from those reals*. If a
   real's own quadrant does not pick its own text out of four, a crop loss has nothing to pull on (the ceiling).
2. Does Iris already follow region text at draw time? Draw the bench with the plan written into the prompt and
   score the same four-way pick. The arm drawn without it is the chance line for this layout (0.25 if the caption
   alone says nothing about position).

    PAD_LLM_PARALLEL=6 PYTHONPATH=. .venv/bin/python probes/region_plan.py plan      # needs qwen3-vl on the card
    taskset -c 8-19 env PAD_DEVICE=cpu PYTHONPATH=. .venv/bin/python probes/region_plan.py score DIR...
"""
import base64
import io
import json
import os
import pickle
import sys

import numpy as np

BENCH = os.environ.get("BENCH", "scratchpad/scene128")
BASE = os.environ.get("BASE_PROMPTS", "scratchpad/scene128_retr/prompts.json")
OUT = os.environ.get("REGION_OUT", "scratchpad/region_plan")
QUADS = ("top left", "top right", "bottom left", "bottom right")
KEYS = ("tl", "tr", "bl", "br")
SCHEMA = {"type": "object", "required": list(KEYS), "additionalProperties": False,
          "properties": {k: {"type": "string", "maxLength": 120} for k in KEYS}}
ASK = ("This pixel art image is split into four equal quadrants. For each quadrant, say in at most twelve words "
       "what is drawn there: the main objects and their colours. Name only what lies mostly inside that quadrant; "
       "say 'sky' or 'empty background' when that is all there is.")


def quads(a):
    """(H, W, C) -> the four quadrant crops, in QUADS order."""
    h, w = a.shape[0] // 2, a.shape[1] // 2
    return [a[:h, :w], a[:h, w:], a[h:, :w], a[h:, w:]]


def plan():
    from PIL import Image

    from pad import attrs, caption, util
    with open(f"{BENCH}/data.pkl", "rb") as fh:
        rows = pickle.load(fh)

    def one(row):
        im = caption.cap(caption.prepare(Image.fromarray(row[1][..., :3])))
        buf = io.BytesIO()
        im.save(buf, format="PNG")
        url = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
        return attrs.ask([{"type": "text", "text": ASK}, {"type": "image_url", "image_url": {"url": url}}],
                         schema=SCHEMA, max_tokens=300)

    plans = []
    for k, p in enumerate(util.tmap(one, rows, workers=attrs.PARALLEL)):
        plans.append(p)
        if k % 16 == 0:
            print(f"{k}/{len(rows)} {p}", flush=True)
    os.makedirs(OUT, exist_ok=True)
    json.dump(plans, open(f"{OUT}/plans.json", "w"), indent=1)
    base = json.load(open(BASE))
    # the region lines go after the caption body and before the closing style line, where a plan already sits
    out = []
    for (text, w, h), p in zip(base, plans):
        lines = " ".join(f"{q.capitalize()}: {p[k].rstrip('.')}." for q, k in zip(QUADS, KEYS))
        head, _, tail = text.rpartition("\n\n")
        out.append([f"{head}\n\nLayout. {lines}\n\n{tail}", w, h])
    json.dump(out, open(f"{OUT}/prompts.json", "w"), indent=1)
    print(f"wrote {OUT}/plans.json and prompts.json ({len(out)} prompts)")


def score(dirs):
    from PIL import Image

    from pad import embed, util
    plans = json.load(open(f"{OUT}/plans.json"))
    T = embed.query_text([p[k] for p in plans for k in KEYS]).reshape(len(plans), 4, -1)
    with open(f"{BENCH}/data.pkl", "rb") as fh:
        arms = {"reals": [r[1][..., :3] for r in pickle.load(fh)]}
    for d in dirs:
        z = np.load(f"{d}/samples.npz", allow_pickle=True)
        arm = next(k for k in z.files if k not in ("jobs", "cfg", "resid") and not k.startswith("raw_"))
        jobs = z["jobs"][:, 0] if "jobs" in z.files else range(len(z[arm]))
        ims = [None] * len(plans)
        for a, j in zip(z[arm], jobs):
            ims[j] = ims[j] if ims[j] is not None else a[..., :3]  # first seed per prompt
        arms[os.path.basename(d.rstrip("/"))] = ims
    tmp = f"{OUT}/crops"
    os.makedirs(tmp, exist_ok=True)
    for name, ims in arms.items():
        keep = [j for j, a in enumerate(ims) if a is not None]
        paths = []
        for j in keep:
            for q, c in enumerate(quads(ims[j])):
                paths.append(f"{tmp}/{j:03d}_{q}.png")
                Image.fromarray(np.ascontiguousarray(c)).save(paths[-1])
        V = embed.images(paths).reshape(len(keep), 4, -1)
        S = np.einsum("nqd,nkd->nqk", V, T[keep])  # crop q against text k of the same image
        # a plan that repeats a text across quadrants ("empty background" three times) cannot be picked four ways,
        # so the pick is also read on the plans with four distinct texts
        distinct = np.array([len({plans[j][k] for k in KEYS}) == 4 for j in keep])
        for tag, m in (("all", np.ones(len(keep), bool)), ("distinct", distinct)):
            hit = (S[m].argmax(2) == np.arange(4)).sum()
            n = int(m.sum()) * 4
            lo, hi = util.ci(int(hit), n)
            own = np.einsum("nqq->nq", S[m])
            margin = (own - (S[m].sum(2) - own) / 3).mean()
            print(f"{name:40s} {tag:8s} four-way pick {hit / n:.3f} [{lo:.3f}, {hi:.3f}]  "
                  f"own-minus-other cos {margin:+.4f}  n={int(m.sum())}", flush=True)


if __name__ == "__main__":
    plan() if sys.argv[1] == "plan" else score(sys.argv[2:])
