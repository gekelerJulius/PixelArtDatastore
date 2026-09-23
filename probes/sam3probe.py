"""TODO entry 5, step 1: does SAM3 see pixel art at all?

The kill-gate. Prompt each `opus` image with its true subject noun and with a
noun drawn from another image, score by the detector's best box, and take the
AUC over the two populations. Entry 5's incumbent verifier - a whole-image
SigLIP2 cosine - is 0.68-0.76, so anything not clearly above that stops here.

CPU on the E-cores: the card is running entry 0's caption pass, and this is a
few hundred forwards, not a stage.

Superseded as a harness by `pad verify` (TODO entry 25, docs/measured/tag-verification.md
§ 14p), which takes the scorer as an argument and replays this run's stored
scores from sam3probe.json. Kept as the thing that produced them - re-running
SAM3 is 21.4s an image and nothing else here loads it.
"""
import json, os, re, sys, time
import numpy as np, torch
from PIL import Image
from transformers import Sam3Processor, Sam3Model

sys.path.insert(0, "/home/juli/PycharmProjects/PixelArtDatastore")
from pad import bench, db as padb

N = int(sys.argv[1]) if len(sys.argv) > 1 else 200
OUT = sys.argv[2] if len(sys.argv) > 2 else "sam3probe.json"
# a second checkpoint is scored on the *same* (image, true, false) triples as
# the first, so 80 rows is a paired comparison rather than a second sample:
# SAM3.1 only ships the original .pt, converted with the transformers script.
MODEL = os.environ.get("SAM3_MODEL", "facebook/sam3")
PAIRS = os.environ.get("SAM3_PAIRS")

d = padb.connect()
if PAIRS:
    prev = json.load(open(PAIRS))["rows"][:N]
    path = {i: p for i, p in d.execute(
        "SELECT id, COALESCE(clean_path, path) FROM images WHERE id IN"
        f" ({','.join(str(x['id']) for x in prev)})")}
    rows = [(x["id"], path[x["id"]], x["true"]) for x in prev]
    false = [x["false"] for x in prev]
else:
    ids, paths, labels, _, _ = bench.evalset(d, n=10_000, source="opus")
    # one noun per image: the first content word of the hand-written subject.
    # '?' rows (no determinable subject) carry no words and drop out here.
    rows = [(i, p, ws[0]) for i, p, l in zip(ids, paths, labels)
            if (ws := bench.subject_words(l))]
    rng = np.random.default_rng(0)
    rows = [rows[i] for i in rng.permutation(len(rows))[:N]]
    # the false noun comes from another image in the same set, so both
    # populations are drawn from the same vocabulary - a false prompt from an
    # unrelated word list would measure the tokenizer, not the detector.
    nouns = [r[2] for r in rows]
    false = []
    for k, (_, _, w) in enumerate(rows):
        j = int(rng.integers(len(nouns)))
        while nouns[j] == w:
            j = (j + 1) % len(nouns)
        false.append(nouns[j])

proc = Sam3Processor.from_pretrained(MODEL)
model = Sam3Model.from_pretrained(MODEL, dtype="float32").eval()


def best(img, texts):
    """Every signal the model separates, not the one the demo shows.

    `post_process_*` returns `pred_logits.sigmoid() * presence_logits.sigmoid()`
    thresholded, and that product is what looks all-or-nothing: presence is a
    single clamped (+-10) scalar per prompt, so its sigmoid is 0.9999 or
    0.00005 and it gates every box at once. Keep the three apart and let the
    scoring pass decide which one is the verifier.
    """
    inp = proc(images=[img] * len(texts), text=texts, return_tensors="pt")
    with torch.inference_mode():
        out = model(**inp)
    pres = out.presence_logits.sigmoid().flatten()
    cls = out.pred_logits.sigmoid()
    top = cls.argmax(-1)
    # area of the winning query's mask, as a fraction of the image: entry 5's
    # premise is localisation, and a mask that covers everything is not one.
    area = (out.pred_masks[torch.arange(len(texts)), top] > 0).float().mean((-2, -1))
    return [{"presence": float(pres[k]), "cls": float(cls[k, top[k]]),
             "n_cls_50": int((cls[k] > .5).sum()), "area": float(area[k]),
             "score": float(cls[k, top[k]] * pres[k])} for k in range(len(texts))]


def load(p):
    im = Image.open(p).convert("RGB")
    # nearest-neighbour up to >=512: SAM3 is trained on natural images and a
    # 32px sprite resized bilinearly by the processor is a blur, which would
    # measure our interpolation rather than the model.
    s = max(1, -(-512 // max(im.size)))
    return im.resize((im.width * s, im.height * s), Image.NEAREST) if s > 1 else im


t0, scores = time.time(), []
for k, ((i, p, w), f) in enumerate(zip(rows, false)):
    try:
        a, b = best(load(p), [w, f])
    except Exception as e:
        print(f"[{k}] {p}: {e}", flush=True)
        continue
    scores.append({"id": i, "true": w, "false": f,
                   **{"t_" + k: v for k, v in a.items()},
                   **{"f_" + k: v for k, v in b.items()}})
    if k < 5 or k % 25 == 24:
        el = time.time() - t0
        print(f"[{k+1}/{len(rows)}] {el/(k+1):.2f}s/img  {w}="
              f"{a['cls']:.3f}/{a['presence']:.3f} {f}={b['cls']:.3f}/{b['presence']:.3f}",
              flush=True)

t = np.array([s["t_score"] for s in scores])
f = np.array([s["f_score"] for s in scores])
# AUC as the Mann-Whitney statistic: P(true scores above false), ties at half.
auc = (np.greater.outer(t, f).sum() + 0.5 * np.equal.outer(t, f).sum()) / (len(t) * len(f))
print(f"\nn={len(t)}  AUC={auc:.4f}  true p50={np.median(t):.3f} "
      f"false p50={np.median(f):.3f}  {(time.time()-t0)/len(t):.2f}s/img")
json.dump({"auc": auc, "rows": scores}, open(OUT, "w"))
