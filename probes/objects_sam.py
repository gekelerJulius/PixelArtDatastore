"""Can a promptable segmenter part what `objects.islands` merges? SAM 3 concept
prompts (generic + the card's own noun) and SAM 2.1's automatic masks on the
obj cards the islands cannot fix, rendered for a by-eye read: a student
distilled from a teacher that fails them would fail them too (TODO 118).

    PYTHONPATH=. .venv/bin/python probes/objects_sam.py OUTDIR    # PAD_DEVICE=cpu: ~13s + ~30s/image
"""
import sys, time
import numpy as np, torch
from PIL import Image
from pad import db as D, bg, caption, util

OUT = sys.argv[1]
GENERIC = ["character", "object", "item"]
CARDS = {362911: "spaceship", 485372: "character", 586020: "item", 511323: "panel",
         439259: "helmet", 511795: "woman", 446035: "skull", 3110136: "disc",
         4357962: "cake"}   # the last one is right today: the control


def paint(a, masks):
    """Each mask one golden-angle hue over a dimmed copy, largest first so a
    small one inside a big one stays visible."""
    base = a[..., :3] * (a[..., 3:] / 255) + 40 * (1 - a[..., 3:] / 255)
    over = base / 3
    for k, m in enumerate(sorted(masks, key=lambda m: -m.sum())):
        h = (k + 1) * 0.618 % 1
        c = np.array([np.cos(2 * np.pi * (h - t)) for t in (0, 1 / 3, 2 / 3)]) * 90 + 150
        over = np.where(m[..., None], 0.3 * base + 0.7 * c, over)
    both = np.concatenate([base, np.full((a.shape[0], 2, 3), 255), over], 1).astype(np.uint8)
    k = max(1, 512 // max(a.shape[:2]))
    im = Image.fromarray(both)
    return im.resize((im.width * k, im.height * k), Image.NEAREST)


def dedupe(masks, iou=0.7):
    keep = []
    for m in sorted(masks, key=lambda m: -m.sum()):
        if all((m & k).sum() / max(1, (m | k).sum()) < iou for k in keep):
            keep.append(m)
    return keep


db = D.connect()
paths = dict(db.execute("SELECT id, clean_path FROM images WHERE id = ANY(?)", (list(CARDS),)).fetchall())

from transformers import Sam3Model, Sam3Processor, pipeline
dev = util.device()
s3 = Sam3Model.from_pretrained("facebook/sam3").eval().to(dev)
p3 = Sam3Processor.from_pretrained("facebook/sam3")
gen = pipeline("mask-generation", model="facebook/sam2.1-hiera-large", device=dev)

for i, noun in CARDS.items():
    a = bg.open_rgba(paths[i])
    im = caption.prepare(paths[i])          # integer NEAREST up, never a bicubic blur
    t0 = time.time()
    found = []
    with torch.no_grad():
        ve = s3.get_vision_features(pixel_values=p3(images=im, return_tensors="pt").pixel_values.to(dev))
        for pr in dict.fromkeys(GENERIC + [noun]):
            o = s3(vision_embeds=ve, **p3(text=pr, return_tensors="pt").to(dev))
            # its post-process upsamples every query's mask to the target as
            # int64: 5.9 GB on the card for a 10,004px montage
            o = type(o)(**{k: v.cpu() if torch.is_tensor(v) else v for k, v in o.items()})
            r = p3.post_process_instance_segmentation(o, threshold=0.5, mask_threshold=0.5,
                                                      target_sizes=[a.shape[:2]])[0]
            found += [m.cpu().numpy().astype(bool) for m in r["masks"]]
    if str(dev).startswith("cuda"):
        torch.cuda.synchronize()
    t3 = time.time() - t0
    s3m = dedupe(found)
    paint(a, s3m).save(f"{OUT}/{i}_sam3.png")
    t0 = time.time()
    r = gen(im, points_per_batch=64, pred_iou_thresh=0.88)
    auto = [np.asarray(Image.fromarray(np.asarray(m, np.uint8) * 255).resize(a.shape[1::-1], Image.BOX)) >= 128
            for m in r["masks"]]
    # an automatic mask of the whole frame or of the backdrop is not an object
    auto = dedupe([m for m in auto if 4 <= m.sum() < 0.6 * m.size])
    paint(a, auto).save(f"{OUT}/{i}_sam2.png")
    print(i, noun, f"sam3 {len(s3m)} in {t3:.1f}s, sam2 auto {len(auto)} in {time.time() - t0:.1f}s", flush=True)
