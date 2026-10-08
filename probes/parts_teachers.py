"""Which teacher can cut a real part? One set of crops, every candidate scored
on it (entry 127, 2026-10-08: the join deck was too slow to label, so the
question is what proposes parts instead of the owner drawing them).

The set is the owner's pair cards graded `a_of_b` / `b_of_a` / `parts`: one
piece they called a part, with the piece it belongs to. The part's outline is
a model's, so IoU >= 0.5 is "found it", not "pixel exact".

    probes/parts_teachers.py set OUT              # N crops, npz + the upscaled png a model sees
    probes/parts_teachers.py points OUT           # 3 taps inside the part -> SAM 3 tracker / SAM 2.1 / colour regions
    probes/parts_teachers.py vlm OUT NAME [HOST MODEL]   # the VLM names the parts and boxes them
    probes/parts_teachers.py text OUT NAME        # SAM 3 concept prompts, the VLM's part names
    probes/parts_teachers.py boxes OUT NAME       # SAM 3 tracker, the VLM's boxes as prompts
    probes/parts_teachers.py sheet OUT            # by-eye sheets of whatever has run
"""
import base64, json, sys
from pathlib import Path
import numpy as np
from PIL import Image

N, SEED, SIDE = 50, 0, 1024
OUT = Path(sys.argv[2])
PARTS_SCHEMA = {"type": "object", "required": ["object", "parts"], "properties": {
    "object": {"type": "string"},
    "parts": {"type": "array", "maxItems": 12, "items": {
        "type": "object", "required": ["name", "box"], "properties": {
            "name": {"type": "string"},
            "box": {"type": "array", "items": {"type": "integer"}, "minItems": 4, "maxItems": 4}}}}}}
# 0-1000 and not pixels: Qwen-VL generations disagree on whether a box is in
# the resized image's pixels or normalised, and asking outright removes the guess
PROMPT = ("This is a crop of pixel art, enlarged. Name the main object, then list its visible parts"
          " (for a person: head, hair, torso, arm, leg, foot, held item, ...; for a thing: its components)."
          " For each part give a tight bounding box [x1, y1, x2, y2] with coordinates from 0 to 1000,"
          " where 0,0 is the top left of the image and 1000,1000 the bottom right. Answer as JSON.")


def iou(a, b):
    return (a & b).sum() / max(1, (a | b).sum())


def items():
    return [dict(np.load(f)) | {"k": f.stem} for f in sorted(OUT.glob("set/*.npz"))]


def down(m, shape):
    """A model's mask at the crop's native grid: a pixel is in when most of it is."""
    return np.asarray(Image.fromarray(m.astype(np.uint8) * 255).resize(shape[::-1], Image.BOX)) >= 128


def taps(m, rng, n=3):
    """Where a person clicks: inside, away from the edge - the deepest half of
    the mask by distance to its border."""
    from scipy import ndimage
    d = ndimage.distance_transform_edt(np.pad(m, 1))[1:-1, 1:-1]
    ys, xs = np.nonzero(d >= np.median(d[m]))
    pick = rng.permutation(len(ys))[:n]
    return [(int(xs[p]), int(ys[p])) for p in pick]


def build():
    from pad import db as D, objects, bg, pg
    db = D.connect()
    pa = {i: [(k, r) for k, r in rs if r in objects.PART] for i, rs in objects.pair_answers(db).items()}
    ids = sorted(i for i, rs in pa.items() if rs)
    rng = np.random.default_rng(SEED)
    paths = dict(db.execute("SELECT id, clean_path FROM images WHERE id = ANY(?)", (ids,)).fetchall())
    (OUT / "set").mkdir(parents=True, exist_ok=True)
    n = 0
    for i in rng.permutation(ids):
        i = int(i)
        key, rel = pa[i][rng.integers(len(pa[i]))]
        lab, a = np.asarray(Image.open(objects.pair_path(i, key))), bg.open_rgba(paths[i])
        if lab.shape != a.shape[:2]:
            continue
        part = lab == (2 if rel == "b_of_a" else 1)
        ys, xs = np.nonzero(lab)
        pad = max(4, (max(np.ptp(ys), np.ptp(xs)) + 1) // 4)
        sl = (slice(max(0, ys.min() - pad), ys.max() + pad + 1), slice(max(0, xs.min() - pad), xs.max() + pad + 1))
        part, obj, a = part[sl], lab[sl] > 0, a[sl]
        # under 16 px a part is a few pixels and no teacher is expected to box it
        if part.sum() < 16 or part.sum() > 0.9 * obj.sum():
            continue
        al = a[..., 3:4].astype(np.uint16)
        rgb = ((a[..., :3] * al + 40 * (255 - al)) // 255).astype(np.uint8)   # on the cards' fixed grey 40
        k = max(1, SIDE // max(part.shape))
        Image.fromarray(rgb).resize((rgb.shape[1] * k, rgb.shape[0] * k), Image.NEAREST).save(OUT / "set" / f"{i}-{key}.png")
        np.savez_compressed(OUT / "set" / f"{i}-{key}.npz", part=part, obj=obj, rgb=rgb,
                            taps=np.array(taps(part, rng)))
        n += 1
        if n == N:
            break
    print(n, "crops")


def regions(rgb, obj, pts):
    """The no-model baseline, the join card's `cut`: the flat-colour regions
    under the taps."""
    from scipy import ndimage
    code = (rgb.astype(np.int64) * [1, 256, 65536]).sum(-1)
    out = np.zeros(obj.shape, bool)
    for x, y in pts:
        lab, _ = ndimage.label((code == code[y, x]) & obj)
        out |= lab == lab[y, x]
    return out


def points():
    import torch
    from transformers import Sam3TrackerModel, Sam3TrackerProcessor, Sam2Model, Sam2Processor
    from pad import util
    dev = util.device()
    res = {}
    for name, M, P, repo in (("sam3", Sam3TrackerModel, Sam3TrackerProcessor, "facebook/sam3"),
                             ("sam2.1", Sam2Model, Sam2Processor, "facebook/sam2.1-hiera-large")):
        model, proc = M.from_pretrained(repo).eval().to(dev), P.from_pretrained(repo)
        for it in items():
            im = Image.open(OUT / "set" / f"{it['k']}.png")
            k = im.width // it["part"].shape[1]
            for n in (1, 3):
                pts = [[[[float(x * k + k / 2), float(y * k + k / 2)] for x, y in it["taps"][:n]]]]
                inp = proc(images=im, input_points=pts, input_labels=[[[1] * n]], return_tensors="pt").to(dev)
                with torch.no_grad(), torch.autocast("cuda", torch.bfloat16, enabled=str(dev).startswith("cuda")):
                    o = model(**inp, multimask_output=True)
                ms = proc.post_process_masks(o.pred_masks.float().cpu(), inp["original_sizes"])[0][0].numpy() > 0
                ms = [down(m, it["part"].shape) for m in ms]
                best = int(o.iou_scores.float().cpu()[0, 0].argmax())
                res.setdefault(it["k"], {})[f"{name}:{n}"] = {
                    "iou": iou(ms[best], it["part"]), "in_obj": iou(ms[best] & it["obj"], it["part"]),
                    "oracle": max(iou(m & it["obj"], it["part"]) for m in ms)}
                np.save(OUT / "set" / f"{it['k']}.{name}{n}.npy", ms[best] & it["obj"])
        del model
        torch.cuda.empty_cache()
    for it in items():
        for n in (1, 3):
            res[it["k"]][f"regions:{n}"] = {"in_obj": iou(regions(it["rgb"], it["obj"], it["taps"][:n]), it["part"])}
    (OUT / "points.json").write_text(json.dumps(res))
    report(res, ("iou", "in_obj", "oracle"))


def report(res, fields):
    from pad import util
    for arm in sorted({a for r in res.values() for a in r}):
        for f in fields:
            v = [r[arm][f] for r in res.values() if arm in r and f in r[arm]]
            if v:
                hit = sum(x >= 0.5 for x in v)
                lo, hi = util.ci(hit, len(v))
                print(f"{arm:14s} {f:7s} IoU>=0.5 {hit}/{len(v)} [{lo:.2f}, {hi:.2f}]  mean IoU {np.mean(v):.3f}", flush=True)


def vlm():
    from pad import attrs, util
    name = sys.argv[3]
    host, model = (sys.argv[4], sys.argv[5]) if len(sys.argv) > 5 else (attrs.LLM, attrs.MODEL)
    res = {}

    def one(it):
        b64 = base64.b64encode((OUT / "set" / f"{it['k']}.png").read_bytes()).decode()
        try:
            return attrs.ask([{"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                              {"type": "text", "text": PROMPT}], model=model, host=host, schema=PARTS_SCHEMA, max_tokens=1200)
        except Exception as e:      # a malformed answer is a miss for that crop, and is counted
            return {"object": f"ERR {e}"[:80], "parts": []}
    its = items()
    for it, ans in zip(its, util.tmap(one, its, 4)):
        h, w = it["part"].shape
        rows = []
        for p in ans["parts"]:
            x1, y1, x2, y2 = (np.clip(p["box"], 0, 1000) / 1000 * [w, h, w, h]).round().astype(int)
            box = np.zeros((h, w), bool)
            box[min(y1, y2):max(y1, y2) + 1, min(x1, x2):max(x1, x2) + 1] = True
            ys, xs = np.nonzero(it["part"])
            gt = np.zeros((h, w), bool)
            gt[ys.min():ys.max() + 1, xs.min():xs.max() + 1] = True
            # box against box is the grounding; box-on-object against the part
            # is what a snap could use without any further model
            rows.append({"name": p["name"], "box": [int(x1), int(y1), int(x2), int(y2)],
                         "box_iou": iou(box, gt), "snap_iou": iou(box & it["obj"], it["part"])})
        res[it["k"]] = {"object": ans["object"], "parts": rows}
        print(it["k"], ans["object"], [(r["name"], round(r["box_iou"], 2)) for r in rows], flush=True)
    (OUT / f"vlm-{name}.json").write_text(json.dumps(res))
    report({k: {name: {"box": max([p["box_iou"] for p in r["parts"]], default=0),
                       "snap": max([p["snap_iou"] for p in r["parts"]], default=0)}} for k, r in res.items()}, ("box", "snap"))
    print("parts named per crop, median", np.median([len(r["parts"]) for r in res.values()]),
          "| crops with none", sum(not r["parts"] for r in res.values()))


def text():
    import torch
    from transformers import Sam3Model, Sam3Processor
    from pad import util
    name, dev = sys.argv[3], util.device()
    named = json.loads((OUT / f"vlm-{name}.json").read_text())
    s3, p3 = Sam3Model.from_pretrained("facebook/sam3").eval().to(dev), Sam3Processor.from_pretrained("facebook/sam3")
    res = {}
    for it in items():
        im = Image.open(OUT / "set" / f"{it['k']}.png")
        prompts = list(dict.fromkeys(p["name"] for p in named[it["k"]]["parts"]))
        best, n, got = 0.0, 0, None
        with torch.no_grad():
            ve = s3.get_vision_features(pixel_values=p3(images=im, return_tensors="pt").pixel_values.to(dev))
            for pr in prompts:
                o = s3(vision_embeds=ve, **p3(text=pr, return_tensors="pt").to(dev))
                o = type(o)(**{k: v.cpu() if torch.is_tensor(v) else v for k, v in o.items()})
                r = p3.post_process_instance_segmentation(o, threshold=0.5, mask_threshold=0.5, target_sizes=[im.size[::-1]])[0]
                for m in r["masks"]:
                    m = down(m.numpy().astype(bool), it["part"].shape) & it["obj"]
                    n += 1
                    if iou(m, it["part"]) > best:
                        best, got = iou(m, it["part"]), pr
        res[it["k"]] = {f"sam3-text:{name}": {"best": best}, "n": n, "prompts": prompts, "got": got}
        print(it["k"], f"{len(prompts)} prompts, {n} masks, best {best:.2f} ({got})", flush=True)
    (OUT / f"text-{name}.json").write_text(json.dumps(res))
    report({k: {a: v for a, v in r.items() if a.startswith("sam3")} for k, r in res.items()}, ("best",))
    print("crops with no mask at all:", sum(r["n"] == 0 for r in res.values()), "of", len(res))


def boxes():
    """The VLM says where, SAM says which pixels: its text prompts found 12 of
    50 parts from the same names, so the box carries the grounding instead."""
    import torch
    from transformers import Sam3TrackerModel, Sam3TrackerProcessor
    from pad import util
    name, dev = sys.argv[3], util.device()
    named = json.loads((OUT / f"vlm-{name}.json").read_text())
    model, proc = Sam3TrackerModel.from_pretrained("facebook/sam3").eval().to(dev), Sam3TrackerProcessor.from_pretrained("facebook/sam3")
    res = {}
    for it in items():
        im = Image.open(OUT / "set" / f"{it['k']}.png")
        k, best = im.width // it["part"].shape[1], 0.0
        for p in named[it["k"]]["parts"]:
            x1, y1, x2, y2 = p["box"]
            if x2 <= x1 or y2 <= y1:
                continue
            inp = proc(images=im, input_boxes=[[[x1 * k, y1 * k, (x2 + 1) * k, (y2 + 1) * k]]], return_tensors="pt").to(dev)
            with torch.no_grad(), torch.autocast("cuda", torch.bfloat16, enabled=str(dev).startswith("cuda")):
                o = model(**inp, multimask_output=False)
            m = proc.post_process_masks(o.pred_masks.float().cpu(), inp["original_sizes"])[0][0, 0].numpy() > 0
            best = max(best, iou(down(m, it["part"].shape) & it["obj"], it["part"]))
        res[it["k"]] = {f"sam3-box:{name}": {"best": best}}
    (OUT / f"boxes-{name}.json").write_text(json.dumps(res))
    report(res, ("best",))


def sheet():
    """Crop | the graded part | SAM 3 from three taps, twenty to a sheet."""
    rows = []
    for it in items():
        f = OUT / "set" / f"{it['k']}.sam33.npy"
        tiles = [it["rgb"]]
        for m in [it["part"]] + ([np.load(f)] if f.exists() else []):
            tiles.append(np.where(m[..., None], it["rgb"] // 3 + [170, 93, 0], it["rgb"] // 2).astype(np.uint8))
        for x, y in it["taps"]:
            tiles[-1][y, x] = [255, 255, 255]
        k = max(1, 160 // max(it["part"].shape))
        im = Image.fromarray(np.concatenate(tiles, 1))
        rows.append(im.resize((im.width * k, im.height * k), Image.NEAREST))
    for s in range(0, len(rows), 10):
        page = Image.new("RGB", (max(r.width for r in rows[s:s + 10]), sum(r.height + 4 for r in rows[s:s + 10])), (20, 20, 20))
        y = 0
        for r in rows[s:s + 10]:
            page.paste(r, (0, y))
            y += r.height + 4
        page.save(OUT / f"sheet{s // 10}.png")


if __name__ == "__main__":
    {"set": build, "points": points, "vlm": vlm, "text": text, "boxes": boxes, "sheet": sheet}[sys.argv[1]]()
