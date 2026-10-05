"""Is there a cut short of a trained student that scores like SAM 3 on the obj
deck's student-mask cards? Each arm's top-level cut of the 100 cards is
compared with the stored pieces the owner graded: a cut that matches inherits
the owner's answer, and one that moves is rendered beside them for a read
(TODO 118). Arms: the student mask at stricter thresholds (no model added),
and SAM 3 fp16 on generic prompts, on generic + the caption's nouns (61% of
student-mask images have a caption), and on generic + the nouns the stored
vector reads zero-shot through `pixel_nouns` (every image has one); and
SAM 3 only splitting the student's pieces (`split`). § 14he.

    PYTHONPATH=. .venv/bin/python probes/objects_sam_deck.py OUTDIR   # GPU, ~2 min
"""
import json, pickle, sys, time
import numpy as np, torch
from PIL import Image
from pad import db as D, bg, caption, objects, util

OUT = sys.argv[1]
GENERIC = ["character", "object"]
ARMS = ("stored", "student192", "student240", "sam3", "sam3+nouns", "sam3+zs", "sam3+both")
# a caption noun that names the picture, not a thing in it
NOT_THINGS = {"art", "image", "illustration", "background", "style", "pixel", "color", "colour", "colors",
              "design", "scene", "picture", "view", "shade", "shades", "detail", "details", "appearance",
              "effect", "palette", "outline", "edge", "edges", "top", "bottom", "left", "right", "side",
              "center", "front", "body", "head", "eye", "eyes", "hand", "hands", "arm", "arms", "leg", "legs",
              "hair", "face", "pattern", "shape", "shapes", "line", "lines", "texture", "tone", "tones", "theme",
              "perspective", "row", "grid", "formation", "frame", "sheet", "set", "series", "variety", "type",
              "types", "sprite", "sprites", "space", "area", "part", "parts", "piece", "pieces", "light", "shadow"}


def nouns(text, k=6):
    """The caption's thing-nouns, most mentioned first."""
    import spacy
    global _nlp
    _nlp = globals().get("_nlp") or spacy.load("en_core_web_sm")
    seen = {}
    for t in _nlp(text):
        w = t.lemma_.lower()
        if t.pos_ == "NOUN" and w.isalpha() and w not in NOT_THINGS:
            seen[w] = seen.get(w, 0) + 1
    return sorted(seen, key=lambda w: -seen[w])[:k]


def top_level(masks, shape):
    """SAM's instances as one label image: a mask mostly inside a bigger one
    is a part or a held thing, which the deck grades as its bearer's. Its
    overlap with every kept mask is one bincount over the label image - a
    pairwise test stalled minutes on a card where "text" found hundreds."""
    lab = np.zeros(shape, np.int32)
    n = 0
    for m in sorted(masks, key=lambda m: -m.sum()):
        if m.sum() >= objects.SPECK and np.bincount(lab[m])[1:].max(initial=0) < 0.8 * m.sum():
            n += 1
            lab[m] = n      # largest first, so a smaller neighbour wins the overlap
    return objects._renumber(lab)


def split(stored, inst, share, inside=0.6):
    """The student's pieces, each cut where SAM finds two or more instances
    in it holding `share` of the piece and mostly inside it: SAM only parts,
    so it cannot drop the text and props the stored cut keeps."""
    from scipy import ndimage
    out, n = np.zeros_like(stored), 0
    for p in range(1, stored.max() + 1):
        P = stored == p
        ks = [k for k in np.unique(inst[P]) if k and (inst[P] == k).sum() >= share * P.sum()
              and (inst[P] == k).sum() >= inside * (inst == k).sum()]
        if len(ks) < 2:
            n += 1
            out[P] = n
            continue
        held = np.where(P & np.isin(inst, ks), inst, 0)
        iy, ix = ndimage.distance_transform_edt(held == 0, return_indices=True)[1]
        for k in ks:
            n += 1
            out[P & (held[iy, ix] == k)] = n
    return objects._renumber(out)


def zero_shot(db, ids, k=4):
    """Each image's top `k` of the 2,000-noun vocabulary by its stored
    `emb_image` vector against `pixel_nouns`' text tower: no file read."""
    from pad import embed
    V = [w for w in json.load(open("probes/content_vocab.json"))["wide"] if w not in NOT_THINGS]
    T = embed.query_text([f"pixel art of a {w}" for w in V], "pixel_nouns")
    out = {}
    for i, v in db.execute("SELECT image_id, v FROM emb_image WHERE image_id = ANY(?)", (ids,)).fetchall():
        v = np.asarray(v.to_numpy() if hasattr(v, "to_numpy") else v, np.float32)
        out[i] = [V[j] for j in np.argsort(-(T @ v))[:k]]
    return out


db = D.connect()
rows = db.execute(
    "SELECT c.image_id, i.clean_path, i.was_lossy, s.meta->'grid',"
    " (SELECT a.value FROM answers a WHERE a.image_id = c.image_id AND a.task = 'f:obj' ORDER BY a.at DESC LIMIT 1),"
    " (SELECT x.text FROM captions x WHERE x.image_id = c.image_id"
    "   ORDER BY array_position(ARRAY['merged','qwen3-vl','florence2'], x.model) NULLS LAST LIMIT 1)"
    " FROM image_facts c JOIN images i ON i.id = c.image_id LEFT JOIN image_side s ON s.image_id = i.id"
    " WHERE c.attr = ? AND pad_json(c.value)->>'source' = 'student' AND pad_json(c.value)->>'deck' IS NULL ORDER BY c.image_id",
    (objects.CARD,)).fetchall()
print(len(rows), "student cards", flush=True)

ZS = zero_shot(db, [r[0] for r in rows])
from transformers import Sam3Model, Sam3Processor
dev = util.device()
st = bg.student()
s3 = Sam3Model.from_pretrained("facebook/sam3", torch_dtype=torch.float16).to(dev).eval()
p3 = Sam3Processor.from_pretrained("facebook/sam3")

res, tv, tp, npr = {}, 0.0, 0.0, 0
for k, (i, path, lossy, grid, ans, text) in enumerate(rows):
    t00 = time.time()
    a = bg.open_rgba(path)
    stored = np.asarray(Image.open(objects._dir() / f"{i}.png")).astype(np.int32)
    prob = bg.subject(st, path, a.shape[:2], 512)
    r = {"ans": ans, "stored": stored, "nouns": nouns(text) if text else [], "zs": ZS.get(i, [])}
    for t in (192, 240):
        r[f"student{t}"] = objects.islands(a, prob >= t, False, bool(lossy), grid)
    found = {}
    with torch.no_grad():
        t0 = time.time()
        ve = s3.get_vision_features(pixel_values=p3(images=caption.prepare(path), return_tensors="pt")
                                    .pixel_values.to(dev, torch.float16))
        torch.cuda.synchronize(); tv += time.time() - t0; t0 = time.time()
        for pr in dict.fromkeys(GENERIC + r["nouns"] + r["zs"]):
            o = s3(vision_embeds=ve, **p3(text=pr, return_tensors="pt").to(dev))
            # post-process on the CPU: it upsamples every query to the target as int64 (5.9 GB on a montage)
            o = type(o)(**{q: v.float().cpu() if torch.is_tensor(v) and v.is_floating_point() else
                           (v.cpu() if torch.is_tensor(v) else v) for q, v in o.items()})
            pp = p3.post_process_instance_segmentation(o, threshold=0.5, mask_threshold=0.5,
                                                       target_sizes=[a.shape[:2]])[0]
            found[pr] = [(m.numpy().astype(bool), float(s)) for m, s in zip(pp["masks"], pp["scores"])]
            npr += 1
        torch.cuda.synchronize(); tp += time.time() - t0
    r["found"] = found
    for arm, prs in (("sam3", GENERIC), ("sam3+nouns", GENERIC + r["nouns"]), ("sam3+zs", GENERIC + r["zs"]),
                     ("sam3+both", list(found))):
        ms = [x for p in prs for x in found.get(p, [])]
        r[arm] = top_level([m for m, _ in ms], a.shape[:2])
    res[i] = r
    print(k, i, ans, r["nouns"], r["zs"], {q: int(r[q].max()) for q in ARMS},
          f"vision {tv / (k + 1):.3f}s, {tp / max(1, npr):.3f}s/prompt, card {time.time() - t00:.1f}s {a.shape[:2]}", flush=True)

for r in res.values():
    for share in (0.05, 0.1, 0.2):
        r[f"split{share}"] = split(r["stored"], r["sam3+nouns"], share)
pickle.dump(res, open(f"{OUT}/cuts.pkl", "wb"))
def sheet(arm, ids, T=330):
    """The moved cards, image | stored cut | arm's cut, nine to a sheet."""
    from PIL import ImageDraw
    paths = dict(db.execute("SELECT id, clean_path FROM images WHERE id = ANY(?)", (ids,)).fetchall())
    tiles = []
    for i in ids:
        a = bg.open_rgba(paths[i])
        al = a[..., 3:4] / 255.0
        base = a[..., :3] * al + 40 * (1 - al)
        cols = [base]
        for lab in (res[i]["stored"], res[i][arm]):
            h = (np.arange(lab.max() + 1) * 0.618) % 1
            pal = np.stack([np.cos(2 * np.pi * (h - t)) for t in (0, 1 / 3, 2 / 3)], 1) * 90 + 150
            cols += [np.full((a.shape[0], 2, 3), 255), np.where(lab[..., None] > 0, 0.3 * base + 0.7 * pal[lab], base / 4)]
        im = Image.fromarray(np.concatenate(cols, 1).astype(np.uint8))
        k = T / max(im.size)
        im = im.resize((max(1, int(im.width * k)), max(1, int(im.height * k))), Image.NEAREST if k >= 1 else Image.BOX)
        t = Image.new("RGB", (T, T + 14))
        t.paste(im, (0, 14))
        ImageDraw.Draw(t).text((2, 1), f"{i} {res[i]['ans']} {res[i]['stored'].max()}->{res[i][arm].max()}", fill=(255, 255, 0))
        tiles.append(t)
    for p in range(0, len(tiles), 9):
        sh = Image.new("RGB", (3 * T, 3 * (T + 14)))
        for k, t in enumerate(tiles[p:p + 9]):
            sh.paste(t, ((k % 3) * T, (k // 3) * (T + 14)))
        sh.save(f"{OUT}/{arm}_{p // 9}.png")


for arm in ARMS[1:] + ("split0.05", "split0.1", "split0.2"):
    # a split arm only ever parts the stored pieces, so pixel-exact `same` says which moved
    eq = objects.same if arm.startswith("split") else objects.match
    moved = [i for i, r in res.items() if not eq(r[arm], r["stored"])]
    print(f"{arm}: {len(moved)} moved -", ", ".join(f"{i} {res[i]['ans']}" for i in moved
                                                  if len(moved) < 30 or res[i]["ans"] != "right"), flush=True)
    sheet(arm, moved)
json.dump({"vision_s": tv / len(rows), "prompt_s": tp / npr, "prompts": npr / len(rows)},
          open(f"{OUT}/timing.json", "w"))
