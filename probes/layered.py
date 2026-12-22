"""Entry 128: is Qwen-Image-Layered any use on pixel art? A kill-gate on 50
held object cards, 25 that cards5 cut right (2-8 objects) and 25 it cut wrong.

(a) as a cut: each layer's alpha > 0.5 on the native grid is one instance,
    scored by `objects.match` against every cut the owner graded right. Bar:
    >= 20 of the 25 wrongs. Which layer is the backdrop is not something the
    model says, so three readings, each more generous than the last: drop the
    bottom layer; drop whichever set of layers scores best (an oracle); the oracle
    with a layer's connected pieces counted apart. A kill on the last is a
    kill on all of them.
(c) as augmentation: of the layers' opaque pixels, the share further than
    dE 5 (CIE76) from every colour of the source, and the share of native
    cells a layer's alpha only half covers. Bar: <= 2% off the palette.
(b), the owner's read of the hidden fill, is only dealt if (c) holds.

Cards with OCR text boxes are left out: `objects_m2f.text_of` drops their
lettering from the label with an exclusion list that lives in that script.

    ./gpu-job.sh layered .venv/bin/python probes/layered.py --run [--n=5]   # pipeline stopped
    .venv/bin/python probes/layered.py --score
"""
import json
import random
import subprocess
import sys
import threading
import time
from itertools import combinations
from pathlib import Path

sys.path.insert(0, ".")
import numpy as np
from PIL import Image

OUT = Path("scratchpad/layered")
CARDS5 = Path("scratchpad/obj_m2f_cards5/best/share0.2/held_cards.json")
RES, LAYERS, STEPS = 640, 4, 50     # the model card's own settings
# one fixed backdrop under alpha and around the sprite: mid-grey, so neither a
# white nor a black sprite vanishes into it (alpha is not a colour)
BACK = 128
GGUF = ("unsloth/Qwen-Image-Layered-GGUF", "qwen-image-layered-Q3_K_M.gguf")    # 9.9 GB: the largest that leaves room for 5x1600 tokens on 12 GB
TEXT = "OzzyGT/qwen-image-layered-bnb-4bit-text-encoder"
BASE = "Qwen/Qwen-Image-Layered"


def big(lab, minor=0.02):
    return int(sum((lab == k).sum() >= minor * (lab > 0).sum() for k in np.unique(lab)[1:]))


def sample(db, per=25, seed=128):
    """[(id, path, 'right' | 'wrong')]: cards5's held cards without text."""
    from pad import objects
    per_card = json.loads(CARDS5.read_text())["per"]
    text = json.loads((objects._dir() / "text.json").read_text())
    halves = {"right": [], "wrong": []}
    for i, v in sorted(per_card.items(), key=lambda kv: int(kv[0])):
        if i in text:
            continue
        ok = v[1] if isinstance(v, list) else v     # right by any cut the owner kept
        n = big(np.asarray(Image.open(objects.refs(int(i))[0])))
        if ok and 2 <= n <= 8:
            halves["right"].append(int(i))
        elif not ok and n:
            halves["wrong"].append(int(i))
    rng = random.Random(seed)
    picked = {i: h for h, ids in halves.items() for i in rng.sample(ids, min(per, len(ids)))}
    paths = dict(db.execute("SELECT id, clean_path FROM images WHERE id = ANY(?)", (list(picked),)).fetchall())
    return [(i, paths[i], picked[i]) for i in sorted(picked)]


def bucket(w, h):
    from diffusers.pipelines.qwenimage.pipeline_qwenimage_layered import calculate_dimensions
    return calculate_dimensions(RES * RES, w / h)


def canvas(a):
    """(RGBA image for the model, k, x, y): the native RGBA `a` over BACK,
    enlarged by the integer k with NEAREST and centred on a BACK canvas of the
    very bucket the pipeline would resize to, so its own resize is the
    identity and every native pixel is a k x k cell of the output. k = 0 when
    the image is larger than the bucket: then the pipeline's resize is the
    model's business, and nothing reads the grid."""
    h, w = a.shape[:2]
    al = a[..., 3:].astype(np.float32) / 255
    rgb = (a[..., :3] * al + BACK * (1 - al)).round().astype(np.uint8)
    # the bucket of a bucket is not always itself (162x36 -> 1344x288 -> 1376x288,
    # and the first card ran ungridded for it), so walk to the one that is
    W, H = bucket(w, h)
    for _ in range(8):
        if bucket(W, H) == (W, H):
            break
        W, H = bucket(W, H)
    k = min(W // w, H // h)
    if k < 1 or bucket(W, H) != (W, H):
        return Image.fromarray(rgb).convert("RGBA"), 0, 0, 0
    can = np.full((H, W, 3), BACK, np.uint8)
    x, y = (W - w * k) // 2, (H - h * k) // 2
    can[y:y + h * k, x:x + w * k] = rgb.repeat(k, 0).repeat(k, 1)
    return Image.fromarray(can).convert("RGBA"), k, x, y


def cells(m, shape, k, x, y):
    """A layer plane of the output as the mean of each native pixel's cell."""
    h, w = shape
    if not k:   # no grid to read: the nearest output pixel
        return np.asarray(Image.fromarray(m).resize((w, h), Image.NEAREST)).astype(np.float32)
    return m[y:y + h * k, x:x + w * k].reshape(h, k, w, k).mean((1, 3))


def paint(masks, drop=(), parts=False):
    """Instance labels from the layers' native masks, bottom first, an upper
    layer hiding the lower. `parts` numbers a layer's connected pieces apart."""
    from scipy import ndimage
    lab = np.zeros(masks[0].shape, np.int32)
    for j, m in enumerate(masks):
        if j not in drop:
            lab[m] = j + 1
    if parts:
        out = np.zeros_like(lab)
        for j in np.unique(lab)[1:]:
            l, n = ndimage.label(lab == j)
            out += np.where(l > 0, l + out.max(), 0)
        lab = out
    return lab


def off_palette(rgb, src, de=5.0):
    """Per pixel of `rgb` (n, 3 uint8): further than `de` (CIE76) from every
    colour in `src`. CIE76 because it is a metric a KD-tree can search; at
    dE 5 it and CIEDE2000 disagree by less than the bar is wide."""
    from scipy.spatial import cKDTree
    from skimage.color import rgb2lab
    lab = lambda c: rgb2lab(c.reshape(-1, 1, 3).astype(np.float64) / 255).reshape(-1, 3)
    return cKDTree(lab(src)).query(lab(rgb))[0] > de


def load():
    import torch
    import gguf
    from diffusers import GGUFQuantizationConfig, QwenImageLayeredPipeline, QwenImageTransformer2DModel
    from huggingface_hub import hf_hub_download
    from transformers import Qwen2_5_VLForConditionalGeneration
    torch.set_float32_matmul_precision("high")
    tr = QwenImageTransformer2DModel.from_single_file(
        hf_hub_download(*GGUF), quantization_config=GGUFQuantizationConfig(compute_dtype=torch.bfloat16),
        torch_dtype=torch.bfloat16, config=BASE, subfolder="transformer")
    # diffusers 0.41 dequantises GGUF weights inside its Linear only, so the one
    # nn.Embedding this model adds (layered or not, 2 x 3072, stored BF16)
    # arrives as its raw bytes, 2 x 6144, and the first step dies on the add
    emb = tr.time_text_embed.addition_t_embedding
    raw = next(t for t in gguf.GGUFReader(hf_hub_download(*GGUF)).tensors if t.name.endswith("addition_t_embedding.weight"))
    assert raw.tensor_type.name == "BF16", raw.tensor_type
    emb.weight = torch.nn.Parameter(torch.from_numpy(np.array(raw.data)).view(torch.bfloat16), requires_grad=False)
    assert emb.weight.shape == (2, 3072), emb.weight.shape
    te = Qwen2_5_VLForConditionalGeneration.from_pretrained(TEXT, torch_dtype=torch.bfloat16)
    pipe = QwenImageLayeredPipeline.from_pretrained(BASE, transformer=tr, text_encoder=te, torch_dtype=torch.bfloat16)
    # the text encoder (6.2 GB) and the transformer (9.9 GB) do not fit together
    pipe.enable_model_cpu_offload()
    return pipe


def smi(stop, got):
    while not stop.wait(5):
        got.append([float(v) for v in subprocess.run(
            ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,power.draw", "--format=csv,noheader,nounits"],
            capture_output=True, text=True).stdout.split(",")])


def run(rows):
    import torch
    from pad import bg, features
    pipe = load()
    for n, (i, path, half) in enumerate(rows):
        d = OUT / str(i)
        if (d / "meta.json").exists():
            continue
        a = bg.open_rgba(path)
        s = features.pixel_scale(a)
        a = a[::s, ::s]
        im, k, x, y = canvas(a)
        stop, got = threading.Event(), []
        threading.Thread(target=smi, args=(stop, got), daemon=True).start()
        t = time.time()
        with torch.inference_mode():
            layers = pipe(image=im, generator=torch.Generator("cuda").manual_seed(128), true_cfg_scale=4.0,
                          negative_prompt=" ", num_inference_steps=STEPS, layers=LAYERS, resolution=RES,
                          cfg_normalize=True, use_en_prompt=True).images[0]
        t = time.time() - t
        stop.set()
        d.mkdir(parents=True, exist_ok=True)
        im.save(d / "in.png")
        for j, l in enumerate(layers):
            l.save(d / f"{j}.png")
        g = np.array(got) if got else np.zeros((1, 3))
        meta = {"id": i, "half": half, "scale": s, "k": k, "x": x, "y": y, "shape": a.shape[:2], "s": round(t, 1),
                "util": round(g[:, 0].mean(), 1), "mem": g[:, 1].max(), "watt": round(g[:, 2].mean(), 1)}
        (d / "meta.json").write_text(json.dumps(meta))
        print(f"{n + 1}/{len(rows)}", meta, flush=True)


def score():
    from pad import bg, objects, util
    from pad import db as dbm
    pairs = objects.pair_answers(dbm.connect())
    a_res = {"right": [], "wrong": []}
    off = []
    for f in sorted(OUT.glob("*/meta.json")):
        m = json.loads(f.read_text())
        i, s, shape, geo = m["id"], m["scale"], tuple(m["shape"]), (m["k"], m["x"], m["y"])
        ls = [np.asarray(Image.open(p).convert("RGBA")) for p in sorted(f.parent.glob("[0-9].png"))]
        alpha = [cells(l[..., 3], shape, *geo) / 255 for l in ls]
        masks = [al > 0.5 for al in alpha]
        # the card's own cut at its top level, then every other cut kept right: `objects_m2f.held_refs`
        refs = [np.asarray(Image.open(r)).astype(np.int32) for r in objects.refs(i)]
        refs[0] = objects.pair_levels(i, refs[0], pairs.get(i, ()))[0]
        refs = [r[::s, ::s] for r in refs]
        if refs[0].shape != shape:
            print("shape", i, refs[0].shape, shape)
            continue
        hit = lambda **kw: any(objects.match(paint(masks, **kw), r) for r in refs)
        # any set of layers may be backdrop: the canvas's own margin takes one
        # and a panel behind the sprite another (465856: margin, panel, text, figure)
        drops = [d for n in range(len(masks)) for d in combinations(range(len(masks)), n)]
        a_res[m["half"]].append((hit(drop=(0,)), any(hit(drop=d) for d in drops),
                                 any(hit(drop=d, parts=p) for d in drops for p in (False, True))))
        # (c) at the output's own resolution, inside the image's box
        src = bg.open_rgba(dict(ROWS)[i])[::s, ::s]
        src = np.unique(np.vstack([src[src[..., 3] > 0][:, :3], [[BACK] * 3]]), axis=0)
        k, x, y = geo
        box = (slice(y, y + shape[0] * k), slice(x, x + shape[1] * k)) if k else (slice(None), slice(None))
        op = [l[box][l[box][..., 3] > 127][:, :3] for l in ls]
        bad = off_palette(np.vstack(op), src) if sum(map(len, op)) else np.zeros(0, bool)
        soft = np.concatenate([(al[al > 0.1] < 0.9) for al in alpha]) if k else np.zeros(0, bool)
        off.append((i, m["half"], float(bad.mean()) if len(bad) else None, float(soft.mean()) if len(soft) else None))
        print(i, m["half"], "pieces", big(refs[0]), "layers", [int(x.sum()) for x in masks], a_res[m["half"]][-1],
              "off-palette", off[-1][2], "soft cells", off[-1][3], flush=True)
    for half, r in a_res.items():
        for name, col in zip(("bottom layer dropped", "oracle drop", "oracle drop + pieces"), zip(*r)):
            lo, hi = util.ci(sum(col), len(col))
            print(f"(a) {half}: {name} {sum(col)}/{len(col)} [{lo:.3f}, {hi:.3f}]")
    v = np.array([o[2] for o in off if o[2] is not None])
    lo, hi = util.ci(int((v <= 0.02).sum()), len(v))
    print(f"(c) off-palette share of opaque layer pixels: median {np.median(v):.3f}, p10 {np.percentile(v, 10):.3f},"
          f" images <= 2%: {(v <= 0.02).sum()}/{len(v)} [{lo:.3f}, {hi:.3f}]")
    v = np.array([o[3] for o in off if o[3] is not None])
    print(f"(c) half-covered native cells of a layer: median {np.median(v):.3f} over {len(v)} images on the grid")
    ms = [json.loads(f.read_text()) for f in OUT.glob("*/meta.json")]
    print(f"rate: {np.median([m['s'] for m in ms]):.0f} s/img median, card {np.mean([m['util'] for m in ms]):.0f}%"
          f" {np.mean([m['watt'] for m in ms]):.0f} W, peak {max(m['mem'] for m in ms):.0f} MiB")


if __name__ == "__main__":
    from itertools import zip_longest

    from pad import db as dbm
    FULL = sample(dbm.connect())
    ROWS = [r[:2] for r in FULL]
    if "--run" in sys.argv:
        n = next((int(a[4:]) for a in sys.argv if a.startswith("--n=")), None)
        # wrongs and rights alternate, so a stopped run has both halves
        halves = [[r for r in FULL if r[2] == h] for h in ("wrong", "right")]
        run([r for pair in zip_longest(*halves) for r in pair if r][:n])
    else:
        print({h: sum(r[2] == h for r in FULL) for h in ("right", "wrong")})
        if "--score" in sys.argv:
            score()
