"""A VLM draws pixel art by hand (owner's idea, 2026-10-30): palette first, then pixels, revised against our critics.

qwen3-vl picks a palette and lays the image out as painted shapes (structured output), then loops:
it is shown the image as drawn, the grid with row numbers, and the critics' read - SigLIP real head P(real)
(`probes/siglip_head.py`), the taste model's 1-5 score (`pad.pref`'s ridge on the owner's cards) and the pixel
statistics we gate on (colours used, orphan pixels, dither) - and answers with palette changes, shapes, row rewrites and
single-pixel edits. Palette and grid are exact by construction; the question is whether a language model can place
pixels well enough to pass the critics. Stops at P(real) >= 0.5 and pref >= 4, or after ITERS turns.

One call a pixel would be 2,304 calls for a 48x48 canvas before any revision, so each turn carries a list of edits.
Rows are capped at 64 because one request has the server's whole 12,288-token context and a 64-row grid is ~2k.

    taskset -c 8-19 env PAD_DEVICE=cpu OMP_NUM_THREADS=12 PYTHONPATH=. .venv/bin/python probes/vlm_draw.py "a knight..."
"""
import base64
import io
import json
import os
import pickle
import sys

import numpy as np

SIZE = int(os.environ.get("SIZE", "48"))
COLOURS = int(os.environ.get("COLOURS", "16"))
ITERS = int(os.environ.get("ITERS", "40"))
OUT = os.environ.get("VLM_DRAW_OUT", "scratchpad/vlm_draw")
HEAD = os.environ.get("GUIDE_HEAD", "scratchpad/sguide/head.npz")
# qwen3-vl-4b at temperature 0 repeated one rect until max_tokens; the 8B and a little sampling break the loop
MODEL = os.environ.get("VLM", "qwen3-vl-8b")
TEMP = float(os.environ.get("TEMP", "0.7"))
DIGITS = "0123456789abcdefghijklmnopqrstuv"[:COLOURS]
HEX = {"type": "string", "pattern": "^#[0-9a-f]{6}$"}
ROW = {"type": "string", "minLength": SIZE, "maxLength": SIZE}
SHAPE = {"type": "object", "additionalProperties": False, "required": ["kind", "xy", "c"], "properties": {
    "kind": {"enum": ["rect", "ellipse", "polygon", "line"]},
    "xy": {"type": "array", "items": {"type": "integer", "minimum": 0, "maximum": SIZE - 1}, "minItems": 4, "maxItems": 16},
    "c": {"type": "integer", "minimum": 0, "maximum": COLOURS - 1}}}
# a raster written blind is beyond qwen3-vl-4b: asked for all rows first, it wrote one colour sixteen times and
# 2,304 zeros. Shapes are the layout; rows and pixels are the finish.
FIRST = {"type": "object", "additionalProperties": False, "required": ["plan", "palette", "shapes"], "properties": {
    "plan": {"type": "string", "maxLength": 400},
    "palette": {"type": "array", "items": HEX, "minItems": 4, "maxItems": COLOURS},
    "shapes": {"type": "array", "items": SHAPE, "minItems": 3, "maxItems": 60}}}
EDIT = {"type": "object", "additionalProperties": False, "required": ["critique", "palette", "shapes", "rows", "pixels"], "properties": {
    "critique": {"type": "string", "maxLength": 300},
    "shapes": {"type": "array", "items": SHAPE, "maxItems": 20},
    "palette": {"type": "array", "maxItems": COLOURS, "items": {"type": "object", "additionalProperties": False,
                "required": ["i", "hex"], "properties": {"i": {"type": "integer", "minimum": 0, "maximum": COLOURS - 1}, "hex": HEX}}},
    "rows": {"type": "array", "maxItems": SIZE, "items": {"type": "object", "additionalProperties": False,
             "required": ["y", "row"], "properties": {"y": {"type": "integer", "minimum": 0, "maximum": SIZE - 1}, "row": ROW}}},
    "pixels": {"type": "array", "maxItems": 200, "items": {"type": "object", "additionalProperties": False,
               "required": ["x", "y", "c"], "properties": {"x": {"type": "integer", "minimum": 0, "maximum": SIZE - 1},
                                                           "y": {"type": "integer", "minimum": 0, "maximum": SIZE - 1},
                                                           "c": {"type": "integer", "minimum": 0, "maximum": COLOURS - 1}}}}}}
RULES = (f"You are drawing a {SIZE}x{SIZE} pixel art image, one palette index per pixel, written as {SIZE} rows of "
         f"{SIZE} characters from '{DIGITS}' (index into the palette). Good pixel art: a small deliberate palette with "
         "hue-shifted ramps, clean outlines, no stray single pixels, flat areas with shading in clusters, dithering only "
         "where it means a texture or a gradient.")


def parse_row(s):
    """A row string to palette indices; an unknown character or a short row is padded with index 0."""
    r = [DIGITS.index(c) if c in DIGITS else 0 for c in s[:SIZE]]
    return r + [0] * (SIZE - len(r))


def shapes(grid, items):
    """Paint shapes in order onto the index grid; ImageDraw on mode L does not antialias, so every pixel is one index."""
    from PIL import Image, ImageDraw
    im = Image.fromarray(grid.astype(np.uint8), "L")
    d = ImageDraw.Draw(im)
    for sh in items:
        c, xy = sh["c"], sh["xy"]
        pts = list(zip(xy[0::2], xy[1::2]))
        if sh["kind"] in ("rect", "ellipse"):
            (x0, y0), (x1, y1) = pts[0], pts[1]
            box = (min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))
            (d.rectangle if sh["kind"] == "rect" else d.ellipse)(box, fill=c)
        elif sh["kind"] == "polygon" and len(pts) >= 3:
            d.polygon(pts, fill=c)
        else:
            d.line(pts, fill=c)
    grid[:] = np.asarray(im)


def apply(grid, pal, ans):
    """One EDIT answer applied in place: palette entries, shapes, whole rows, then single pixels."""
    for p in ans.get("palette", []):
        while len(pal) <= p["i"]:
            pal.append(pal[-1])
        pal[p["i"]] = p["hex"]
    shapes(grid, ans.get("shapes", []))
    for r in ans.get("rows", []):
        grid[r["y"]] = parse_row(r["row"])
    for p in ans.get("pixels", []):
        grid[p["y"], p["x"]] = p["c"]
    np.minimum(grid, len(pal) - 1, out=grid)


def render(grid, pal):
    rgb = np.array([[int(h[k:k + 2], 16) for k in (1, 3, 5)] for h in pal], np.uint8)
    return rgb[grid]


def stats(grid, pal):
    """The pixel statistics fed back: what a reviewer of pixel art flags first."""
    from pad import dither
    a = render(grid, pal).astype(np.int16)
    pad = np.pad(grid, 1, mode="edge")
    nb = np.stack([pad[:-2, 1:-1], pad[2:, 1:-1], pad[1:-1, :-2], pad[1:-1, 2:]])
    orphan = (nb != grid).all(0)
    used, cnt = np.unique(grid, return_counts=True)
    return {"colours_used": int(len(used)), "palette_size": len(pal), "orphan_pixels": int(orphan.sum()),
            "orphans_at": [[int(x), int(y)] for y, x in zip(*np.nonzero(orphan))][:12],
            "dither": round(dither.of(a), 3), "largest_colour_share": round(float(cnt.max() / grid.size), 3)}


class Critic:
    def __init__(self):
        z = np.load(HEAD)
        self.w, self.b = z["w"], float(z["b"])
        cache = f"{OUT}/pref.pkl"
        if not os.path.exists(cache):
            from pad import db, medium, pref
            X, y, _, _ = pref.data(db.connect())
            mdl = pref.model().fit(X, y, ridgecv__sample_weight=pref.weights(y))
            os.makedirs(OUT, exist_ok=True)
            pickle.dump({"mdl": mdl, "m": sorted(medium.models())[-1]}, open(cache, "wb"))
        c = pickle.load(open(cache, "rb"))
        from pad import medium
        self.mdl, self.text = c["mdl"], np.asarray(medium.load(c["m"])["text"], np.float32)

    def __call__(self, path):
        from pad import embed, medium
        v = embed.images([path])
        logit = float(v[0] @ self.w + self.b)
        p = float(np.clip(self.mdl.predict(medium._x({"text": self.text}, v))[0], 1, 5))
        return {"p_real": round(1 / (1 + np.exp(-logit)), 3), "pref": round(p, 2)}


def show(path):
    from pad import caption
    buf = io.BytesIO()
    caption.prepare(path).save(buf, format="PNG")
    return {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()}}


def main(prompt):
    from PIL import Image

    from pad import attrs
    os.makedirs(OUT, exist_ok=True)
    crit = Critic()
    ans = attrs.ask(f"{RULES}\n\nDraw: {prompt}\n\nFirst write a short plan (layout, light direction). Then a palette "
                    f"of 4 to {COLOURS} *distinct* hex colours, ramps of a few shades per material. Then the layout as "
                    f"shapes painted in order onto a canvas filled with index 0, back to front (sky and ground first, "
                    f"details last): rect and ellipse take xy [x0, y0, x1, y1], polygon and line take [x, y, x, y, ...]; "
                    f"c is the palette index. Coordinates run 0-{SIZE - 1}, x right and y down.",
                    schema=FIRST, max_tokens=6000, model=MODEL, temperature=TEMP)
    pal, grid = list(ans["palette"]), np.zeros((SIZE, SIZE), int)
    apply(grid, pal, {"shapes": ans["shapes"]})
    log, best = [{"plan": ans["plan"]}], None
    for it in range(ITERS + 1):
        path = f"{OUT}/{it:03d}.png"
        Image.fromarray(render(grid, pal)).save(path)
        s = {**crit(path), **stats(grid, pal)}
        log.append({"it": it, **s, "answer": ans})
        print(f"{it:3d} P(real) {s['p_real']:.3f} pref {s['pref']:.2f} colours {s['colours_used']} orphans "
              f"{s['orphan_pixels']} dither {s['dither']}  {ans.get('critique', ans.get('plan', ''))[:90]}", flush=True)
        if best is None or s["p_real"] + s["pref"] / 5 > best[0]:
            best = (s["p_real"] + s["pref"] / 5, it)
        json.dump(log, open(f"{OUT}/log.json", "w"), indent=1)
        if (s["p_real"] >= 0.5 and s["pref"] >= 4) or it == ITERS:
            break
        rows = "\n".join(f"{y:2d} {''.join(DIGITS[i] for i in r)}" for y, r in enumerate(grid))
        try:
            ans = attrs.ask([{"type": "text", "text":
                              f"{RULES}\n\nThe brief: {prompt}\n\nThe image as drawn so far is attached. Palette: "
                              f"{json.dumps({DIGITS[i]: h for i, h in enumerate(pal)})}\nRows:\n{rows}\n\n"
                              f"Critics (P(real): a detector of real pixel art, target >= 0.5; pref: a taste model, 1-5, "
                              f"target >= 4; orphans are single pixels unlike all four neighbours): {json.dumps(s)}\n\n"
                              "Say in one or two sentences what most needs work, then fix it: change palette entries, paint "
                              "shapes (as before), rewrite whole rows, or set single pixels. Change only what improves the image: "
                              "leave lists empty rather than repeating what is already there."},
                             show(path)], schema=EDIT, max_tokens=4000, model=MODEL, temperature=TEMP)
        except json.JSONDecodeError:  # an answer that ran past max_tokens is cut mid-string: lose the turn, not the run
            ans = {"critique": "(answer truncated, no edits)"}
        apply(grid, pal, ans)
    print(f"best turn {best[1]}: {OUT}/{best[1]:03d}.png")


if __name__ == "__main__":
    main(" ".join(sys.argv[1:]) or "a small cottage by a river under a sunset sky")
