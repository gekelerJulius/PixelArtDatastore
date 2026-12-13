"""Entry 126's kill-gate: how many graded obj cards carry text, and how many
of their cut pieces are text.

RapidOCR (PP-OCRv6 det + rec, CPU) over every card with an `f:obj` answer.
A box counts as text when its reading scores >= SCORE with at least two
letters or digits: the detector alone fires on sprite edges and dither. A
piece is text when at least half its pixels sit inside text boxes.

    taskset -c 8-19 env OMP_NUM_THREADS=12 .venv/bin/python probes/objects_text.py

Prints the share of cards with text by deck and answer, the text pieces
against all pieces, and writes a contact sheet of the detections to
scratchpad/obj_text/ for the eye check. The boxes, in each card's label
pixels, go to text.json beside it; with the false hits taken out by eye it
becomes `objects._dir() / "text.json"`, which `objects_m2f.py --cards` reads
to train text as its own class.
"""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pad import bg, db as dbm, objects, util  # noqa: E402

SCORE = 0.7
OCR_PX = 768   # the long side the detector reads; PP-OCR wants text ~10 px tall
OUT = Path("scratchpad/obj_text")


def ocr_input(a):
    """RGBA -> RGB for the detector, composited on mid grey so neither black
    nor white lettering vanishes into the backdrop, integer NEAREST up (and
    NEAREST down past 2048) so the letters stay pixel squares."""
    al = a[..., 3:4] / 255.0
    im = Image.fromarray((a[..., :3] * al + 128 * (1 - al)).astype(np.uint8))
    im.thumbnail((2048, 2048), Image.NEAREST)
    k = max(1, -(-OCR_PX // max(im.size)))
    return im.resize((im.width * k, im.height * k), Image.NEAREST) if k > 1 else im


def text_boxes(engine, im):
    r = engine(np.asarray(im))
    if r.boxes is None:
        return []
    return [(b, t) for b, t, s in zip(r.boxes, r.txts, r.scores)
            if s >= SCORE and sum(c.isalnum() for c in t) >= 2]


def main():
    from rapidocr import RapidOCR
    engine = RapidOCR(params={"Global.log_level": "error"})
    db = dbm.connect()
    rows = db.execute(
        "SELECT c.image_id, i.clean_path, pad_json(c.value)->>'deck', a.value FROM image_facts c"
        " JOIN images i ON i.id = c.image_id"
        " JOIN LATERAL (SELECT value FROM answers WHERE image_id = c.image_id AND task = 'f:obj'"
        "   ORDER BY at DESC LIMIT 1) a ON true"
        " WHERE c.attr = 'obj:card' ORDER BY 1").fetchall()[:int(sys.argv[1]) if len(sys.argv) > 1 else None]
    OUT.mkdir(parents=True, exist_ok=True)
    cards, has, pieces, textp = Counter(), Counter(), 0, 0
    found, polys = [], {}
    for n, (id_, path, deck, ans) in enumerate(rows):
        f = objects._fixed(id_) if objects._fixed(id_).exists() else objects._dir() / f"{id_}.png"
        try:
            a = bg.open_rgba(path)
            lab = np.asarray(Image.open(f)).astype(np.int64)
        except Exception:
            continue
        if lab.shape != a.shape[:2]:
            continue
        im = ocr_input(a)
        boxes = text_boxes(engine, im)
        key = (deck, ans)
        cards[key] += 1
        pieces += int(lab.max())
        if boxes:
            has[key] += 1
            # the boxes in the label's pixels, filled, to read each piece's share
            m = Image.new("1", (lab.shape[1], lab.shape[0]))
            sx, sy = lab.shape[1] / im.width, lab.shape[0] / im.height
            polys[id_] = [[[round(float(x) * sx, 1), round(float(y) * sy, 1)] for x, y in b] for b, _ in boxes]
            for b in polys[id_]:
                ImageDraw.Draw(m).polygon([tuple(p) for p in b], fill=1)
            m = np.asarray(m)
            ids = np.bincount(lab.ravel(), minlength=lab.max() + 1)
            inside = np.bincount(lab[m].ravel(), minlength=lab.max() + 1)
            tp = int(((inside[1:] >= 0.5 * ids[1:]) & (ids[1:] > 0)).sum())
            textp += tp
            found.append((id_, deck, ans, tp, [t for _, t in boxes]))
            if len(found) <= 60:
                d = ImageDraw.Draw(im)
                for b, _ in boxes:
                    d.polygon([tuple(p) for p in b], outline=(255, 0, 255), width=3)
                im.save(OUT / f"{id_}.png")
        if n % 200 == 0:
            print(f"{n}/{len(rows)} cards, {len(found)} with text", flush=True)
    # the boxes first: a print below must never cost the pass. Into OUT, and
    # to `objects._dir()` only once their false hits are checked by eye
    (OUT / "text.json").write_text(json.dumps(polys))
    (OUT / "found.json").write_text(json.dumps(found, indent=0))
    total = sum(cards.values())
    print(f"\ncards with text: {len(found)}/{total} = {util.ci(len(found), total)}")
    for deck in sorted({d for d, _ in cards}, key=str):
        c = sum(v for (d, _), v in cards.items() if d == deck)
        h = sum(v for (d, _), v in has.items() if d == deck)
        print(f"  {deck!s:>6}: {h}/{c}")
    for ans in sorted({a for _, a in cards}, key=str):
        c = sum(v for (_, a), v in cards.items() if a == ans)
        h = sum(v for (_, a), v in has.items() if a == ans)
        print(f"  {ans!s:>6}: {h}/{c}")
    print(f"text pieces: {textp} of {pieces} pieces on all cards; on cards with text,"
          f" {textp}/{sum(1 for _ in found)} cards' worth, {sum(1 for x in found if x[3])} cards have >= 1")


if __name__ == "__main__":
    main()
