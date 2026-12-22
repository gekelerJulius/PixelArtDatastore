"""Entry 109 part 7: how often is a name written in the image?

`read` asks qwen3-vl, on N live images with no resolved author and N with a
person, for any signature, username, watermark or credit written in the image.
Two rates come out, each with `util.ci`:
* unknown - the share with any text read. The owner's bar for an open reading
  pass over the unknown rows is >= 10% carrying a *readable signature*, so the
  model's positives are an upper bound until `sheet`'s contact sheets of them
  have been read by a person;
* named - the share whose text contains the uploader's handle: what a
  confirmation pass would confirm, and the rate it costs per image.

`sheet` writes contact sheets of the unknown positives (and NEG of the negatives)
with the model's reading under each, for the hand check.

    .venv/bin/python -m probes.author_sig read
    .venv/bin/python -m probes.author_sig sheet
"""
import json
import re
import sys
import time
from pathlib import Path

from pad import db as dbmod
from pad.util import ci

N, NEG = 300, 124
OUT = Path(__file__).with_suffix(".json")
PROMPT = ("Look for an artist's signature, username, watermark, URL or credit written inside"
          " this image - often small, in a corner. Game text, speech, labels and titles do not"
          " count. Answer with the exact characters of the signature and nothing else, or NONE"
          " if there is none.")


def _norm(s):
    return re.sub(r"[^a-z0-9]", "", s.lower())


def read():
    from pad import caption
    c = dbmod.connect()
    rows = {
        # live rows no site, title or copy names anybody for; spriters is a game
        "unknown": c.execute(
            "SELECT i.id, COALESCE(i.clean_path, i.path), '' FROM images i WHERE i.state = 'live'"
            " AND i.source IN ('freepixel', 'pxart', 'searx', 'knownworld', 'pixeljoint',"
            " 'hf:opengameart') AND NOT EXISTS (SELECT 1 FROM image_author a"
            " WHERE a.image_id = i.id) ORDER BY md5(i.id::text) LIMIT ?", (N,)).fetchall(),
        # 1 in 1000 by id first: md5 over 6M rows is a sort nobody needs
        "named": c.execute(
            "SELECT i.id, COALESCE(i.clean_path, i.path), a.raw FROM image_author a"
            " JOIN images i ON i.id = a.image_id WHERE i.state = 'live' AND a.kind = 'person'"
            " AND a.source = 'scrape' AND a.image_id % 1000 = 7"
            " ORDER BY md5(i.id::text) LIMIT ?", (N,)).fetchall(),
    }
    out = {}
    for kind, r in rows.items():
        ims = [(i, key, caption.prepare(p)) for i, p, key in r]
        ims = [t for t in ims if t[2] is not None]
        t0 = time.time()
        texts = list(caption.llamaswap([t[2] for t in ims], prompt=PROMPT, max_new=40))
        dt = time.time() - t0
        out[kind] = [{"id": i, "key": key, "text": t} for (i, key, _), t in zip(ims, texts)]
        hit = [o for o in out[kind] if _norm(o["text"]) not in ("", "none")]
        lo, hi = ci(len(hit), len(ims))
        print(f"{kind}: {len(hit)}/{len(ims)} = {len(hit) / len(ims):.3f} [{lo:.3f}, {hi:.3f}]"
              f" with any text read; {len(ims) / dt:.1f} img/s")
        if kind == "named":
            ok = [o for o in hit if len(h := _norm(o["key"].split("/", 1)[1])) >= 3
                  and h in _norm(o["text"])]
            lo, hi = ci(len(ok), len(ims))
            print(f"named: {len(ok)}/{len(ims)} = {len(ok) / len(ims):.3f} [{lo:.3f}, {hi:.3f}]"
                  " contain the uploader's handle")
    OUT.write_text(json.dumps(out, indent=1))


def sheet():
    from PIL import Image, ImageDraw
    from pad import caption
    c = dbmod.connect()
    rows = json.loads(OUT.read_text())["unknown"]
    pos = [o for o in rows if _norm(o["text"]) not in ("", "none")]
    neg = [o for o in rows if _norm(o["text"]) in ("", "none")][:NEG]
    d = dbmod.STORE / "author_hand"
    for name, items in (("sig-pos", pos), ("sig-neg", neg)):
        for s in range(0, len(items), 12):
            page = Image.new("RGB", (4 * 400, 3 * 430), (32, 32, 32))
            for n, o in enumerate(items[s:s + 12]):
                p = c.execute("SELECT COALESCE(clean_path, path) FROM images WHERE id = ?",
                              (o["id"],)).fetchone()[0]
                im = caption.prepare(p).convert("RGB")
                k = max(1, 384 // max(im.size))
                im = im.resize((im.width * k, im.height * k), Image.NEAREST)
                im.thumbnail((384, 384), Image.NEAREST)
                x, y = n % 4 * 400 + 8, n // 4 * 430 + 8
                page.paste(im, (x, y))
                ImageDraw.Draw(page).text((x, y + 390), f"{o['id']}: {o['text'][:50]}",
                                          fill=(255, 255, 255))
            page.save(d / f"{name}-{s // 12}.png")
            print(d / f"{name}-{s // 12}.png")


if __name__ == "__main__":
    {"read": read, "sheet": sheet}[sys.argv[1]]()
