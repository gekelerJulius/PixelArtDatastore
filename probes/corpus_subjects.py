"""The second hand-labelled subject set, drawn like the corpus (todo/139 step 1).

`bench caption --set opus` is 377 rows from reddit, itch, pxart and searx: not
one from pixilart or spriters, which are 76.5% and 16.8% of the gated live
corpus (2026-10-09, 1% sample). This draws N gated live family representatives
uniformly, lays them out 20 to a sheet for a labeller, and stores the subjects
written from those sheets as `gt-corpus` captions (`bench.evalset(source=
'corpus')`).

    env -u PYTHONPATH PYTHONPATH=. .venv/bin/python probes/corpus_subjects.py draw OUT/
    env -u PYTHONPATH PYTHONPATH=. .venv/bin/python probes/corpus_subjects.py store OUT/
"""
import json
import sys
from pathlib import Path

from PIL import Image

from pad import db as dbmod
from pad import pg, variants

N, PER, COLS, CELL = 1000, 20, 5, 256


def draw(out):
    db = dbmod.connect()
    # SYSTEM, not ORDER BY md5 over the table: 1% is ~89k gated rows in a
    # second, and 1,000 of them by md5 leaves ~1 in 90 of a sampled page, so
    # page neighbours (one scrape batch, often one author) do not pair up.
    rows = db.execute(
        "SELECT i.id, COALESCE(i.clean_path, i.path) p FROM images i TABLESAMPLE SYSTEM (1) REPEATABLE (139)"
        f" WHERE i.state = 'live' AND {pg.gate_sql()} AND i.clean_path IS NOT NULL"
        f" AND NOT {variants.member('i')}"
        " AND NOT EXISTS (SELECT 1 FROM captions c WHERE c.image_id = i.id"
        "  AND c.model IN ('gt-opus', 'gt-human'))"
        " ORDER BY md5(i.id::text) LIMIT ?", (N,)).fetchall()
    ids = [r["id"] for r in rows]
    for s in range(0, len(rows), PER):
        sheet = Image.new("RGB", (COLS * CELL, -(-PER // COLS) * CELL), (96, 96, 96))
        for k, r in enumerate(rows[s:s + PER]):
            try:
                im = Image.open(r["p"])
                im.seek(0)
                im = im.convert("RGBA")
            except OSError as e:
                print("unreadable", r["id"], e)
                continue
            # for a reader's eye, not a measurement: integer NEAREST up, and
            # LANCZOS down because a 2000px drawing at NEAREST is noise
            f = CELL // max(im.size)
            if f >= 1:
                im = im.resize((im.width * f, im.height * f), Image.NEAREST)
            else:
                im.thumbnail((CELL - 4, CELL - 4), Image.LANCZOS)
            x, y = (k % COLS) * CELL, (k // COLS) * CELL
            sheet.paste(im, (x + (CELL - im.width) // 2, y + (CELL - im.height) // 2), im)
        sheet.save(out / f"sheet-{s // PER:02d}.png")
    (out / "ids.json").write_text(json.dumps(ids))
    print(len(ids), "rows,", -(-len(ids) // PER), "sheets in", out)


def store(out):
    """labels.json is {sheet number: [20 subjects, row-major]}; '?' where no
    subject can be told, which `bench.subject_words` drops from scoring."""
    db = dbmod.connect()
    ids = json.loads((out / "ids.json").read_text())
    lab = json.loads((out / "labels.json").read_text())
    n = 0
    for s, texts in lab.items():
        part = ids[int(s) * PER:(int(s) + 1) * PER]
        assert len(texts) == len(part), (s, len(texts), len(part))
        for i, t in zip(part, texts):
            db.execute(pg.CAPTION, (i, "gt-corpus", t, dbmod.utcnow()))
            n += 1
    db.commit()
    print(n, "gt-corpus subjects stored")


if __name__ == "__main__":
    {"draw": draw, "store": store}[sys.argv[1]](Path(sys.argv[2]))
