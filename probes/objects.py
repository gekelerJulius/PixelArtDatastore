"""Contact sheets of `objects.pieces` on 100 alpha and 100 student images:
the first look at whether a subject mask's islands are its objects, before
the /label?q=obj deck scores it. 73% one piece, 15% two to five, 12% more.

    PYTHONPATH=. PAD_DEVICE=cpu .venv/bin/python probes/objects.py OUTDIR [n_per_source]
"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image


def main(out, per=100):
    from pad import bg, db as dbm, objects
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    db = dbm.connect()
    model, rows = None, []
    for source in ("alpha", "student"):
        for id_, path in db.execute(
                "SELECT i.id, i.clean_path FROM image_facts f JOIN images i ON i.id = f.image_id"
                " WHERE f.attr = 'bg:subject' AND f.source = ? AND i.state = 'live'"
                " AND i.clean_path IS NOT NULL AND hashint4(i.id::int # 7) % 2000 = 0"
                " LIMIT ?", (source, per)).fetchall():
            a = bg.open_rgba(path)
            if source == "alpha":
                fg = a[..., 3] > 0
            else:
                model = model or bg.student()
                fg = bg.subject(model, path, a.shape[:2], 512) >= 128
            lab = objects.pieces(fg)
            sizes = np.bincount(lab.ravel())[1:]
            Image.fromarray(np.minimum(lab, 65535).astype(np.uint16)).save(out / f"{source}-{id_}.lab.png")
            rows.append({"id": id_, "source": source, "w": a.shape[1], "h": a.shape[0], "n": int(len(sizes)),
                         "top": round(float(sizes[0] / sizes.sum()), 3) if len(sizes) else None})
            print(json.dumps(rows[-1]), flush=True)
    (out / "pieces.json").write_text(json.dumps(rows))
    n = np.array([r["n"] for r in rows])
    print({"images": len(rows), "one piece": float((n == 1).mean()), "2-5": float(((n > 1) & (n <= 5)).mean()),
           ">5": float((n > 5).mean()), "none": float((n == 0).mean())})


if __name__ == "__main__":
    main(sys.argv[1], *map(int, sys.argv[2:]))
