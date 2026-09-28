"""TODO 93: how much of the train tier's conditioning a horizontal flip touches.

A flip is free for a caption that names no side and no writing. One that says
"facing left" needs the word swapped. One with lettering cannot be flipped at
all, because mirrored text is not text. This counts both over the `merged`
captions of single-subject (`sheet = 0`) and sheet train-tier rows, with a
Clopper-Pearson interval, so the policy's rules are sized before the loader exists.

    env PYTHONPATH=$PWD .venv/bin/python probes/flip_words.py
"""
import re

from pad import db, util

SIDE = re.compile(r"\b(left|right|leftward|rightward|left-facing|right-facing)\b", re.I)
# words a caption uses when the pixels hold writing; "text" alone also matches
# "texture", hence the boundary
TEXT = re.compile(r"\b(text|lettering|letters?|words?|title|logo|sign|font|"
                  r"reads?|written|inscription|numbers?|digits?|alphabet)\b", re.I)
N = 20000


def main():
    c = db.connect()
    for label, pred in (("sprite", "i.sheet = 0"), ("sheet", "i.sheet > 0")):
        rows = c.execute(
            "SELECT c.text FROM images i JOIN captions c ON c.image_id = i.id"
            " AND c.model = 'merged' WHERE i.tier = 'train' AND " + pred +
            " ORDER BY random() LIMIT ?", (N,)).fetchall()
        n = len(rows)
        side = sum(bool(SIDE.search(r[0] or "")) for r in rows)
        text = sum(bool(TEXT.search(r[0] or "")) for r in rows)
        both = sum(bool(SIDE.search(r[0] or "")) and bool(TEXT.search(r[0] or ""))
                   for r in rows)
        print(f"{label}: n={n}")
        for k, v in (("names a side", side), ("mentions writing", text),
                     ("both", both)):
            lo, hi = util.ci(v, n)
            print(f"  {k:17} {v:6} {v / n:.4f} [{lo:.4f}, {hi:.4f}]")
        ex = [r[0] for r in rows if SIDE.search(r[0] or "")][:5]
        for e in ex:
            print("   side:", e[:160])
        ex = [r[0] for r in rows if TEXT.search(r[0] or "")][:5]
        for e in ex:
            print("   text:", e[:160])


if __name__ == "__main__":
    main()
