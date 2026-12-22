"""Entry 109 part 3: is the name a title credits the artist's name?

`sample` draws N distinct (uploader, title) pairs that `author.credits(names=
True)` would write an `author` claim from and prints them for a hand read.
`tally` scores the read: WRONG lists the sample indices whose name is not the
maker of the image - a group ("our team"), a studio or game the picture is
*from*, a musician, the subject, a tool - and the owner's bar is a 95% lower
bound of precision >= 0.95.

    .venv/bin/python -m probes.author_title sample
    .venv/bin/python -m probes.author_title tally
"""
import json
import re
import sys
from pathlib import Path

from pad import author, db as dbmod
from pad.util import ci

N = 300
OUT = Path(__file__).with_suffix(".json")
# read by hand 2026-10-02; indices into the sample. WRONG: the name is not who
# made this image. OWN: the uploader made it, so "uploader is not the artist"
# is false as well - "by me (name)", the uploader's handle respelled, or the
# credit is for a palette, a character, a tutorial, a song.
WRONG = [5, 8, 9, 14, 16, 31, 34, 35, 38, 44, 45, 46, 47, 53, 55, 58, 59, 70, 74, 79, 86, 89,
         91, 92, 93, 95, 99, 100, 109, 113, 114, 116, 117, 118, 119, 125, 137, 142, 145, 154,
         164, 173, 179, 180, 189, 195, 214, 216, 217, 218, 225, 240, 243, 253, 263, 267, 269,
         272, 282, 291, 297, 299]
OWN = [0, 12, 20, 35, 42, 80, 146, 153, 181, 183, 257, 270, 17, 22, 26, 36, 110, 115, 152,
       5, 8, 9, 14, 16, 34, 38, 44, 46, 55, 58, 59, 74, 79, 86, 89, 92, 93, 99, 100, 113, 116,
       117, 118, 119, 125, 137, 142, 145, 164, 173, 179, 189, 195, 225, 240, 253, 267, 269,
       282, 297, 299]
# one account posting 25 titles "By Douglas Silva": almost certainly its own name
MAYBE_OWN = "Smooth-Row-4744"


def sample():
    c = dbmod.connect()
    seen, rows = set(), []
    for val, up, title in c.execute(
            "SELECT f.value, s.meta->>'author', s.meta->>'title' FROM image_facts f"
            " JOIN image_side s ON s.image_id = f.image_id WHERE f.attr = 'title_credit'"
            " AND f.value LIKE '%\"other\"%' ORDER BY md5(s.meta->>'title')"):
        name = json.loads(val).get("name", "").strip()
        own = author._plain(name) in author._plain(up) or author._plain(up) in author._plain(name)
        if name and not own and name.lower() in title.lower() and (up, title) not in seen:
            seen.add((up, title))
            rows.append({"uploader": up, "title": title, "name": name})
        if len(rows) == N:
            break
    OUT.write_text(json.dumps(rows, indent=1))
    for n, r in enumerate(rows):
        print(f"{n:3} [{r['name']}] {r['uploader']}: {r['title'][:160]!r}")


def tally():
    rows = json.loads(OUT.read_text())
    n = len(rows)
    ok = n - len(WRONG)
    lo, hi = ci(ok, n)
    print(f"{ok}/{n} = {ok / n:.3f} [{lo:.3f}, {hi:.3f}] of credited names are the maker's;"
          f" the bar is a lower bound of 0.95")
    for label, k in (("", len(OWN)), (f" (with {MAYBE_OWN})", len(OWN) + sum(
            r["uploader"] == MAYBE_OWN for r in rows))):
        lo, hi = ci(n - k, n)
        print(f"{n - k}/{n} = {(n - k) / n:.3f} [{lo:.3f}, {hi:.3f}] of"
              f" 'uploader is not the artist' flags are true{label}")
    by_me = sum(bool(re.search(r"\bby me\b|\bI (drew|made)\b", r["title"], re.I)) for r in rows)
    print(f"{by_me} titles say 'by me' or 'I drew/made'")


if __name__ == "__main__":
    {"sample": sample, "tally": tally}[sys.argv[1]]()
