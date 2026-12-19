"""Does telling qwen3-vl the medium, instead of asserting pixel art, help it?

TODO entry 84. `caption.PROMPT` opens "Pixel art, shown enlarged." for every
row, so the prompt already hands the model a medium - the same one for all of
them, and wrong on every row the kind head (`image_facts` 'medium:kind') puts
elsewhere. Three arms, each differing from the last by one inserted clause:

    base    caption.prompt_for(row) without the kind: "Pixel art" for all
    given   the opening medium replaced by the head's kind (what the stage
            sends since § 14ex)
    quiet   given, plus "The medium is already known, so do not name it."

Two sets. `opus` is the hand-written subjects (`bench.evalset`), scored by
`bench.subject_hit` at the 12-word budget - the subject yardstick. `labelled`
is live rows with a `human_medium` kind and no subject, stratified per kind;
there the score is what the caption claims about the medium: whether its
opening phrase spends words on a medium at all, and whether anywhere it calls
a non-pixel image pixel art (or a pixel-art image something else). The
pixel-art rows the head gets wrong are the "confidently wrong given" case.

temperature is 0, so an arm whose prompt equals base on a row reuses base's
caption instead of asking again - which is what the stage would write.

    PYTHONPATH=$PWD .venv/bin/python probes/caption_medium.py 60
"""
import re
import sys
from collections import defaultdict

import numpy as np

from pad import bench, caption, db as dbmod

PER_KIND = int(sys.argv[1]) if len(sys.argv) > 1 else 60
OPEN = caption.PROMPT.split(". ", 1)[0]          # "Pixel art, shown enlarged"
SAY = {"pixel art": OPEN, **caption.MEDIUM}
QUIET = "The medium is already known, so do not name it."
# words that name a medium rather than a subject; "sprite" and "icon" are
# subjects in this corpus and stay out
MEDIUM = re.compile(r"\b(pixel(ated|[- ]art)?|8-bit|16-bit|3d|render(ed|ing)?|low-poly|"
                    r"voxel|photo(graph)?|sketch|line ?art|drawing|painting|illustration|"
                    r"screenshot|vector|digital|artwork)\b", re.I)
PIXELY = re.compile(r"\b(pixel(ated)?|8-bit|16-bit)\b", re.I)
OTHER = re.compile(r"\b(3d|render(ed)?|low-poly|voxel|photo(graph)?|sketch|line ?art|"
                   r"painting|painted|vector|screenshot)\b", re.I)


def wrong_medium(c, pixel):
    """A non-pixel image called pixel art, or a pixel-art one called another
    medium and not pixel art. Not naming it at all is not a contradiction."""
    return bool(PIXELY.search(c)) if not pixel else bool(OTHER.search(c)) and not PIXELY.search(c)


def opening(c):
    """The opening noun phrase: up to the first stop, capped at 8 words."""
    return " ".join(re.split(r"[.:\n—;]", c.strip(), 1)[0].split()[:8])


def arms(row, kind):
    geo = {"grid": row["grid"], "alpha_ratio": row["alpha_ratio"]}
    base = caption.prompt_for(geo)
    given = caption.prompt_for({**geo, "kind": kind})
    return {"base": base, "given": given,
            "quiet": given.replace(SAY[kind] + ".", f"{SAY[kind]}. {QUIET}", 1)}


def run(rows, kinds):
    """{arm: [caption]} over rows, asking each distinct prompt once."""
    prompts = [arms(r, k) for r, k in zip(rows, kinds)]
    ims = [caption.prepare(r["path"]) for r in rows]
    want = {}
    for i, p in enumerate(prompts):
        if ims[i] is not None:
            for a in dict.fromkeys(p.values()):
                want[(i, a)] = None
    batch = []
    for i, a in want:
        im = ims[i].copy()
        im.info["prompt"] = a
        batch.append(im)
    for key, c in zip(want, caption.llamaswap(batch)):
        want[key] = c
    return {arm: [want.get((i, p[arm])) for i, p in enumerate(prompts)]
            for arm in ("base", "given", "quiet")}


def ci(d):
    rng = np.random.default_rng(0)
    bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
    return f"{d.mean():+.3f} [{np.percentile(bs, 2.5):+.3f},{np.percentile(bs, 97.5):+.3f}]"


def report(name, got, keep, score):
    s = {a: np.array([score(got[a][i], i) for i in keep], float) for a in got}
    print(f"  {name:28s} n={len(keep):4d} " + "  ".join(
        f"{a} {s[a].mean():.3f}" + (f" ({ci(s[a] - s['base'])})" if a != "base" else "")
        for a in s), flush=True)


ROW = ("SELECT i.id, COALESCE(i.clean_path, i.path) path, i.alpha_ratio, i.human_medium,"
       " (SELECT s.meta->'grid' FROM image_side s WHERE s.image_id = i.id) grid,"
       " (SELECT f.value FROM image_facts f WHERE f.image_id = i.id"
       "  AND f.attr = 'medium:kind') kind FROM images i")


def main():
    db = dbmod.connect()

    ids, _, truth, _, _ = bench.evalset(db, 10_000, source="opus")
    sub = dict(zip(ids, truth))
    rows = [r for r in db.execute(ROW + " WHERE i.id = ANY(?) ORDER BY i.id", (list(ids),))
            if bench.subject_words(sub[r["id"]])]
    kinds = [r["kind"] or "pixel art" for r in rows]
    got = run(rows, kinds)
    keep = [i for i in range(len(rows)) if got["base"][i] is not None]
    print(f"opus: {sum(k != 'pixel art' for k in kinds)} of {len(rows)} rows get a non-pixel given")
    report("subject@12", got, keep,
           lambda c, i: bench.subject_hit(c, sub[rows[i]["id"]], bench.BUDGET))
    report("opening names a medium", got, keep, lambda c, i: bool(MEDIUM.search(opening(c))))

    rows, rng = [], np.random.default_rng(0)
    for k in SAY:
        rs = db.execute(ROW + " WHERE i.state = 'live' AND i.human_medium = ?"
                        " AND i.clean_path IS NOT NULL ORDER BY i.id", (k,)).fetchall()
        if k == "pixel art":   # the head's misses are the stratum that matters
            wrong = [r for r in rs if r["kind"] not in (None, k)]
            right = [r for r in rs if r["kind"] in (None, k)]
            rs = ([wrong[j] for j in rng.permutation(len(wrong))[:2 * PER_KIND]]
                  + [right[j] for j in rng.permutation(len(right))[:PER_KIND]])
        else:
            rs = [rs[j] for j in rng.permutation(len(rs))[:PER_KIND]]
        rows += rs
    kinds = [r["kind"] or "pixel art" for r in rows]
    got = run(rows, kinds)
    by = defaultdict(list)
    for i, r in enumerate(rows):
        if got["base"][i] is None:
            continue
        t = r["human_medium"]
        by["all"].append(i)
        by["pixel art" if t == "pixel art" else "not pixel art"].append(i)
        if t == "pixel art":
            by["pixel art, head right" if kinds[i] == t else "pixel art, head WRONG"].append(i)
        else:
            by[f"{t} (head {'right' if kinds[i] == t else 'wrong'})"].append(i)
    print("labelled: opening names a medium")
    for name in sorted(by):
        report(name, got, by[name], lambda c, i: bool(MEDIUM.search(opening(c))))
    print("labelled: caption's medium claim contradicts the label")
    for name in sorted(by):
        report(name, got, by[name], lambda c, i: wrong_medium(c, rows[i]["human_medium"] == "pixel art"))
    for arm in ("base", "given", "quiet"):
        print(f"--- {arm}, first 3 per truth kind")
        seen = defaultdict(int)
        for i, r in enumerate(rows):
            t = r["human_medium"]
            if got[arm][i] and seen[t] < 3:
                seen[t] += 1
                print(f"  [{t} / head {kinds[i]}] {got[arm][i][:140]!r}")


if __name__ == "__main__":
    main()
