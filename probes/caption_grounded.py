"""Entry 140 step 3: can qwen3-vl be asked into a caption that invents less?

Every arm is qwen3-vl with the image, on `merge_ablate`'s 1,000 rows, written
to `caption_invented.GROUNDED` and read by that probe (nouns the judge cannot
find) and by the owner's chips (`caption_invented.py deal`, then `owner`).
Nothing is written to the store.

* **strict** - the stage's prompt (`caption.prompt_for`) and a no-invention rule.
* **long** / **long strict** - the stage's prompt and three to five more
  sentences, without and with the rule: the length a teacher would write.
* **... unclear** / **... guesses** - told that an ambiguous shape may be
  called unclear, or given up to three guesses. Every guess is a noun, so the
  guesses arm is read with that in mind: two of three guesses are wrong by
  construction.
* **... recheck** - a second turn: look again, keep only what you see.
* **... verify** - every noun of the caption asked of the image one at a time
  (`noun_judges.Q`, P(yes) < `CUT`), and a second turn that hands back the
  ones it said no to. `ROUNDS` times, since a rewrite can add nouns. The judge
  that scores the arms is the one that edited this one, so its row in
  `caption_invented`'s table is circular; the owner's chips are its reading.
* **merge + image** - `attrs.build_prompt` with every source, the image, and
  an instruction to check each claim against it.
* **... think** - the same request with the reasoning left on.
* **... drop** / **... filter** (`filter`, step 2) - the cut is no longer the
  judge's 0.5 but `caption_invented.cut`: the noun head and the judge, placed
  on the owner's chips. `drop` deletes every sentence holding a noun under it
  and costs no call; `filter` is `verify` with that cut. On the dealt cards
  only, to `caption_invented.FILTERED`.

    ./gpu-job.sh caption-grounded env -u PYTHONPATH PYTHONPATH=. .venv/bin/python probes/caption_grounded.py [arm ...]
    ./gpu-job.sh caption-filter env -u PYTHONPATH PYTHONPATH=. .venv/bin/python probes/caption_grounded.py filter
"""
import json
import os
import re
import sys
import time
from pathlib import Path

from pad import attrs, bench, caption, util
from pad import db as dbmod

sys.path.insert(0, str(Path(__file__).parent))
import content_vlm as cv  # noqa: E402
import caption_invented as inv  # noqa: E402
from caption_invented import CACHE, GROUNDED  # noqa: E402
from content_chips import CARD, _nlp, nouns  # noqa: E402
from merge_ablate import GT  # noqa: E402
from noun_judges import Q  # noqa: E402

N = int(os.environ.get("PAD_N", 1000))
CUT, ROUNDS = 0.5, 2
RULE = (" Name only things you can point at in the image. Do not guess what an unclear"
        " shape is, do not add things that would usually be there, and do not infer a"
        " story, a mood or a game. If you are not sure something is there, leave it out.")
LONG = (" Then, in three to five more sentences, describe everything else that is"
        " visible: every figure, object and piece of scenery, where each one is, and"
        " what is happening.")
# the owner, 2026-10-10: some of these images are ambiguous to a person too,
# so a model that must name something has to invent. Two ways out.
UNCLEAR = (" Some images are ambiguous. Where you cannot tell what a shape is, call it"
           " \"an unclear shape\" and describe its colour and outline instead of naming it.")
GUESS = (" Some images are ambiguous. Where you cannot tell what a shape is, do not"
         " commit to one reading: give up to three guesses, written as \"possibly a"
         " ..., a ... or a ...\".")
RECHECK = ("Look at the image again and check every thing your description names."
           " Rewrite the description keeping only what you can actually see in the"
           " image, and remove anything you are not sure about. Add nothing new."
           " Output only the description.")
REWRITE = ("These are not in the image: {}. Rewrite your description without them and"
           " change nothing else. Output only the description.")
CHECKED = ("\n\nThe image itself is attached. The sources above were written by models"
           " that make mistakes, and some of what they say is not in the image. Before a"
           " detail goes into the caption, find it in the image; leave out everything you"
           " cannot find, however many sources say it. A shorter caption that is all true"
           " is better than a longer one with a single wrong detail.")


def first(r, tail):
    return [{"role": "user", "content": [{"type": "text", "text": caption.prompt_for(r) + tail}, r["img"]]}]


def say(turns, think=False, schema=None, max_tokens=400):
    # reasoning is paid out of the same budget, and an answer cut off inside
    # it comes back empty
    out = attrs.ask(turns, schema=schema, max_tokens=max_tokens + 2000 * think, think=think)
    return (out.get("caption", "") if schema else out).strip()


def one(tail, think=False):
    return lambda r: say(first(r, tail), think)


def again(base, tail):
    """A second turn on `base`'s caption."""
    return lambda r: say(first(r, tail) + [{"role": "assistant", "content": r[base]},
                                           {"role": "user", "content": RECHECK}]) if r[base] else ""


def merged(think=False):
    return lambda r: say([{"role": "user", "content": [{"type": "text", "text": r["merge"] + CHECKED}, r["img"]]}],
                         think, attrs.CAPTION_SCHEMA) if r["merge"] else ""


# arm -> (the arm it starts from, fn(row) -> caption)
ARMS = {"strict": (None, one(RULE)),
        "long": (None, one(LONG)),
        "long strict": (None, one(LONG + RULE)),
        "strict unclear": (None, one(RULE + UNCLEAR)),
        "long strict unclear": (None, one(LONG + RULE + UNCLEAR)),
        "long strict guesses": (None, one(LONG + RULE + GUESS)),
        "long recheck": ("long", again("long", LONG)),
        "merge + image": (None, merged()),
        "long strict think": (None, one(LONG + RULE, think=True)),
        "merge + image think": (None, merged(think=True))}
# arm -> (the arm it edits, the first turn that arm was written under)
VERIFY = {"long verify": ("long", LONG), "long strict verify": ("long strict", LONG + RULE),
          "merge + image verify": ("merge + image", None)}


def run(name, fn, rows):
    """[caption] over rows, with the rate and the card beside it."""
    with bench.card() as smi:
        t0 = time.time()
        got = list(util.tmap(attrs._attempt(fn), rows, attrs.PARALLEL))
        secs = time.time() - t0
    caps = [c if e is None else "" for c, e in got]
    words = sorted(len(c.split()) for c in caps if c)
    print(f"{name}: {len(rows)} rows, {sum(not c for c in caps)} empty, median"
          f" {words[len(words) // 2] if words else 0} words, {len(rows) / secs * 60:.0f} rows/min"
          f" | card {smi.get('util', 0):.0f}% util, {smi.get('watts', 0):.0f}W", flush=True)
    for _, e in got:
        if e is not None:
            print(f"  first error: {e!r}"[:300])
            break
    return caps


def verify(name, base, tail, rows, nlp, drop=lambda i, w, p: p < CUT):
    yes = json.load(open(CACHE)) if CACHE.exists() else {}
    caps = [r[base] for r in rows]
    for k in range(ROUNDS):
        said = nouns(caps, nlp)
        todo = [(r, sorted(s - set(yes.get(str(r["id"]), {})))) for r, s in zip(rows, said)]
        cv.YESNO = Q
        for r, got in util.tmap(lambda rn: (rn[0], cv.ask("yesno-img", rn[0]["path"], rn[1])),
                                [t for t in todo if t[1]], workers=attrs.PARALLEL):
            if got:
                yes.setdefault(str(r["id"]), {}).update(got["yes"])
        json.dump(yes, open(CACHE, "w"))
        bad = [sorted(w for w in s if drop(r["id"], w, yes.get(str(r["id"]), {}).get(w, 1)))
               for r, s in zip(rows, said)]
        at = [j for j, b in enumerate(bad) if b]
        print(f"  round {k + 1}: {len(at)} captions with a noun to drop,"
              f" {sum(map(len, bad))} nouns of {sum(map(len, said))}", flush=True)
        if not at:
            break

        def fix(j):
            r = rows[j]
            head = first(r, tail) if tail is not None else \
                [{"role": "user", "content": [{"type": "text", "text": r["merge"] + CHECKED}, r["img"]]}]
            return say(head + [{"role": "assistant", "content": caps[j]},
                               {"role": "user", "content": REWRITE.format(", ".join(bad[j]))}])
        new = run(f"{name} round {k + 1}", fix, at)
        for j, c in zip(at, new):
            caps[j] = c or caps[j]
    return caps


def load(db, ids, use):
    """{id: the stage's own row (`caption.run`) and the merge's (`attrs.run`)},
    with the merge prompt and the image on `use`."""
    rows = {r["id"]: dict(r) for r in db.execute(
        "SELECT i.id, COALESCE(i.clean_path, i.path) path, i.alpha_ratio, s.meta->'grid' grid,"
        " (SELECT f.value FROM image_facts f WHERE f.image_id = i.id AND f.attr = 'medium:kind'"
        "  AND f.source = 'probe:siglip2') kind, i.width, i.height, i.n_colors, i.pixel_scale,"
        " i.human_medium, s.palette, s.meta, s.artist_text FROM images i"
        " LEFT JOIN image_side s ON s.image_id = i.id WHERE i.id = ANY(?)", (ids,))}
    attrs.SKIP = GT
    for i in use:
        rows[i]["merge"] = attrs.build_prompt(db, rows[i])
    db.rollback()
    # decoded once: every arm sends the same PNG, as the stage would
    for r, img in util.tmap(lambda r: (r, cv.image_part(r["path"])), [rows[i] for i in use], workers=util.cores()):
        r["img"] = img
    return rows


def filtered():
    db = dbmod.connect()
    ids, text, _, _, _, _ = inv.load(db)
    dealt = {r[0] for r in db.execute("SELECT image_id FROM image_facts WHERE attr = ? AND source = ?",
                                      (CARD, inv.SOURCE))}
    drop = inv.cut(db)
    pick = [i for i in ids if i in dealt]
    rows = load(db, ids, pick)
    use = [rows[i] for i in pick if rows[i]["img"]]
    yes, nlp, done = json.load(open(CACHE)), _nlp(), {}
    for base, tail in inv.FILTER.items():
        for r in use:
            r[base] = text[base].get(r["id"], "")
        sents = [re.split(r"(?<=[.!?])\s+", r[base]) for r in use]
        said = iter(nouns([s for ss in sents for s in ss], nlp))
        kept = [" ".join(s for s in ss if not any(drop(r["id"], w, yes.get(str(r["id"]), {}).get(w, 1))
                                                  for w in next(said))) for r, ss in zip(use, sents)]
        print(f"{base} drop: {sum(k != " ".join(ss) for k, ss in zip(kept, sents))} of {len(use)} captions lose a"
              f" sentence, {sum(not k and bool(r[base]) for k, r in zip(kept, use))} lose all of it", flush=True)
        for arm, caps in ((f"{base} drop", kept), (f"{base} filter", verify(f"{base} filter", base, tail, use, nlp, drop))):
            got = {r["id"]: c for r, c in zip(use, caps)}
            done[arm] = [got.get(i, "") for i in ids]
        json.dump(done, open(inv.FILTERED, "w"))


def main():
    db = dbmod.connect()
    ids, _, _, _, _ = bench.evalset(db, 1000, source="corpus")
    ids = list(ids)
    rows = load(db, ids, ids[:N])
    done = json.load(open(GROUNDED)) if GROUNDED.exists() and N == 1000 else {}
    want = sys.argv[1:] or [*ARMS, *VERIFY]
    use = [rows[i] for i in ids[:N] if rows[i]["img"]]
    nlp = _nlp()
    for name in want:
        base = (ARMS.get(name) or VERIFY[name])[0]
        for b in filter(None, [base, name]):
            if b in done:
                for r, c in zip([rows[i] for i in ids], done[b]):
                    r[b] = c
        if name in done:
            continue
        assert base is None or base in use[0], f"{name} needs {base} first"
        caps = run(name, ARMS[name][1], use) if name in ARMS else verify(name, *VERIFY[name], use, nlp)
        for r, c in zip(use, caps):
            r[name] = c
        done[name] = [rows[i].get(name, "") for i in ids]
        if N == 1000:
            json.dump(done, open(GROUNDED, "w"))
        else:
            for r in use[:3]:
                print(f"    [{r['id']}] {r[name]}")


if __name__ == "__main__":
    filtered() if sys.argv[1:] == ["filter"] else main()
