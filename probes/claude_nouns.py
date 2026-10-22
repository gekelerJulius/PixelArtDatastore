"""Opus 5.5 checks the nouns of the generator's own captions (todo/140 step 4's
"verify every claim", by the judge closest to the owner: kappa 0.777 on the
chip deck against qwen3-vl's 0.689, § 14fr).

Order: bench256's reals first (the prompts every generator arm is scored on),
then the rest of `iris_caption.rows()` in its own draw order - the rows the
LoRA trains on, where a noun the image does not show is a prompt asking for
something the target does not draw. Each row's claims are the content nouns
(`content_chips.nouns`) of its stored qwen3-vl caption, the text the LoRA is
conditioned on.

Batch 0 is the calibration: `CAL` images whose stored qwen3-vl nouns the owner
answered on entry 140's deck (`caption_invented.SOURCE`), dealt the same way and
not marked, so `score` reads this task's agreement and not § 14fr's.

Answers are an `image_facts` row per image, attr ATTR, source SOURCE, value
{"yes": [...], "no": [...], "add": [...]}; never a `noun:` verdict, which
`content_chips.judged` reads as the owner's.

    env -u PYTHONPATH PYTHONPATH=. .venv/bin/python probes/claude_nouns.py prep 5000
    # subagents answer scratchpad/claude_nouns/batches/<k>.json into answers/<k>.json
    env -u PYTHONPATH PYTHONPATH=. .venv/bin/python probes/claude_nouns.py load
    env -u PYTHONPATH PYTHONPATH=. .venv/bin/python probes/claude_nouns.py score
"""
import json
import sys
from pathlib import Path

from PIL import Image

from pad import caption, util
from pad import db as dbmod

sys.path.insert(0, str(Path(__file__).parent.parent))
from probes import caption_invented as ci  # noqa: E402
from probes import iris_caption as ic  # noqa: E402
from probes.content_chips import _nlp, nouns  # noqa: E402

DIR = Path("scratchpad/claude_nouns")
ATTR, SOURCE = "nouns:checked", "claude:opus-5.5"
PER, CAL = 100, 50


def render(path, out):
    """Composited on grey 128 (alpha is not a colour), then `caption.prepare`'s
    integer NEAREST upscale."""
    try:
        im = Image.open(path)
        im = im.convert("RGBA")
        bg = Image.new("RGBA", im.size, (128, 128, 128, 255))
        im = caption.prepare(Image.alpha_composite(bg, im))
    except Exception:  # noqa: BLE001  (an unreadable file drops its row, counted below)
        return False
    if im is None:
        return False
    im.save(out)
    return True


def prep(n):
    db = dbmod.connect()
    cards, ok = ci.chips(db)
    arm = ci.ARMS[0]
    cal = [i for i, c in sorted(cards.items())
           if c["cap"].get(arm) and all((i, w) in ok for w in c["cap"][arm])][:CAL]
    bench = json.load(open("scratchpad/matched256/real_ids.json"))
    order = list(dict.fromkeys(bench + [r[0] for r in ic.rows()]))
    # 3% of rows have no content noun left after the strip; over-draw so n are labelled
    ids = cal + [i for i in order if i not in set(cal)][:int(n * 1.05)]
    text = dict(db.execute("SELECT image_id, text FROM captions WHERE model = 'qwen3-vl'"
                           " AND image_id = ANY(?)", (ids,)))
    path = dict(db.execute("SELECT id, COALESCE(clean_path, path) FROM images WHERE id = ANY(?)", (ids,)))
    said = dict(zip(ids, nouns([text.get(i) for i in ids], _nlp(), n_process=8)))
    (DIR / "img").mkdir(parents=True, exist_ok=True)
    (DIR / "batches").mkdir(exist_ok=True)
    (DIR / "answers").mkdir(exist_ok=True)
    pngs = {i: (DIR / "img" / f"{i}.png").resolve() for i in ids}
    good = dict(zip(ids, util.tmap(lambda i: render(path[i], pngs[i]), ids, workers=12)))
    keep = [i for i in ids if good[i] and said[i]]
    print(f"{len(ids)} ids ({len(cal)} calibration), {len(keep)} rendered with nouns,"
          f" {sum(len(said[i]) for i in keep)} nouns")
    # batch 0 is the calibration alone, so its agent is the same as every other's
    rest = [i for i in keep if i not in set(cal)][:n]
    chunks = [[i for i in keep if i in set(cal)]] + [rest[k:k + PER] for k in range(0, len(rest), PER)]
    for k, ch in enumerate(chunks):
        json.dump([{"id": i, "png": str(pngs[i]), "nouns": sorted(said[i])} for i in ch],
                  open(DIR / "batches" / f"{k:03d}.json", "w"), indent=0)
    json.dump({"cal": cal}, open(DIR / "meta.json", "w"))
    print(f"{len(chunks)} batches in {DIR}/batches")


def answers():
    """{id: {"yes", "no", "add"}} over every answered batch, each checked
    against its batch: every noun answered once, no id that was not dealt."""
    out, bad = {}, []
    for f in sorted((DIR / "answers").glob("*.json")):
        dealt = {r["id"]: set(r["nouns"]) for r in json.load(open(DIR / "batches" / f.name))}
        for k, a in json.load(open(f)).items():
            i = int(k)
            yes, no = set(a.get("yes", ())), set(a.get("no", ()))
            if i not in dealt or yes & no or yes | no != dealt[i]:
                bad.append((f.name, i))
                continue
            out[i] = {"yes": sorted(yes), "no": sorted(no), "add": sorted(set(a.get("add", ())))}
        missing = set(dealt) - {int(k) for k in json.load(open(f))}
        bad += [(f.name, i) for i in missing]
    return out, bad


def load():
    got, bad = answers()
    cal = set(json.load(open(DIR / "meta.json"))["cal"])
    db = dbmod.connect()
    now = dbmod.utcnow()
    db.executemany(ci.pg.FACT, [(i, ATTR, SOURCE, json.dumps(a), None, now)
                                for i, a in got.items() if i not in cal])
    db.commit()
    no = sum(len(a["no"]) for a in got.values())
    tot = sum(len(a["no"]) + len(a["yes"]) for a in got.values())
    print(f"{len(got)} images answered ({len(got) - len(got.keys() & cal)} stored), "
          f"{no}/{tot} nouns absent; {len(bad)} rejected: {bad[:10]}")


def score():
    from sklearn.metrics import cohen_kappa_score
    got, _ = answers()
    db = dbmod.connect()
    _, ok = ci.chips(db)
    cal = [i for i in json.load(open(DIR / "meta.json"))["cal"] if i in got]
    pairs = [(ok[i, w], w in got[i]["yes"]) for i in cal for w in got[i]["yes"] + got[i]["no"]]
    judge(cal, got, ok)
    o, m = zip(*pairs)
    agree = sum(x == y for x, y in pairs)
    lo, hi = util.ci(agree, len(pairs))
    absent = [y for x, y in pairs if not x]
    print(f"{len(pairs)} chips: agreement {agree}/{len(pairs)} [{lo:.3f}, {hi:.3f}],"
          f" kappa {cohen_kappa_score(o, m):.3f}; owner absent {len(absent)},"
          f" of which called absent {absent.count(False)}; owner present {len(pairs) - len(absent)},"
          f" of which called absent {sum(1 for x, y in pairs if x and not y)}")


def judge(cal, got, ok, boots=1000):
    """Paired against qwen3-vl's cached P(yes) on the same chips (`caption_invented`'s
    judge): accuracy at its 0.5 cut and at the cut that calls as many absent as
    Opus does, so neither side wins by where its line sits. Resampled over images."""
    import numpy as np
    yes = json.load(open(ci.CACHE))
    rows = [(k, ok[i, w], w in got[i]["yes"], yes[str(i)][w]) for k, i in enumerate(cal)
            for w in got[i]["yes"] + got[i]["no"] if yes.get(str(i), {}).get(w) is not None]
    img, o, m, q = (np.array(c) for c in zip(*rows))
    cut = np.quantile(q, (~m).mean())
    rng = np.random.default_rng(0)
    for name, j in (("0.5", q >= 0.5), (f"{cut:.3f} (Opus's absent rate)", q >= cut)):
        d = []
        for _ in range(boots):
            s = np.concatenate([np.flatnonzero(img == k) for k in rng.integers(0, len(cal), len(cal))])
            d.append((m[s] == o[s]).mean() - (j[s] == o[s]).mean())
        lo, hi = np.percentile(d, [2.5, 97.5])
        print(f"  Opus - qwen3-vl@{name}: accuracy {(m == o).mean() - (j == o).mean():+.3f}"
              f" [{lo:+.3f}, {hi:+.3f}] on {len(o)} chips; qwen catches {(~j & ~o).sum()}/{(~o).sum()}"
              f" absent, Opus {(~m & ~o).sum()}")


if __name__ == "__main__":
    {"prep": lambda: prep(int(sys.argv[2])), "load": load, "score": score}[sys.argv[1]]()
