"""Entry 109: how often is "same author" not the same hand?

`deck` deals the cards `/pairs?draw=hand` serves: per site, SAME pairs of two
images by one author and DIFF pairs by two, shuffled together. Authors are
drawn uniformly (not images), as the held-out author yardstick draws them
(`probes/visreg_eval.py`), from those with >= MIN live images; a pair never
shares a sheet, variant or copy group. The deck file holds ids only.

`tally` scores the answers against `image_author.raw`: the share of
same-author pairs the owner called a different hand is the label noise every
author yardstick inherits, and the share of different-author pairs called the
same is how far a "same" answer can be trusted.

    .venv/bin/python -m probes.author_hand deck
    .venv/bin/python -m probes.author_hand tally
"""
import json
import random
import sys

from pad import db as dbmod
from pad.util import ci

SITES = ("pixilart", "reddit")
SAME, DIFF, MIN, SEED = 120, 55, 5, "hand1"
FILE = dbmod.STORE / "author_hand" / "deck.json"


def images(db, authors):
    """author -> its live image ids, with each id's groups."""
    out = {}
    for au, id_, groups in db.execute(
            "SELECT a.author, a.image_id, array(SELECT group_id FROM membership m"
            " WHERE m.image_id = a.image_id) FROM image_author a JOIN images i"
            " ON i.id = a.image_id WHERE i.state = 'live' AND a.author = ANY(?)", (authors,)):
        out.setdefault(au, []).append((id_, set(groups)))
    return out


def deck():
    db, rnd, cards = dbmod.connect(), random.Random(SEED), []
    for site in SITES:
        # md5 with the seed: a uniform draw of authors that a rerun repeats
        authors = [r[0] for r in db.execute(
            "SELECT a.author FROM image_author a JOIN images i ON i.id = a.image_id"
            " WHERE i.state = 'live' AND a.kind = 'person' AND a.source = 'scrape'"
            " AND a.author LIKE ? GROUP BY 1 HAVING count(*) >= ?"
            " ORDER BY md5(a.author || ?) LIMIT ?",
            (site + "/%", MIN, SEED, SAME + 2 * DIFF))]
        by = images(db, authors)
        for au in authors[:SAME]:
            for _ in range(50):
                (a, ga), (b, gb) = rnd.sample(by[au], 2)
                if not ga & gb:
                    cards.append({"a": min(a, b), "b": max(a, b)})
                    break
        rest = authors[SAME:]
        for x, y in zip(rest[::2], rest[1::2]):
            a, b = rnd.choice(by[x])[0], rnd.choice(by[y])[0]
            cards.append({"a": min(a, b), "b": max(a, b)})
        print(f"{site}: {len(authors)} authors drawn", flush=True)
    rnd.shuffle(cards)
    FILE.parent.mkdir(parents=True, exist_ok=True)
    have = json.loads(FILE.read_text()) if FILE.exists() else []
    keys = {(c["a"], c["b"]) for c in have}
    FILE.write_text(json.dumps(have + [c for c in cards if (c["a"], c["b"]) not in keys]))
    print(f"{len(cards)} cards dealt, {len(json.loads(FILE.read_text()))} in {FILE}")


def tally():
    db = dbmod.connect()
    got = {}
    # the newest answer per pair; a re-ask is a second look at the same card
    for site, same, value in db.execute(
            "SELECT DISTINCT ON (h.image_id, h.other_id) split_part(a.raw, '/', 1),"
            " a.raw = b.raw, h.value FROM answers h JOIN image_author a ON a.image_id = h.image_id"
            " JOIN image_author b ON b.image_id = h.other_id WHERE h.task = 'hand'"
            " AND split_part(a.raw, '/', 1) = split_part(b.raw, '/', 1)"
            " ORDER BY h.image_id, h.other_id, h.at DESC"):
        got.setdefault((site, same), []).append(value)
    for site in SITES + ("all",):
        for same, wrong in ((True, "different"), (False, "same")):
            v = [x for (s, sm), vs in got.items() if sm == same and site in (s, "all") for x in vs]
            sure = [x for x in v if x != "unsure"]
            if not sure:
                continue
            k = sure.count(wrong)
            lo, hi = ci(k, len(sure))
            print(f"{site:>9} {'same' if same else 'different'} author: {len(v)} cards,"
                  f" {len(v) - len(sure)} unsure; called {wrong} {k}/{len(sure)}"
                  f" = {k / len(sure):.3f} [{lo:.3f}, {hi:.3f}]")


if __name__ == "__main__":
    {"deck": deck, "tally": tally}[sys.argv[1]]()
