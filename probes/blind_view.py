"""Does a model label the owner's cards differently on a contact sheet than
one card at a time? (§ 14jf)

A fresh blind draw (seed below, none of § 14je's cards), split by hash: half
of each deck goes on § 14je's sheets, half is written one card per file at up
to 512px. The arms are unpaired; the grid cards were then looked at again one
at a time (`P`, after `G` was committed), which remembers the first look and
so understates any difference. `--score DIR` reads
`probes/blind_view_labels.txt`."""
import hashlib, json, sys
from pathlib import Path
from PIL import Image
from probes.blind_owner import c, fpath, sheet, tile
from pad import db

OUT = Path(sys.argv[-1])
OLD, SEED = "blind-2026-10-17", "blind-view-2026-10-17"
N = {"hand": 40, "rej": 40, "pref": 36}


def h(x, seed=SEED):
    return hashlib.md5(f"{x}{seed}".encode()).hexdigest()


def picks(seed):
    """deck -> [(ids, owner answer)] in draw order, the same queries as § 14je."""
    out = {}
    hand = {(x["a"], x["b"]): x for x in json.load(open(db.STORE / "author_hand/deck.json"))}
    r = c.execute("SELECT image_id, other_id, value FROM answers WHERE task='hand' AND NOT reask").fetchall()
    r = sorted((t for t in r if fpath(t[0]) and fpath(t[1])), key=lambda t: h(f"{t[0]}|{t[1]}", seed))
    out["hand"] = []
    for a, b, v in r:
        x = hand[(a, b)]
        ma = [i for i in x.get("more_a", []) if fpath(i)][:2]
        mb = [i for i in x.get("more_b", []) if fpath(i)][:2]
        out["hand"].append(([a] + ma + [None] * (2 - len(ma)) + [b] + mb + [None] * (2 - len(mb)), v))
    r = c.execute("SELECT DISTINCT ON (image_id) image_id, value FROM answers"
                  " WHERE task='v:reject_suspect' AND deck IS NULL ORDER BY image_id, at DESC").fetchall()
    out["rej"] = [([i], "keep" if v == "true" else "reject") for i, v in sorted(r, key=lambda t: h(t[0], seed))]
    r = c.execute("SELECT DISTINCT ON (image_id) image_id, value FROM answers"
                  " WHERE task='f:pref' AND (deck IS NULL OR deck='pref') ORDER BY image_id, at DESC").fetchall()
    out["pref"] = [([i], v) for i, v in sorted(r, key=lambda t: h(f"p{t[0]}", seed))]
    return out


def old_ids():
    """§ 14je's cards, rebuilt from its own draw sizes."""
    o = picks(OLD)
    seen = {tuple(x) for x, _ in o["hand"][:30]}
    for deck, want in (("rej", {"keep": 20, "reject": 20}),
                       ("pref", {"1": 6, "2": 6, "3": 6, "4": 6, "5": 6, "notpix": 5})):
        for x, v in o[deck]:
            if want.get(v, 0) and fpath(x[0]):
                want[v] -= 1
                seen.add(tuple(x))
    return seen


def draw():
    skip, key, p = old_ids(), {}, picks(SEED)
    quota = {"hand": None, "rej": {"keep": 20, "reject": 20},
             "pref": {"1": 6, "2": 6, "3": 6, "4": 6, "5": 6, "notpix": 6}}
    for deck, n in N.items():
        q, got = quota[deck], []
        for x, v in p[deck]:
            if tuple(x) in skip or not fpath(x[0]) or (q is not None and not q.get(v, 0)):
                continue
            if q is not None:
                q[v] -= 1
            got.append((x, v))
            if len(got) == n:
                break
        grid = [t for t in got if int(h(f"arm{t[0]}"), 16) % 2 == 0]
        one = [t for t in got if int(h(f"arm{t[0]}"), 16) % 2 == 1]
        for n_, (x, v) in enumerate(grid):
            key[f"{deck}G{n_}"] = v
            # the paired second look, labelled after the grid was committed
            if deck == "hand":
                sheet(f"{deck}G{n_}_one", [x], [f"{deck}G{n_}"], box=420)
            else:
                tile(x[0], 512).save(OUT / f"{deck}G{n_}_one.png")
        for n_, (x, v) in enumerate(one):
            key[f"{deck}S{n_}"] = v
            if deck == "hand":
                sheet(f"{deck}S{n_}", [x], [f"{deck}S{n_}"], box=420)
            else:
                tile(x[0], 512).save(OUT / f"{deck}S{n_}.png")
        per = 5 if deck == "hand" else 8
        for s in range(0, len(grid), per):
            part = [x for x, _ in grid[s:s + per]]
            rows = part if deck == "hand" else [sum(part[:4], []), sum(part[4:], [])]
            labels = [f"G{s + k}" for k in range(len(part))] if deck == "hand" else \
                [f"G{s}-{s + 3}", f"G{s + 4}-{s + 7}"]
            sheet(f"{deck}G_{s // per}", rows, labels, box=200 if deck == "hand" else 240)
        print(deck, "grid", len(grid), "single", len(one))
    (OUT / "key.json").write_text(json.dumps(key))
    print("sealed", len(key))


def score():
    from pad.util import ci
    key = json.loads((OUT / "key.json").read_text())
    mine = dict(l.split(" ", 1) for l in (Path(__file__).parent / "blind_view_labels.txt").read_text().splitlines())
    M = {"S": "same", "D": "different", "U": "unsure", "K": "keep", "X": "reject", "N": "notpix"}
    for name, s in mine.items():
        deck, arm = name[:-1], name[-1]
        ours = [M.get(t, t) for t in (s.split(",") if deck == "pref" else s)]
        # P is the second look at the G cards, one at a time
        pairs = [(m, key[f"{deck}{'G' if arm == 'P' else arm}{n}"]) for n, m in enumerate(ours)]
        if arm == "P":
            g = [M.get(t, t) for t in (mine[deck + "G"].split(",") if deck == "pref" else mine[deck + "G"])]
            fix = sum(a != o == b for a, b, (_, o) in zip(g, ours, pairs))
            brk = sum(a == o != b for a, b, (_, o) in zip(g, ours, pairs))
            print(f"{name} changed {sum(a != b for a, b in zip(g, ours))}/{len(g)}: fixed {fix}, broke {brk}")
        if deck == "hand":
            pairs = [(m, o) for m, o in pairs if "unsure" not in (m, o)]
        k = sum(m == o for m, o in pairs)
        line = f"{name} {k}/{len(pairs)} {ci(k, len(pairs))}"
        if deck == "pref":
            num = [(int(m), int(o)) for m, o in pairs if "notpix" not in (m, o)]
            line += f"  within one {sum(abs(a - b) <= 1 for a, b in num)}/{len(num)}" \
                    f"  MAE {sum(abs(a - b) for a, b in num) / len(num):.3f}" \
                    f"  mean(mine-owner) {sum(a - b for a, b in num) / len(num):+.2f}"
        print(line)


if __name__ == "__main__":
    score() if "--score" in sys.argv else draw()
