"""Blind samples of the owner's answers for a model to label (§ 14je).

`python -m probes.blind_owner DIR` writes contact sheets and a sealed key to
DIR and prints only card numbers and sheet paths; the labeller commits to its
answers before the key is opened. `--score DIR` reads the key against
`probes/blind_owner_labels.txt`. The draw is by md5 over the seed, so it is
the same cards only while no new answer lands ahead of them in that order."""
import hashlib, json, os, sys
from pathlib import Path
from PIL import Image, ImageDraw
from pad import db

OUT = Path(sys.argv[-1])
SEED = "blind-2026-10-17"
c = db.connect()


def h(x):
    return hashlib.md5(f"{x}{SEED}".encode()).hexdigest()


def fpath(i):
    r = c.execute("SELECT clean_path, path FROM images WHERE id = ?", (i,)).fetchone()
    for p in (r[0], r[1]) if r else ():
        if p and os.path.exists(p):
            return p


def tile(i, box=240):
    im = Image.open(fpath(i))
    im.seek(0)
    im = im.convert("RGBA")
    k = max(1, min(box // max(im.size), 8)) if max(im.size) < box else 0
    if k:
        im = im.resize((im.width * k, im.height * k), Image.NEAREST)
    else:
        im.thumbnail((box, box), Image.NEAREST)
    bg = Image.new("RGBA", (box, box), (128, 128, 128, 255))
    bg.alpha_composite(im, ((box - im.width) // 2, (box - im.height) // 2))
    return bg.convert("RGB")


def sheet(name, rows, labels=None, box=240):
    """rows: [[id, ...], ...] - one card per row, images left to right."""
    w = max(len(r) for r in rows)
    S = Image.new("RGB", (w * (box + 6) + 40, len(rows) * (box + 22)), (40, 40, 40))
    d = ImageDraw.Draw(S)
    for y, r in enumerate(rows):
        d.text((4, y * (box + 22) + box // 2), labels[y] if labels else str(y), fill=(255, 255, 0))
        for x, i in enumerate(r):
            if i is None:
                continue
            S.paste(tile(i, box), (40 + x * (box + 6), y * (box + 22) + 18))
    p = OUT / f"{name}.png"
    S.save(p)
    return p



def draw():
    key = {}

    # 109: did one artist draw both? a, b, then two more by each side's author
    deck = {(x["a"], x["b"]): x for x in json.load(open(db.STORE / "author_hand/deck.json"))}
    ans = c.execute("SELECT image_id, other_id, value FROM answers WHERE task='hand' AND NOT reask").fetchall()
    ans = sorted((r for r in ans if fpath(r[0]) and fpath(r[1])), key=lambda r: h(f"{r[0]}|{r[1]}"))[:30]
    for n, (a, b, v) in enumerate(ans):
        key[f"hand{n}"] = v
    cards = []
    for a, b, v in ans:
        x = deck[(a, b)]
        ma = [i for i in x.get("more_a", []) if fpath(i)][:2]
        mb = [i for i in x.get("more_b", []) if fpath(i)][:2]
        cards.append([a] + ma + [None] * (2 - len(ma)) + [b] + mb + [None] * (2 - len(mb)))
    for s in range(0, len(cards), 5):
        print(sheet(f"hand_{s // 5}", cards[s:s + 5], [f"H{n}" for n in range(s, s + 5)], box=200))

    # 103: which of B and C is closer in style to A?
    r = c.execute("SELECT d.image_id, d.value, h.value FROM image_facts d JOIN image_facts h"
                  " ON h.image_id = d.image_id AND h.attr='style:triplet' AND h.source='human'"
                  " WHERE d.attr='style:card' AND d.source='deal'").fetchall()
    r = sorted((t for t in r if all(fpath(i) for i in (t[0], json.loads(t[1])["b"], json.loads(t[1])["c"]))),
               key=lambda t: h(t[0]))
    cards = []
    for n, (a, card, v) in enumerate(r):
        cd = json.loads(card)
        key[f"style{n}"] = json.loads(v)["pick"]
        cards.append([a, None, cd["b"], cd["c"]])
    for s in range(0, len(cards), 5):
        print(sheet(f"style_{s // 5}", cards[s:s + 5], [f"S{n}" for n in range(s, s + 5)]))

    # 48/50: would you reject it? latest answer per image, 20 keeps + 20 rejects
    r = c.execute("SELECT DISTINCT ON (image_id) image_id, value FROM answers"
                  " WHERE task='v:reject_suspect' AND deck IS NULL ORDER BY image_id, at DESC").fetchall()
    r = sorted(r, key=lambda t: h(t[0]))
    pick = []
    for want in ("true", "false"):
        pick += [t for t in r if t[1] == want and fpath(t[0])][:20]
    pick.sort(key=lambda t: h(f"r{t[0]}"))
    for n, (i, v) in enumerate(pick):
        key[f"rej{n}"] = "keep" if v == "true" else "reject"
    for s in range(0, 40, 8):
        print(sheet(f"rej_{s // 8}", [[t[0] for t in pick[s:s + 4]], [t[0] for t in pick[s + 4:s + 8]]],
                    [f"R{s}-{s+3}", f"R{s+4}-{s+7}"]))

    # 86: taste 1-5 / notpix, uniform deck answers, 6 per score + 5 notpix
    r = c.execute("SELECT DISTINCT ON (image_id) image_id, value FROM answers"
                  " WHERE task='f:pref' AND (deck IS NULL OR deck='pref') ORDER BY image_id, at DESC").fetchall()
    r = sorted(r, key=lambda t: h(f"p{t[0]}"))
    pick = []
    for want, k in (("1", 6), ("2", 6), ("3", 6), ("4", 6), ("5", 6), ("notpix", 5)):
        pick += [t for t in r if t[1] == want and fpath(t[0])][:k]
    pick.sort(key=lambda t: h(f"q{t[0]}"))
    for n, (i, v) in enumerate(pick):
        key[f"pref{n}"] = v
    for s in range(0, len(pick), 8):
        part = pick[s:s + 8]
        print(sheet(f"pref_{s // 8}", [[t[0] for t in part[:4]], [t[0] for t in part[4:]]],
                    [f"P{s}-{s+3}", f"P{s+4}-{s+7}"]))

    (OUT / "key.json").write_text(json.dumps(key))
    print("sealed", len(key))


def score():
    from pad.util import ci
    key = json.loads((OUT / "key.json").read_text())
    mine = dict(l.split(" ", 1) for l in
                (Path(__file__).parent / "blind_owner_labels.txt").read_text().splitlines())
    H = {"S": "same", "D": "different", "U": "unsure"}
    R = {"K": "keep", "X": "reject"}
    rows = {"hand": [H[c] for c in mine["hand"]], "style": list(mine["style"]),
            "rej": [R[c] for c in mine["rej"]],
            "pref": ["notpix" if v == "N" else v for v in mine["pref"].split(",")]}
    for task, ours in rows.items():
        pairs = [(m, key[f"{task}{n}"]) for n, m in enumerate(ours)]
        if task == "hand":
            pairs = [(m, o) for m, o in pairs if "unsure" not in (m, o)]
        k = sum(m == o for m, o in pairs)
        print(task, f"{k}/{len(pairs)}", ci(k, len(pairs)))
        if task == "pref":
            num = [(int(m), int(o)) for m, o in pairs if "notpix" not in (m, o)]
            print("  within one", sum(abs(a - b) <= 1 for a, b in num), "/", len(num),
                  " mean (mine - owner)", sum(a - b for a, b in num) / len(num))


if __name__ == "__main__":
    score() if "--score" in sys.argv else draw()
