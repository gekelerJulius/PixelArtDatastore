"""Draw a blind agreement sample and render it, for a human/qwen/Claude comparison.

Two strata, because a uniform draw over the key would be 92% "no dithering" and
say nothing about the class § 14ac's constant classifier missed: 30 images that
carry three or four answers (the only rows that can score `viewpoint`, `outline`
and `edges` at all), and 30 dither-only rows balanced 15/15 by the human's
answer. Selection knows the human labels; the *answerers* never see them, and
every rate below is reported per class so the stratification cannot flatter one.
"""
import json, os, random, sys
from PIL import Image
from pad import db as dbmod, facets

N_RICH, N_DITH = 30, 15
OUT = "scratchpad/blind"
MIN_PX, MAX_PX = 512, 1024
CHK = ((0xe6, 0xea, 0xf0), (0xf6, 0xf8, 0xfa))


def render(path, dst):
    im = Image.open(path).convert("RGBA")
    k = max(1, min(MAX_PX // max(im.size), -(-MIN_PX // max(im.size))))
    im = im.resize((im.width * k, im.height * k), Image.NEAREST)
    bg = Image.new("RGB", im.size)
    cell = 8 * k
    px = bg.load()
    for y in range(im.height):
        for x in range(im.width):
            px[x, y] = CHK[((x // cell) + (y // cell)) % 2]
    bg.paste(im, (0, 0), im)
    bg.save(dst)


if __name__ == "__main__":
    db = dbmod.connect()
    key = {}
    for r in db.execute(f"SELECT image_id, attr, value FROM attributes"
                        f" WHERE attr IN ({facets.ask_sql()})"):
        key.setdefault(r["image_id"], {})[r["attr"]] = r["value"]
    paths = dict(db.execute("SELECT id, clean_path FROM images WHERE id IN (%s)"
                            % ",".join(map(str, key))))
    rich = sorted(i for i, k in key.items() if len(k) >= 3 and paths.get(i))
    dith = {v: sorted(i for i, k in key.items()
                      if len(k) == 1 and k.get("dither") == v and paths.get(i))
            for v in ("dithered", "no dithering")}
    rng = random.Random(0)
    pick = rng.sample(rich, N_RICH)
    for v in dith:
        pick += rng.sample(dith[v], N_DITH)
    rng.shuffle(pick)

    os.makedirs(OUT, exist_ok=True)
    cards = []
    for n, i in enumerate(pick):
        dst = f"{OUT}/{n:02d}.png"
        render(paths[i], dst)
        cards.append({"card": f"{n:02d}", "id": i, "path": paths[i]})
    json.dump(cards, open("probes/blind_sample.json", "w"), indent=1)
    print(f"{len(cards)} cards in {OUT}/, key kept out of the sample file")
