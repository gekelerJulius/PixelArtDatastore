"""Which images from the game subreddits are screenshots of the game itself.

r/Terraria, r/StardewValley, r/Undertale and r/PixelDungeon were scraped as
"fan art" and are mostly the game: inventories, base builds, dialogue boxes,
menus, phone photos of a monitor (owner, 2026-10-18). Medium's gate cannot
see it - a pixel-art game's screenshot *is* pixel art by MEDIA_MEANS, and 97%
of Terraria passes pix_conf 0.5 - so this ranks each live row by SigLIP2
zero-shot (max cos to a screen prompt minus max cos to an art prompt, the
notpix.score_vectors shape) and by density (mean cos of its 10 nearest within
the sub, against a 20k sample: a game's own frames sit close together).

    PAD_DEVICE=cpu python -m probes.game_screens OUT [Sub,Sub,...]
    python -m probes.game_screens OUT/scores.npz --retire [--apply]
Writes OUT/scores.npz; the second argument scores other subs (gamedevscreens,
IndieDev, ... - the dev subs post their games too). `--retire` retires every
row at or over its sub's CUT, skipping any a person has answered - a dry run
without `--apply` (docs/measured/bookkeeping.md § 14jk).
"""
import os
import sys

import numpy as np

from pad import db as dbmod, dupes, embed, ingest

SUBS = sys.argv[2].split(",") if len(sys.argv) > 2 else (
    "Terraria", "StardewValley", "Undertale", "PixelDungeon")
OUT = sys.argv[1] if len(sys.argv) > 1 else "scratchpad/game_screens"

SCREEN = [
    "a screenshot of a video game", "a screenshot of a 2D pixel art video game",
    "a game inventory screen full of item slots", "a video game menu with text",
    "a game user interface with buttons and icons", "a game HUD with health bars and hotbar",
    "a dialogue box in a video game", "a side-scrolling game world built from tiles",
    "a top-down farming game screenshot", "a roguelike dungeon map screenshot",
    "a phone photo of a computer screen", "a photo of a TV showing a game",
    "a screenshot of a phone app", "a screenshot of a chat or tweet",
    "a meme with a caption", "a battle screen in a retro RPG",
    "a stats and settings screen", "a world map with a minimap",
]
ART = [
    "pixel art fan art of a character", "a pixel art sprite on a plain background",
    "a pixel art illustration", "a pixel art portrait", "a pixel art animation frame",
    "a pixel art sprite sheet", "a fan art drawing of a game character",
    "a hand-drawn illustration", "a digital painting of a character",
    "a pixel art scene drawn by an artist", "a pixel art icon of an item",
]
# Each cut is where a 96-image sample of the band below it still held art
# and the band above it was screens: Terraria's 0.012-0.018 was ~4% drawings,
# so its cut sits higher than Stardew's, whose 0.006-0.012 was 95/96 screens.
# PixelDungeon below 0 is about half sprites and icons and above it is the game.
CUT = {"StardewValley": 0.006, "Terraria": 0.018, "Undertale": 0.006, "PixelDungeon": 0.0,
       **dict.fromkeys(("gamedevscreens", "IndieDev", "RPGMaker", "Unity2D", "gamemaker",
                        "gbstudio", "pico8"), 0.012)}


def retire(npz, apply):
    z, d = np.load(npz), dbmod.connect()
    human = {r[0] for r in d.execute(
        "SELECT image_id FROM verdicts UNION SELECT image_id FROM answers"
        " UNION SELECT image_id FROM image_facts WHERE source = 'human'"
        " UNION SELECT id FROM images WHERE human_medium IS NOT NULL AND source LIKE 'reddit:%'")}
    for sub in sorted(set(z["sub"]) & {f"reddit:{s}" for s in CUT}):
        m = z["sub"] == sub
        ids = [int(i) for i, s in zip(z["ids"][m], z["shot"][m])
               if s >= CUT[sub[7:]] and int(i) not in human]
        print(sub, "scored", m.sum(), "retire", len(ids), flush=True)
        for k, i in enumerate(ids if apply else (), 1):
            ingest.retire(d, {"id": i}, f"game-screenshot:{sub[7:]}", commit=False)
            if k % 2000 == 0:
                d.commit()
                print(" ", k, flush=True)
        d.commit()


def main():
    os.makedirs(OUT, exist_ok=True)
    d = dbmod.connect()
    src = ", ".join(f"'reddit:{s}'" for s in SUBS)
    ids, V = dupes.vectors(d, device="cpu",
                           where=f"image_id IN (SELECT id FROM images WHERE source IN ({src}))")
    V = V.float().numpy()
    sub = dict(d.execute(f"SELECT id, source FROM images WHERE source IN ({src}) AND state = 'live'"))
    s = np.array([sub.get(int(i), "") for i in ids])
    shot = (V @ embed.query_text(SCREEN).T).max(1) - (V @ embed.query_text(ART).T).max(1)
    dense = np.zeros(len(ids), np.float32)
    rng = np.random.default_rng(0)
    for name in set(s):
        m = np.flatnonzero(s == name)
        ref = V[rng.choice(m, min(20_000, len(m)), replace=False)]
        for a in range(0, len(m), 20_000):
            c = V[m[a:a + 20_000]] @ ref.T
            dense[m[a:a + 20_000]] = np.sort(c, 1)[:, -11:-1].mean(1)   # drop self
        print(name, len(m), "shot p10/50/90", np.percentile(shot[m], [10, 50, 90]).round(3),
              "dense p10/50/90", np.percentile(dense[m], [10, 50, 90]).round(3), flush=True)
    np.savez(f"{OUT}/scores.npz", ids=ids, sub=s, shot=shot, dense=dense)


if __name__ == "__main__":
    retire(sys.argv[1], "--apply" in sys.argv) if "--retire" in sys.argv else main()
