# § 14jk. The game subs were their games, and 372,622 screenshots are retired (2026-10-18)

r/Terraria, r/StardewValley, r/Undertale and r/Deltarune were scraped as fan
art (owner, 2026-09-15), and r/PixelDungeon and the game-dev subs as pixel-art
subs. A look at the sheets said most of what they gave was the game itself:
base builds, inventories, dialogue boxes, menus, ranking cards, phone photos of
a monitor. Medium cannot see this. `attrs.MEDIA_MEANS` counts "a pixel-art
game's screenshot" as pixel art, and 97% of Terraria passed `pix_conf` 0.5.

**The score** (`probes/game_screens.py`) is SigLIP2 zero-shot off the stored
`emb_image` vectors: the max cosine to 18 screen/UI/meme prompts minus the max
cosine to 11 art prompts, the `notpix.score_vectors` shape. It is CPU only, on
cores 8-19, and took 2m24s for 471k rows. Density within a sub (the mean cosine
of the 10 nearest) was computed too and not needed.

| sub | shot p10 / p50 / p90 |
|---|---|
| PixelDungeon | +0.025 / +0.049 / +0.071 |
| StardewValley, Terraria | -0.01 / +0.022 / +0.05 |
| gamedevscreens, RPGMaker, pico8, IndieDev, Unity2D, gamemaker, gbstudio | -0.03 to -0.013 / +0.014 to +0.020 / +0.04 to +0.055 |
| Undertale | -0.041 / -0.005 / +0.028 |
| PixelArt (the art baseline), aseprite, PixelArtTutorials, PixelArtNSFW, AnimatedPixelArt | -0.05 / -0.02 / +0.007 |

**The cuts were read by eye on 96-image samples of the band either side of
each cut.** A cut sits where the band above it was screens and the band below
it still held art. This is a membership judgement rather than a count, so a cut
erred high wherever a band was mixed:

* StardewValley 0.006: the 0.006-0.012 band was 95/96 screens or photos.
* Terraria 0.018: 0.006-0.012 was ~12-15/96 art and 0.012-0.018 ~3-5/96, with
  0.018-0.025 at 1-2/96.
* PixelDungeon 0: below 0 is about half sprites, icons and painted portraits,
  and 0-0.01 is the game and memes.
* Undertale 0.006: art up to the median, memes and battle screens from 0.003.
* The seven dev subs 0.012: 0.006-0.012 held ~5-10% art (key art, character
  sheets, a sword); 0.012-0.02 was screens and title cards in every sub looked at.

| sub | retired | live after |
|---|---|---|
| StardewValley | 173,835 | 35,911 |
| Terraria | 147,440 | 94,549 |
| PixelDungeon | 18,286 | 532 |
| RPGMaker | 9,633 | 5,748 |
| IndieDev | 9,325 | 8,763 |
| gamedevscreens | 5,649 | 3,787 |
| Unity2D | 4,359 | 3,713 |
| gamemaker | 1,324 | 1,110 |
| gbstudio | 1,304 | 1,180 |
| pico8 | 1,256 | 829 |
| Undertale | 211 | 390 |
| **total** | **372,622** | |

Every row is `ingest.retire` with reason `game-screenshot:<sub>`, so
`pad restore` brings any sub back. Rows a person had answered (verdicts,
answers, human facts, `human_medium`) were skipped whatever their score. That
was 1,107 rows, 636 of them IndieDev and 371 gamedevscreens.

**These subs are no longer scraped.** `scrape.ARCTIC_SUBS` lost the dev subs,
PixelDungeon and Playdate; `FANART_SUBS` and `--sub fanart` are deleted. Kept
under the cut, they would still have added screens at the rates above.

**r/PixelArt is left alone (owner, 2026-10-19).** Its top band (shot >= 0.03,
4,988 rows) read as ~90-95% art on a 96-image sample: artists' own game
mockups, maps and tilesets, with ~3-6% title cards and text screens. A cut
would cost 15-30 good images per bad one.

**The gates catch none of this.** At `GATE_CONF` 0.05, 0 of the 372,622
retired rows fail `pg.gate_sql()` and over 99% of each sub's live remainder
passes it, because `MEDIA_MEANS` counts a game's screenshot as pixel art. Read
by eye on 2026-10-19, the band 0.006 under each cut is still ~85% screens in
Terraria and Stardew (~30k rows) and ~50% in PixelDungeon and Undertale. In the dev subs, ~15-25% of what was
retired is mockup and sheet art of the kind r/PixelArt keeps. Both were
accepted as they stand. What the cuts left is for the gate models to learn,
and that needs screenshot negatives, since the medium gate passes these by
definition.
