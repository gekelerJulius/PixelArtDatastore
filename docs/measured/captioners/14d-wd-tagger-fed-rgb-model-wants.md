# § 14d. wd-tagger was fed RGB and the model wants BGR (2026-09-03)


Noticed from the output: orange flames tagged `blue fire`, over and over, while
the VLM and the merge said orange. `blue fire` is on the corpus at a rate a
Danbooru prior does not explain.

`SmilingWolf/wd-eva02-large-tagger-v3` was trained through cv2 and the timm
port kept the channel order. Nothing in its `config.json` says so - `mean` and
`std` are the plain 0.5 triples, and `resolve_data_config` produces an ordinary
RGB transform - so `caption.tagger` fed it RGB for the whole corpus.

Three solid squares and two corpus tiles, eva02-large on the E-cores, each run
twice with the channels as-is and reversed:

| input | as RGB (what shipped) | channels swapped |
|---|---|---|
| solid (220,40,30) | blue theme 0.99, blue background 0.89 | red theme 0.95, red background 0.92 |
| solid (30,60,220) | red theme 0.90, red background 0.86 | blue theme 1.00, blue background 0.86 |
| solid (40,180,60) | green background 0.94 | green background 0.92 |
| derived/244.png | **blue fire 0.99** | no colour tag above 0.35 |
| derived/106.png | blue fire 0.69 | mushroom 0.88, skull 0.77 |

Red and blue are exchanged; green is the swap's fixed point and does not move,
which is why the error looked like an occasional mistake rather than a
systematic one. It is not only colour tags: 106.png trades `blue fire` for
`mushroom` and `skull`, so the wrong channels cost recognition too.

Fixed in `caption.tagger`'s `prep`, one `Image.merge`. **Every wd-tagger row in
the store was produced with the bug** - 694k rows, ~4.3h of card to redo - and
until they are, any colour word in a `wd-tagger` caption is unreliable, `align`
and the merge included.
