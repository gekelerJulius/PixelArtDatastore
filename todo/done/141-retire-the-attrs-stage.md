## 141. Retire the `attrs` stage: the `merged` caption it writes has no reader on a row with a vector

* **Status quo** — `attrs` holds 1,892,370 gated rows (586,732 scene,
  1,305,638 sprite), 10-21 days of card at 62-127 calls/min. That is at least
  two thirds of the GPU lane's remaining work (§ 14iy). Its facet fields are
  paused, so the call writes `merged` and nothing else, and nothing reads
  `merged`:
  * the conditioning text `nouns.captions` reaches it only on a row with no
    vector, and every live row has one;
  * on the subject the noun text beats it by +0.087 [+0.050, +0.122]
    (§ 14hu);
  * on scene rows qwen3-vl alone beats it, +0.117 [+0.044, +0.190] on the
    subject (§ 14hv);
  * on the owner's whole-caption cards, qwen3-vl alone is preferred over the
    merge given it: 20 of 28 decided, 0.71 [0.51, 0.87] (§ 14iy).
* **Improvement** — take `attrs` out of `pipeline.STAGES`, as
  `caption-joycaption` and `embed-text` were. Keep `attrs.run` and
  `pad attrs --limit n` for a teacher sample, and keep every stored
  `merged` row. `neighbours` goes with it (98k pending, its one reader is
  `attrs`; `neighbors.run` stays callable). Say so in
  `docs/pipeline/13-...md`, `12-...md` and `docs/pipeline.md`'s table.
  Yardsticks:
  * `./status.py` over an hour: the GPU lane reaches `artist-focus` and
    `embed-image`, and nothing pends on `attrs`;
  * `tests/test_pipeline.py` passes.
* **Checks first** (each a grep plus one line in the PR):
  * `variants.captions`, `embed.py:525` (`pad embed text`) and the label
    deck's display fall back cleanly when `merged` is absent;
  * `artist-focus`'s pending clause and its comment ("gated the same way so
    `attrs` never reads a row this stage has not seen") are rewritten for a
    stage with no `attrs` behind it (see 144).
* **Code ready** — yes: two tuples out of `STAGES`, the docs, and the
  `SCENE_FIRST` and `GATED` tuples in `pg.py`.
* **Time** — ~45 minutes, no card. It saves 10-21 days of card. The owner
  decides it, because it ends `merged`'s growth. The case against is
  unmeasured detail (poses, facing), and nothing reads that on a sprite row.
  The halfway version keeps scene rows only, via `scene_p >= 0.5` in
  `pg.PENDING["attrs"]` plus its partial index (a revision). It saves 1.31M
  rows, ~7-14 days.

**Done 2026-10-16** — retired with the switch to Qwen3-VL-4B: `attrs` and `neighbours` (which fed only it) left `pipeline.STAGES`; `pg.PENDING`, the gate and the partial indexes are untouched, as with `embed-text`, so no revision; stored `merged` captions stay and `nouns.captions` still falls back to them (§ 14iy, § 14ja).
