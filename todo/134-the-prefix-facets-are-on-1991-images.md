## 134. The generator's prefix reads facets that are on 1,991 images

* **Status quo** — `docs/generation/conditioning-text.md` builds the tag
  prefix from `style` and `perspective` in `image_facets` and says "every
  prefix field already exists". `attrs` wrote those facets to 1,991 images
  before its facet half was paused (2026-10-09), of 8.9M live. Meanwhile the
  axis catalogue stores clean bases for medium, dither, aa, perspective and
  bg (`STORE/axes/v1.npz`, § 14ff), the kind head writes `medium:kind`
  corpus-wide, and the SEEN decks hold a person's answers for viewpoint
  (2,439), outline, edges and dither. The fields the design conditions on
  can be read off the stored vector for every row; none are written.
* **Improvement** — decide each prefix field's source, then write it as a
  `probe:<model>` fact over stored vectors (no file read, no card):
  perspective first, since it has both a base and labels. Yardstick, per
  field: held-out accuracy against the `human` answers with `util.ci`, and a
  field ships only at >= 0.85 lower bound on the rows it claims (it may
  abstain - the prefix drops fields 20% of the time by design, so coverage
  under 100% costs nothing). Rate before the pass: it should be a matmul
  over `dupes.vectors`, minutes for the corpus. `style` has no base and no
  deck; it waits on 103, and the doc says so instead of "already exists".
* **Code ready** — partial: the bases, `facets`' probes and `pg.FACT` exist;
  no stage or pass writes a prefix field.
* **Time** — ~3h for perspective and the doc; each further field ~1h.
