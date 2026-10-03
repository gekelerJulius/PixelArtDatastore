# Measured on this corpus

Numbers from the store itself, one section per measurement, filed by the
question it answers. [model-research.md](../model-research.md) is outside
reading; where the two disagree, this wins. Every date is when the number was
taken, not when it was written up, and the card was free unless the section
says otherwise.

**The rules of the log.** A section id (`§ 14bz`) is global and permanent:
the code, TODO.md and the other docs cite it, so it is never renumbered,
moved between ids or deleted. A number that turns out wrong is corrected by a
*later* section, and the correction is marked in that file's index row -
**read the marker before quoting**.

**One section is one file.** `<topic>/<id>-<slug>.md` holds the measurement;
`<topic>.md` is the list of them with a one-line claim apiece, and this file
is the list of topics. A new section is a new file under the next free id:
**`14gr`** (`14gp` is held by entry 94's write-up). That split is what lets two of us write up different measurements
without either losing the other's words, and it is why a grep for an id lands
on one short file rather than in the middle of two thousand lines. There is no
generated id->path map to go stale: `ls docs/measured/*/14ee*` is the lookup.

Three renumberings exist and are the only ones. `14bd` was issued twice on
2026-09-08, and the second (the image tower's kill-gate) became **`14bi`**;
`14dy` and `14dz` were each issued twice on 2026-09-20, and the second of each
- the dedupe apply and the caption-cosine gate - became **`14ef`** and
**`14eg`**. `14eb`, `14eh` and `14ei` were each issued twice across two topics on
2026-09-21/22, and the later bookkeeping write-ups (the medium gate's recall,
entry 73's misses, the taste model) became **`14fs`**, **`14ft`** and
**`14fu`** on 2026-10-02. In every case the earlier write-up keeps the id.

| File | The question |
|---|---|
| [method.md](method.md) | How to measure here, and how to run a measurement (§ 5, § 6) |
| [captioners.md](captioners.md) | Which captioner, which merge, and the ruler they are scored on |
| [embedder.md](embedder.md) | The image and text embedders, the fine-tune, `emb_image` itself |
| [duplicates.md](duplicates.md) | Copies, recolours, frames, families, and the duplicate retirements |
| [tag-verification.md](tag-verification.md) | Is this tag true of this image |
| [attributes.md](attributes.md) | The SEEN attributes: the answer key and the instruments scored on it |
| [pixels-and-sheets.md](pixels-and-sheets.md) | The pixels on disk: the cleaner, noise, sheets, and what they damaged |
| [throughput.md](throughput.md) | Rates, serving flags, and the card |
| [bookkeeping.md](bookkeeping.md) | The scheduler's own costs, the schema, the test suite |
| [dependencies.md](dependencies.md) | A closed record: where hand-rolled code was benchmarked against a library |

**A standing caveat, checked and cleared.** Every cosine AUC before
2026-09-05 (§ 4c, § 14n, § 14p, § 14r, § 14x) was read off the two-encoder
`emb_image` of § 14l; § 14z re-ran the one the rest are built on after the
re-embed and it moved 0.0004.
