# 8. `caption-wd-tagger` — the opinion that can say nothing

> **Retired as a stage 2026-10-17** (todo/done/143, docs/measured/captioners.md § 14jd). It held 3.39M rows, ~16 h of
> card. Its reader was `content_tags`, and the stored noun head's sigmoid at 0.35 beats it there on the owner's chips:
> precision +0.124 [+0.106, +0.143] and recall +0.092 [+0.068, +0.114] at the same tag count. `noun-tags` (6n) writes
> that arm off the stored vector now. The stored lists stay; `pad caption wd-tagger --limit n` writes a sample. What
> follows is the stage as it ran.

A 315M illustration tagger, not a describer: a comma list of what it
recognises and silence otherwise, which is the opposite failure mode to a
VLM's confident invention. 60 images/s compiled, so it is the only second
opinion cheap enough to cover the corpus — ~6 hours a pass, where
joycaption's was 68 days.

By cost it belongs ahead of florence2 (16ms against 145ms). It is listed
behind it because `attrs` and `artist-focus` pend on "has any caption", and a
row holding nothing but a comma list of tags is not a row either of them
should read; listing the tagger second means no row is ever in that state.

Two things it needs and gets: images are padded to square on **white** (a
sprite on black reads as a silhouette to it), and the preprocessing runs on
`tmap`'s threads. That preprocessing is 18.4ms an image against a 17ms forward
pass — on the calling thread it doubled the stage. Folding its two resamples
into one is another 3.4x and is deliberately *not* done: it changes the tags
(mean Jaccard 0.84 over 64 images) and there is no labelled set here to say
which set is better. The cost is already hidden behind the card.

**What reads it** (§ 14iy): `content_tags` through `ingest.sync_tags`, and the
pending clauses of `artist-focus` and `attrs`. The noun head on the stored
vector beats it on the owner's chips (0.825 against 0.726, § 14gv) for no
card, so replacing the tag arm is todo/143.
