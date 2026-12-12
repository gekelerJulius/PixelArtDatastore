# 7. `caption-florence2` — the fast captioner

> **Retired as a stage 2026-10-16** (todo/done/142, docs/measured/captioners.md § 14iy). It held 2.4M rows, 65 h of
> card, and its one reader that mattered was `attrs`' prompt, retired the same day. Its subject is 0.21-0.23 under
> qwen3-vl's, and the noun head beats it on the chip deck. The 694k stored captions stay; `pad caption florence2 --limit
> n` writes a sample. What follows is the stage as it ran.


The first real VLM pass, and the only captioner most of the corpus has. The
prompt names the subject *before* describing anything else, and never says
"sprite" or "character": the earlier wording primed models to find a character
everywhere — seed pods read as two humanoids, a clock gear train as a face.
Subject accuracy 0.32 → 0.40 on the game-asset eval set, same model, same
images.

That tuning does not reach this stage. Florence-2 is task-token driven:
`caption.florence()` sends `<MORE_DETAILED_CAPTION>` and `caption.PROMPT` is
never seen by the captioner nearly every image has - the measurement above is
from the ollama and HF-chat backends. The knob that exists here is which token,
and on the 150 hardest images `<CAPTION>` beat `<MORE_DETAILED_CAPTION>` at
half the cost (74ms against 145ms). Measured on failures only, so it is
TODO.md entry 2 and not yet a change.

**Its one real reader is `attrs`' prompt** (§ 14iy): `align`, a `verify`
feature and the label cards' proposals are the rest. Retiring the stage
follows `attrs` (todo/142).
