# § 14ew. What the captioner is told: the layout and a clear background, and not the drawn size (2026-09-25)

qwen3-vl's instruction was the same for every image, although the row already
knows things the model has to guess from the pixels. § 14ev put a montage's or
sheet's geometry into the prompt. This section asks the same of the other
cheap facts. `probes/caption_facts.py` prepends each fact to `caption.PROMPT`.
The score is `bench.subject_hit` at the 12-word budget on the hand-labelled
subjects (`evalset(source='opus')`), paired against the bare prompt with a
bootstrap 95% CI. 365 of the draw are live with a subject; 134 of them are
more than 30% transparent.

```
arm     subject   vs base                   names a background colour (134 clear rows)
base    0.463                               0.037
size    0.460     -0.003 [-0.030, +0.025]   0.037
alpha   0.466     +0.003 [-0.022, +0.025]   0.000
both    0.468     +0.005 [-0.025, +0.036]   0.000
```

* **A clear background is stated** (`caption.TRANSPARENT`, when `alpha_ratio`
  > 0.3). `prepare` drops alpha, so the model sees whatever RGB sat under it and
  names it: 5 of 134 captions did, which fell to 0 of 134. Subject accuracy is
  unchanged within +-0.025, an eighth of what best-of-n buys on the same
  set (§ 14eh). Across the corpus, 2.3% of qwen3-vl captions on such rows say
  "black background", against 0.9% on opaque ones. The merge gets the same line
  as a fact (`attrs.build_prompt`), because florence2 cannot be told. That half
  is not measured separately: it sits in the block the merge is already told
  never to contradict, next to the palette.
* **The drawn size is not stated.** The interval is +-0.03 around zero, and the
  merge already has the size among its facts.
* **Not tried, on purpose.**
  * The scraped title and the artist's words stay out of the captioner. Its
    caption is independent evidence that `align` scores against the image and
    `attrs` weighs against the artist (§ 14eh), and a captioner that has read
    the title can only echo it.
  * `human_medium` covers 1,165 live rows, and the merge already treats it as
    authoritative.
  * The colour count and palette are what the model is asked to describe from
    the pixels.
