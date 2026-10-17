# The slots


Eight places a model sits in this pipeline. The incumbent's number is what a
challenger has to beat, and the last column is where that number came from.

| # | Slot | Incumbent | Number to beat | Where |
|---|------|-----------|----------------|-------|
| 1 | Image embedder (`emb_image`) | `siglip2-so400m-patch14-384` | 0.188 cat@1 pixelgpt, 0.870 class@1 assets | `bench.py` header |
| 2 | Image embedder, fine-tuned | `emb_pixel_img` (LoRA on the same tower) | margin 40.0% → 26.7%, dup cosine 0.4505 → 0.8393 | § 14bi, § 14bg |
| 3 | Text embedder (`emb_text`) | `Qwen3-Embedding-0.6B`, 1024d | never been a bottleneck; it is also the *ruler* for slot 4 | `embed.TEXT_MODEL` |
| 4 | Captioner | Qwen3-VL-4B as `qwen3-vl`, scene rows only (§ 14ja); florence2 and `attrs.rank`'s size order retired 2026-10-16 | subj@12 0.396 on 500 `opus` rows; 0.257 below 32px, where Eagle2.5 reads 0.360 | § 14ch |
| 5 | Reconciler (`merged`) | none since 2026-10-16 (todo/done/141); was qwen3-vl behind llama-swap | one call does not replace four stages: 12 points of subject worse, twice | § 14bv |
| 6 | Tagger | the noun head on the stored vector (`noun-tags`, § 14jd); `wd-eva02-large-tagger-v3` until 2026-10-17 | its own threshold defines the label, so score it on the non-circular subset only | CLAUDE.md |
| 7 | Tag verifier / grounding | whole-image cosine | **AUC 0.9348** on hand-written subjects, 0.6170 on wd's own tags; ensemble 0.8038 | § 14p, § 14z |
| 8 | Attribute probe | logistic regression over stored vectors | 0.72–0.75 on `outline` **whatever the backbone is** — this slot has a ceiling, not an incumbent | § 14ae |

### 1–2. Image embedder

```bash
pad bench embed siglip2,<challenger> --set ~/Projects/TheKnownWorld/assets
pad bench embed siglip2,<challenger>            # pixelgpt, 20k 24x24 sprites
```

A challenger is a new key in `embed.IMAGE_MODELS`, never an edit to the
`siglip2` repo string: that silently invalidates the corpus's stored vectors.
The new key gets its own `emb_<name>` table for free. Two standing results
shape the prior here: **DINOv3 and DINOv2 both lose to SigLIP2 on both eval
sets**, and **the fine-tune lever beats the base-model lever** — `emb_pixel_img`
won in-domain at no re-embed cost, so a challenger tower is only interesting if
fine-tuning *it* is on the table. Also price the swap, not just the score: a
corpus-wide re-embed is ~4.7h and five thresholds (`notpix`, `dupes`,
outliers, sheetness, `align.GATE`) are calibrated on the vectors it replaces.

`--freeze-image` fine-tunes are invisible to this bench: their vision weights
are bit-identical to `siglip2` and the bench scores the same vectors twice
(§ 14ax).

### 3. Text embedder

Changing `embed.TEXT_MODEL` re-scores every captioner ever benched, because
`pad bench caption --cosine` matches candidate captions against ground truth
through it. That is a reason for care, not for never doing it — but a swap
means re-running the caption table above it, so it is priced as a slot-4
change too.

### 4. Captioner

```bash
pad bench caption florence2,joycaption,<challenger> --set opus   # 866 hand-labelled subjects
pad bench caption ... --by-source                                # entry 0's yardstick
```

`--set opus` is the only set labelled in a captioner's own vocabulary. Two
things that have caught every previous challenger: **the ranking flips with
sprite size** (a small model reads a small sprite — hence `attrs.rank()` being
size-conditional, and hence "bigger model" not being an argument on a corpus
that is 38% opengameart sprites), and **the merge prompt is worth more than the
choice of second model** — the ensemble scored *below* its best member until it
was told to commit to a subject.

### 5. Reconciler

Schema-constrained reconcile, so IFEval-type instruction-following is the axis,
not coding or math. It shares one llama-swap entry with `caption` and
`artist-focus`, which is deliberate — it is what stops the card swapping every
time the scheduler alternates lanes. A challenger that needs its own entry is
paying a model swap per lane change, and that cost belongs in its estimate.

### 7. Tag verifier / grounding

```bash
pad verify agree,cosine,<challenger> -n 200 --set opus   # comparable with § 14p
pad verify --ensemble --set tags                          # the real population
```

The slot where the most money has been lost. SAM3 was supposed to beat a
whole-image cosine at "is the knight anywhere in these pixels" and did not:
presence 0.697, **mask area 0.557**, against the cosine's 0.9348 on the same
200 rows — and 0.812 above 128px against 0.650 below 32px is why. Localisation
carries nothing on sprites. Any grounding model arrives with that prior and
the same 200-row gate.

**LocateAnything-3B then scored 0.5025** on that gate (§ 14cd) — a box for
100% of true prompts and 99.5% of false ones — so the prior is now two
instruments deep and the next candidate needs a reason it will abstain, not a
better detector. A probe writes `probes/<name>probe.json` and
`verify.replay` reads it back, so ranking a fourth one costs no GPU.

### 8. Attribute probe

`pad probe <attr> --dry`. Four backbones gave 0.72–0.75 on `outline` — the
ceiling is the label, not the vectors, so a new encoder does not move this
slot and should not be justified by it.
