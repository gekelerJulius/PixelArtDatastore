## 139. Captions and tags from the stored SigLIP2 vector, not from a captioner per image

* **Status quo** — every image is encoded three more times after
  `embed-image` (florence2's DaViT, wd-tagger's EVA02, qwen3-vl's tower) and
  then merged by an LLM: `caption-florence2` 3.21M pending at 11.4 img/s
  (~78 h), `caption-wd-tagger` 4.59M at 57.4 (~22 h), `attrs` 3.09M at 62-127
  calls/min (~34 days). **The merge is the bill, not the captioners.**
  `merged` is on 616,560 live rows. The vector already names nouns better
  than any captioner (head 0.825 pair AUC on the chip deck against wd 0.726,
  florence2 0.69, `merged`'s own nouns 0.653, § 14gv; +0.016 [-0.011, +0.044]
  behind qwen3-vl's yes/no, § 14gg), and its top 12 nouns name the
  hand-written subject as often as qwen3-vl's first 12 words (0.528 vs 0.538,
  § 14hr) - but in no order: the top noun is the subject on 14-18% of rows.
* **Improvement** — a row's conditioning text comes from its stored vector
  plus exactly computed pixel facts, with a VLM only as a teacher on a
  sample. Yardstick, per option below: subject on the 377 live opus-set rows
  against `merged` (`probes/vector_text.py` prints it paired; 227-247 shared
  rows give about ±0.07, so ±0.03 needs `merged` on the rest of the set
  first), and the nouns it writes on the chip deck, which must not fall under
  the head's 0.825. A text that passes replaces `attrs` for the rows it
  covers; what that is worth is 34 days of card.
* **Code ready** — partial: `probes/vector_text.py` (noun text, neighbour
  caption, the paired score), `probes/strata_caption.py`, the heads in
  `scratchpad/content_distill.npz`. No subject picker, no decoder, no view.
* **Time** — steps 1-3 of the way forward ~5h, no card beyond ~120 `attrs`
  calls; option 2's gate ~half a day of work and ~1h of card.

Entry 137 is this entry's first rung (what the loader reads today); 134 is
its prefix half. Both stay where they are.

### What a caption has that the vector's nouns do not

1. **Salience** - which of the nouns is the subject. Measured, § 14hr; a text
   problem, the list holds the answer.
2. **A list rather than scores** - no rank is a cut (ranks 1k-10k are still
   47% yes, § 14gm); a per-noun cut needs asks.
3. **Relations, pose, facing, counts, lettering.** The flip is not an axis of
   the pooled vector (§ 14ff), so "facing left" cannot come from it by any
   method. Counts and layout are partly in `objects`' islands (118) and the
   sheet grid, which are stored.
4. **Content nobody named** - head and captioners fail together there (odds
   ratio 4.5, § 14gq); no vector-only method fixes it and neither does a
   better student.

Not in the gap: colour, size, palette, scale, dither, background, grid,
frames. They are computed from pixels, more exactly than a VLM writes them
(§ 14gx rewrites colour words from the colour map).

### The way forward, in order (proposed 2026-10-09)

Each step is a gate for the one after it, and the first three need no card.

1. **Sharpen the ruler first** (~1h). Every interval in § 14hr is ±0.07
   because `merged` covers 69% of 377 rows and the hit is lexical ("rat"
   misses "mouse"; "making" and "ui bar" cannot be hit). Run `attrs` on the
   ~117 uncovered rows (`bench caption merged` does it; minutes of the
   resident endpoint), and add a second hit that accepts a WordNet synonym or
   hypernym of the label's head noun, reported beside the strict one. No
   later step can be read at ±0.03 without this.
2. **A subject head** (~2h). The order is the gap, and its label is free:
   the head noun of `merged`'s first noun phrase, on 616k rows. Fit a softmax
   over the 2,000 nouns on the stored vector (`content_heads.fit`'s shape,
   one label per row) and score its top 1 and top 3 as the text. Bar: top-1
   within the ruler's bound of qwen3-vl's 0.538. If it clears, the sprite
   model's "tags + subject" is `subject head top-1` + `P(yes) head's nouns
   over their cuts` + pixel facts, a matmul per row, and step 4 follows. If
   it does not, the same top 12 go to the text LLM for the pick (241-584
   calls/min) before the idea is dropped.
3. **What does the vector hold beyond nouns?** (~2h). Fit the same heads on
   `merged`'s verbs, prepositions and count words ("holding", "riding",
   "on top of", "two", "row of") and read held-out AUC per word against the
   nouns' own. This is the cheap gate option 2 lacked: a prefix captioner can
   only write what the vector holds, so if relation words sit near chance it
   would add fluent prose around the nouns of step 2 and nothing else, and
   its card hour is not spent. Whatever does read well also becomes a tag.
4. **Write the loader's view and cut `attrs`' backlog to who needs prose**
   (137's deliverable, ~2h). Only the scene model reads a paragraph (50% of
   its rows, `conditioning-text.md`); the sprite model never does. So `attrs`
   is owed to scene-model rows and to a teacher sample, not to 3.09M rows:
   count them, and order the backlog by that before `reject_p` (132).
5. **Then, and only if step 3 found relations in the vector**: option 2's
   50k gate, with step 2's subject and the pixel facts as its text prefix.
6. **Owner, in parallel** (~100 cards, minutes): the Strata-vs-qwen3-vl A/B
   below. It decides the teacher for whatever step 5 or option 4 trains.
7. **Option 3 goes into `docs/generation/` as an open design question** for
   build step 1, with its no-card gap measurement. Nothing here decides it.

### Ideas the first gates suggested

* **Teach from the rows the store cannot already answer.** A teacher's
  captions are worth most where the vector is far from every captioned row
  or the heads are unsure; a k-centre draw over uncaptioned vectors
  (`dupes.topk_sim`) picks that set, instead of md5 order. Applies to any
  teacher, and makes Strata's 32.7 img/min matter less.
* **Facing, counts and lettering from pixels, not from text.** The pooled
  vector has no flip axis, so no student of it will ever say "facing left".
  A small classifier on the image itself (or on the vector of the image
  beside the vector of its mirror, one extra forward on a sample) reads
  facing; `objects`' islands and the sheet grid give counts; 126's text
  class gives lettering. Each is a prefix tag, and each takes an item out of
  what a caption is still needed for.
* **Strata as a text judge, not a captioner.** It tied on captions, but as
  the 125B text model it could grade "does this text name <subject>?" for
  step 1's ruler, where the lexical hit is weakest. A few hundred text calls,
  no image, so no vision rate to pay.
* **Standardise the noun scores wherever they are ranked.** The per-noun z
  over a pool sample turned `shirt eye ear body outfit` into `mouse ratfolk
  rat rodent sheet` for nothing. Search and 119's part-naming rank the same
  logits and may be paying the same base-rate tax; one line to try in each.

### Options, best first, with what the cheap gate said

1. **Nouns + computed facts as the text, a text-only pick of the subject.**
   *Not ruled out; the nouns pass, the order fails* (§ 14hr). Next is step 2
   above: a subject head fitted on `merged`'s first noun phrase, with the
   text LLM picking from the z-ranked top 12 as the fallback. Text calls are 241-584/min against 62
   with an image (§ 14gx, § 14di), and a fitted ranker is a matmul. Enough on
   its own for the sprite model, which takes tags or tags + subject and never
   a paragraph (`docs/generation/conditioning-text.md`).
2. **A prefix captioner on the stored vector** (ClipCap's shape): a small
   mapper from the 1152-d vector to 8-16 soft tokens of a small LM with a
   LoRA, trained on the 616k `merged` pairs, the head's top nouns and the
   pixel facts given as plain text beside it. *Not ruled out and no cheap
   test can:* its floor is the neighbour copy (0.379, florence2-level) and
   the nouns say the subject is there (0.528 at 12 words), so only training
   it answers. Gate: 50k pairs, ~1h of card, checkpoint on the 30-minute
   clock; subject and chip-deck nouns as above. Needs `inputs_embeds`, so
   transformers or vLLM, not llama-swap. Expect right subjects and invented
   relations, and `merged`'s mistakes inherited. Warning sign on file:
   caption-vector regressions sat 0.16 cos over shuffled (§ 14fd), scored on
   retrieval, not on text.
3. **No captions at training time: condition the generator on the image
   vector**, and reach it from text at inference through `pixel_nouns`' text
   tower plus a small prior (unCLIP's shape). The only option that removes
   captioning outright; the axis bases (§ 14ff) come as controls. *Not
   tested:* it is a generator design decision (build step 1), not a pipeline
   change. Risks to design against: the vector identifies the image
   (variants at cos 0.99), so it needs noise or dropout; the SigLIP adherence
   metric becomes circular. First gate, no card: the text-to-image gap of the
   tuned tower on rows with `merged`.
4. **One tower, shared patch tokens**: a projector from our SigLIP2's patch
   tokens into an LLM, run inside `embed-image`, so one forward yields the
   vector and the caption input. The only route to facing, counts and
   lettering. *Not ruled out, not cheap:* tokens cannot be stored (a 4x4 grid
   is 52 GB for `sprite-pretrain`, § 14fi), so existing rows are a re-forward
   at 52-61 img/s, ~40 h, plus days of training. Only if 2 fails on relations
   *and* a generator ablation says relations matter.
5. **Spend less on the pipeline as it is**, whatever else happens: skip the
   merge where it is a measured no-op (tier >= 1: +0.023, interval through
   zero, § 12b), work the backlog by `reject_p` (132), keep family
   inheritance (§ 14gx-14hb).

Smaller ideas not yet tried, each a CPU hour: sparse decomposition of the
vector over the tuned tower's noun embeddings (explaining-away instead of
independent per-noun scores; could be option 1's ranker); the noun head on
`objects`' island crops for counts (119's ground, costs a forward per crop).

### Ruled out, with the measurement

* The nearest captioned neighbour's `merged` caption as the text: -0.151
  [-0.212, -0.094] against `merged`, florence2-level (§ 14hr). Neighbour
  *artist* text as keywords: -0.164 (§ 14di); a naive neighbour vote (§ 2g).
* The raw top noun as the subject: 0.144, 0.179 standardised (§ 14hr).
* A linear or MLP caption head as content (§ 14fd, § 14fe).
* An image-tower LoRA for content: +0.004, variants mAP -0.048 (§ 14fv).
* The VLM on the head's shortlist: +0.014 to +0.025 at ~88 days (§ 14gi).
* Blending the head with zero-shot (+0.005, § 14gl); more rows, more
  capacity, a joint run (<= +0.008, § 14gw).
* One qwen3-vl call in place of the four stages: -0.123 subject (§ 14bv).
* Distilling wd-tagger or florence2 into heads: both already lose to the
  noun head on the deck, and wd is 22 h.
* Text-only-trained decoders (DeCap, CapDec): dominated, paired data exists.

### Strata as the teacher (§ 14hr)

Swift-1.5 Qwen3.8-Flash-Next IQ2_XS, 371 opus-set images: subject 0.504,
**-0.008 [-0.068, +0.047] against qwen3-vl** on shared rows, -0.061 against
`merged`, at **32.7 img/min** (card 95%) against ~200. Thinking on: 5.7
img/min and +0.000 [-0.100, +0.120]. It returns no `logprobs`, so it cannot
write the P(yes) labels the noun heads were distilled from. On the subject it
is not a better teacher than the one already resident, at 6x the cost.

Still open, and the reason not to close it: this score reads the subject,
which the vector already has. A teacher is wanted for item 3 of the gap
(relations, counts, facing, lettering), and that needs a person: ~100 A/B
cards, Strata's caption against qwen3-vl's on the same image, "which
describes it better" (`/ab` exists). At 32.7 img/min a 50k teacher set is
~25 h of card with the pipeline down, so the cards come first.
