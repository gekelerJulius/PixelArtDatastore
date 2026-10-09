# The captioners, the merge, and the ruler they are scored on

Part of the measurement log; [the topic map](README.md) is one level up.

**One section is one file under [captioners/](captioners/); this file is the list.**
A section id is permanent and cited from the code, so a new section is a new file here under the next free id, and a wrong number is corrected by a later section, never by editing an old one.

| § | Claim |
|---|---|
| [1](captioners/1-where-pipeline-loses-information.md) | Where the pipeline loses information |
| [2](captioners/2-the-captioners-blind-tested.md) | The captioners, blind-tested — the fixed order stands |
| [2b](captioners/2b-the-captioner-bench-cannot-resolve-differences.md) | The caption bench cannot resolve the differences it is used for (its judge is Qwen3-Embedding, not SigLIP2) |
| [2c](captioners/2c-a-ruler-right-units-reverses-ranking.md) | A ruler with the right units, and it reverses the ranking |
| [2d](captioners/2d-the-size-conditional-captioner-order-survives.md) | The size-conditional order survives, at one end |
| [2e](captioners/2e-agreement-between-captioners-trust-signal-free.md) | Agreement between captioners is the trust signal, and it is free |
| [2f](captioners/2f-the-artist-right-false-average-align.md) | "The artist is right" is false on average, and `align` knows which ones |
| [2g](captioners/2g-knn-label-propagation-has-material-extraction.md) | kNN label propagation has the material; the extraction is the problem |
| [2h](captioners/2h-neither-align-nor-agreement-can-arbitrate.md) | Neither `align` nor agreement can arbitrate; the fixed order wins |
| [9](captioners/9-the-merge-model-cannot-be-demoted.md) | The merge model cannot be demoted — **rate column superseded by § 14g** |
| [12](captioners/12-the-tier-rule-works-two-captioners.md) / [12b](captioners/12b-the-merge-earns-call-tier-0.md) / [12c](captioners/12c-the-tier-split-rows-attrs-actually.md) / [12d](captioners/12d-the-three-facets-entry-8-turns.md) | The tier rule; the merge earns its call on tier 0 only; the split on what `attrs` still owes; the ten free-form fields compared to a human, three of them constants |
| [14d](captioners/14d-wd-tagger-fed-rgb-model-wants.md) / [14e](captioners/14e-what-wd-tagger-bug-reached-re.md) | wd-tagger was fed RGB where it wants BGR, and what that reached |
| [2i](captioners/2i-what-finished-reddit-pixelart-pass-actually.md) | What the finished `reddit:PixelArt` pass bought: +0.091, not +0.131 |
| [14j](captioners/14j-the-tags-right-wd-tagger-still.md) | The tags are right after the re-tag, and wd-tagger is still not a labeller |
| [14t](captioners/14t-entry-0-collected-predicted-own-result.md) | Entry 0 collected, and it predicted its own result to three places |
| [14ah](captioners/14ah-the-45-hour-qwen3-vl-backfill.md) | The 45-hour qwen3-vl backfill, killed on a 6-minute ablation |
| [14bv](captioners/14bv-one-call-does-replace-four-stages.md) | One qwen3-vl call does not replace four stages: -0.1233 [-0.1833, -0.0633] subject |
| [14cd](captioners/14cd-five-candidates-measured-their-own-task.md) | Five challengers on their own slots: Eagle2.5 ties pooled and flips by size; WeMM, Qwen3.8-27B, Spark-X2.5, LocateAnything lose |
| [14ch](captioners/14ch-eagle2-5-s-sub-32px-lead.md) | **Eagle2.5's sub-32px lead holds at n=500 (+0.103) and mostly washes out in the merge: +0.037 [-0.005, +0.079]** — declined as a stage |
| [14di](captioners/14di-entry-4-neighbour-keywords-lose-merge.md) | Entry 4: neighbour keywords lose to `merged` by -0.164 [-0.217, -0.114] where they fire; promotion -0.116; the below-GATE region is n=1 on `opus` |
| [14dk](captioners/14dk-entry-2-caption-names-subject-often.md) | Entry 2: `<CAPTION>` ties on subject within ±0.037 at 1.6x the rate; its +0.017 align cos is length, not quality; the merge arm is unread |
| [14do](captioners/14do-entry-2-merge-names-fewer-subjects.md) | Entry 2: the merge from `<CAPTION>` names fewer subjects, -0.026 [-0.046, -0.008]; the detailed token stays |
| [14eg](captioners/14eg-siglip2-cos-image-own-caption-below.md) | SigLIP2 cos(image, its own caption) is *below chance* as a bad-caption gate: AUC 0.378 (2026-09-20) |
| [14eh](captioners/14eh-best-of-n-works-within-image.md) | **Best-of-n works within an image: +0.196 pick-rate** — § 14eg's AUC asked the across-image question; the colour half was a variance artefact, and content/colour do not separate inside `emb_image` |
| [14ew](captioners/14ew-what-the-captioner-is-told.md) | **What the captioner is told: a clear background (background-colour mentions 0.037 -> 0 of 134, subject +0.003 [-0.022,+0.025]); the drawn size buys nothing (-0.003 [-0.030,+0.025]) and is not said** |
| [14ex](captioners/14ex-the-captioner-is-told-the-medium.md) | **The captioner is told the kind head's medium: non-pixel images called pixel art 0.805 -> 0.249 (-0.556 [-0.605,-0.504]), at 0.242 on pixel art the head misreads; "do not name the medium" frees the opening (-0.234) and buys no subject (-0.014 [-0.044,+0.017])** |
| [14gx](captioners/14gx-a-recolour-borrows-its-reps-caption.md) | **A recolour borrows its rep's merged caption with the colour words rewritten off the exact colour map: SigLIP2 pick-rate 0.134 -> 0.595 (+0.461 [+0.408, +0.511]), 68% of the way to its own merge (0.814), at 241 text calls/min against 62 for vision `attrs`** |
| [14ha](captioners/14ha-a-recolours-caption-on-content-alone.md) | **A recolour's caption on content alone (R@1 among 20 non-family neighbours, colour stripped): B ≡ the filtered rep caption (0.243 / 0.243); the colour-free prompt leaks a colour in 77.7% and loses -0.052 [-0.084, -0.019]; A's +0.070 lead flips to +0.091 for the rep's merge on the rep, so it is fit to the image a caption was written beside, not content** |
| [14hb](captioners/14hb-the-members-own-tags-close-the-gap.md) | **The shared caption plus the member's own diff tags (its wd tags the rep lacks, colour-naming ones dropped) ties the member's own merge on content: +0.072 [+0.033, +0.110] over the shared caption, +0.002 [-0.041, +0.045] against A, for no card; the rep's diff tags in the same slot do nothing (+0.002)** |
| [14hc](captioners/14hc-a-colour-goes-with-its-phrase.md) | **A colour is cut out with its phrase: broken text 42% -> 3% of rep merges (GPT-2 -0.072 nats/token), content -0.010 [-0.032, +0.012] against the word filter; an LLM told to remove colour kept one in 27% and broke 17%, so it is not the better target** |
| [14hd](captioners/14hd-a-parse-is-no-better-than-the-cut.md) | **A spaCy parse is no better than the phrase cut (GPT-2 +0.004 [+0.000, +0.008], CoLA -0.0003 ± 0.003, content -0.002 [-0.011, +0.006]) and drops 6x the content words; the cut's real hole was vocabulary: "blonde" and 19 more hues left a colour in 10.8% of held-out rep merges, now 0** |
| [14hr](captioners/14hr-text-off-the-stored-vector-and-strata.md) | **Text off the stored vector: the noun head's top 12 nouns name the subject as often as qwen3-vl's first 12 words (0.528 vs 0.538; -0.026 [-0.097, +0.040] against `merged`, TOST ±0.03 not passed) but the top noun is the subject on 14-18%; the nearest `merged` neighbour's caption is florence2-level (-0.151); Strata ties qwen3-vl (-0.008 [-0.068, +0.047]) at 32.7 img/min against ~200, thinking adds nothing, and it returns no logprobs** |
| [14hs](captioners/14hs-a-ruler-for-caption-methods.md) | **A ruler for caption methods: a name-then-compare text judge (agrees with a person 0.791 against lexical 0.583, shuffled floor 0.047) on 1,000 corpus-drawn subjects sees ±0.035 where § 14hr saw ±0.07; qwen3-vl ≡ `merged` within ±0.046, z-ranked top 12 nouns -0.036 [-0.071, +0.000], raw top 12's lead is its 0.096 floor, z is +0.21 at top 1** — supersedes § 14hr's levels |
| [14ht](captioners/14ht-a-subject-head-and-the-one-word-ceiling.md) | **A subject head on the stored vector equals its teacher at one word (0.551 against `merged`'s first noun 0.546; +0.12 over the z-ranked top noun) but no one-word reading of `merged` passes 0.60 against the 12-word caption's 0.741, so that bar is withdrawn; subject + z-ranked nouns read -0.044 [-0.080, -0.008] judged and +0.030 lexical against `merged`; the judge is not monotone on lists (top 3 score 0.431 under top 1's 0.551), so on a list it is a lower bound; 28.5% of the gated `attrs` backlog is scene rows, ~0.90M of 3.15M** — adds a limit to § 14hs |
