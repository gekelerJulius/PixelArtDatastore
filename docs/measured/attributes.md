# The SEEN attributes: the answer key, and the instruments scored against it

Part of the measurement log; [the topic map](README.md) is one level up.

**One section is one file under [attributes/](attributes/); this file is the list.**
A section id is permanent and cited from the code, so a new section is a new file here under the next free id, and a
wrong number is corrected by a later section, never by editing an old one.

| § | Claim |
|---|---|
| [14ab](attributes/14ab-the-attribute-key-blind-scored-model.md) | The answer key, blind-scored: the bar is 0.86 inter-annotator agreement |
| [14ac](attributes/14ac-qwen3-vl-cannot-answer-attribute-questions.md) / [14aw](attributes/14aw-a-second-labeller-worth-having-qwen3.md) | qwen3-vl cannot answer these questions — ruled out at n=96, and again at n=60 on a balanced stratum |
| [14ad](attributes/14ad-the-probe-ladder-110-labelled-images.md) / [14ae](attributes/14ae-four-backbones-ceiling-outline-0-72.md) | The probe ladder: `outline` is real; four backbones ceiling at ~0.75 |
| [14af](attributes/14af-accuracy-wrong-yardstick-probes-ship-abstaining.md) | **Accuracy was the wrong yardstick** — a SEEN column ships as precision at a coverage |
| [14aj](attributes/14aj-entry-30-s-outline-question-settled.md) / [14ak](attributes/14ak-viewpoint-238-labels-n-68-reading.md) | `outline` settled (0.791); `viewpoint` resolved and weak |
| [14al](attributes/14al-the-fixed-dither-deck-priced-own.md) / [14am](attributes/14am-the-aa-stage-137-rows-s.md) | `dither`'s 2x2 detector priced by its deck; `aa` is its complement, ~137 rows/s in the lane |
| [14an](attributes/14an-the-dither-deck-exhausted-extra-labels.md) / [14ap](attributes/14ap-the-edges-deck-ran-bought-positive.md) / [14ar](attributes/14ar-edges-three-values-now-189-answers.md) | The dither deck exhausted; the `edges` deck bought the negative tail and forced a third value |
| [14ao](attributes/14ao-label-q-tags-exists.md) | `/label?q=tags` exists |
| [14aq](attributes/14aq-a-score-ordered-deck-labels-wrong.md) / [14at](attributes/14at-balanced-cards-moved-dither-s-usable.md) | A score-ordered deck labels the wrong end; log-bin draws moved `dither`'s threshold 34x in coverage |
| [14as](attributes/14as-the-reweighting-cannot-be-validated-yet.md) | The two strata do not overlap, so the reweighting cannot be validated |
| [14au](attributes/14au-a-group-s-labels-certify-almost.md) | A group's clean sweep certifies almost nothing; its instrument certifies a lot |
| [14av](attributes/14av-five-decks-became-draw-deficit-over.md) | Five decks became one: need is `spend / entitlement` over five axes |
| [14az](attributes/14az-the-v3-edges-key-made-vectors.md) | The v3 `edges` key: rewriting the question beat every model (0.681), 0.03 short of shipping |
| [14bm](attributes/14bm-the-first-group-clears-14au-s.md) | `hf:lpc-4view` is 44/44 `soft shading only`: lb 0.93 over 248,798 images |
| [14bn](attributes/14bn-241-more-edges-answers-probe-reading.md) | The `edges` probe is provenance: 0.440 against a 0.568 majority inside r/PixelArt |
| [14fb](attributes/14fb-an-outline-detector-ties-the-head.md) | An outline detector from the pixels (ring darkness, ring colours) ties the head: covered-row AUC +.044 [-.067, +.158], appended +.006 [-.009, +.023] acc; blind at 177 answers, and the ~55 core-hour corpus pass is not booked (2026-09-27) |
| [14gn](attributes/14gn-the-low-colour-dither-rule-on-a-fresh-deck.md) | The <=4-colour dither rule (3x3 patches, no limit) on a fresh banded deck: **AUC 0.977 against 0.576** for the old rule (+0.401 [+0.298, +0.504]); score 0 holds 0/20 dithered, and precision climbs by quartile 0.11 -> 0.70, so > 0 is a rank, not a tag (2026-10-02) |
| [14in](attributes/14in-viewpoint-is-not-a-prefix-field.md) | **Entry 134 killed on its gate**: against 264 human `viewpoint` answers no value but "flat" clears a 0.85 lower bound from the full vector (0.648 strict), § 14ff's 70 directions (0.644) or a head taught by `attrs`' 1,833 facets (0.534, under the 0.564 majority); side view 0.655 [0.457, 0.821] and perspective 0.548 [0.360, 0.727] are ruled out, three-quarter and top-down unresolved at 11 and 3 claims; the prefix has no perspective field (2026-10-13) |
| [14jg](attributes/14jg-aa-reads-colour-on-black-not-masked.md) | `aa`/`dither` read colour composited on black (`features.on_black`), not `convert("RGB")`: masking alpha out cost `aa` **-0.056 [-0.102, -0.018]** AUC on the owner's edges answers (a sprite anti-aliases through alpha), on black is **+0.0088 [-0.0015, +0.0297]**; 2.85% of transparent rows move > 0.01 on `aa`, 0.05% on `dither` |
| [14jo](attributes/14jo-the-4s-and-5s-dither-for-colours-they-lack.md) | **The owner's 5s dither 8x as often as the 2s-3s** (0.258 [0.235, 0.282] against 0.027-0.031 at `dither` >= 0.0178; `pref_pred` climbs the same way, `aa` the opposite), and **~80% of their checkerboard pairs have no palette colour at the midpoint** an averaging loss would write (0.218 against chance 0.237); through klein's VAE a checkerboard dies first at 1x and fares no worse than any other multi-colour window from 4x (-0.005 [-0.035, +0.022]) (2026-10-20) |
