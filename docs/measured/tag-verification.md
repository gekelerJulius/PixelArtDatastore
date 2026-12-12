# Verifying a tag against the image

Part of the measurement log; [the topic map](README.md) is one level up.

**One section is one file under [tag-verification/](tag-verification/); this file is the list.**
A section id is permanent and cited from the code, so a new section is a new file here under the next free id, and a
wrong number is corrected by a later section, never by editing an old one.

| § | Claim |
|---|---|
| [14n](tag-verification/14n-sam3-sees-pixel-art-only-above.md) | SAM3 sees pixel art only above 128px and its localisation carries nothing — **"inside the incumbent's band" corrected by § 14p** |
| [14o](tag-verification/14o-what-tag-verification-problem-actually-consists.md) | What the verification problem consists of — **its 184 verdicts over 25 images superseded** (450 over 38, TODO entry 5) |
| [14p](tag-verification/14p-the-negative-control-harness-incumbent-under.md) | The negative control as a harness: the incumbent was under-reported by a quarter — **its `tags` column superseded by § 14x** |
| [14r](tag-verification/14r-entry-5-s-ensemble-per-condition.md) | Entry 5's ensemble, per condition |
| [14u](tag-verification/14u-entry-23-dead-wd-tagger-s.md) | wd-tagger's confidence is a tag prior, not evidence (0.3382 on the non-circular subset); the `tags` draw was never seedable |
| [14x](tag-verification/14x-14p-s-tags-column-re-collected.md) | § 14p's `tags` column, re-collected on a draw that reproduces |
| [14z](tag-verification/14z-the-neighbour-vote-worth-0-078.md) | The neighbour vote is worth +0.078; the re-embed was worth nothing |
| [14dg](tag-verification/14dg-entry-12-wd-tagger-has-no.md) | Entry 12: wd-tagger precision per confidence band - 0.60-0.72 below the 0.35 cut, 0.845 at it, 0.877 [0.844, 0.908] at 0.50; no usable lower cut |
| [14dm](tag-verification/14dm-entry-12-0-50-cut-drops.md) | Entry 12: a 0.50 cut drops 0.255 [0.250, 0.259] of shipped tags, 0.739 of them right - ~3.6 right lost per ~1.3 wrong removed, per image |
| [14ei](tag-verification/14ei-laya-a-system-one-decision.md) | Laya (System One, text) beats `agree` and separates every pair - 0.6317 tags / 0.8300 opus, 44.5 pairs/s - but worth 0.000 on top of entry 5's six features; Laya Vision is 0.203 balanced accuracy on `human_medium`; a typed-decision model has nothing to amortise over a handful of fixed questions, so these stay fitted heads on stored vectors |
| [14fr](tag-verification/14fr-four-judges-on-the-noun-chip-deck.md) | Four judges on entry 101's noun chip deck: Opus 5.5 kappa 0.777 [0.748, 0.804] with the owner, Sonnet 5.5 0.742, Bonsai 2 0.706, qwen3-vl 0.689; the local two rank the same (pair AUC 0.903 / 0.904) and their logit ensemble is +0.006 [+0.001, +0.012] over qwen3-vl |
| [14gv](tag-verification/14gv-entry-5-s-ensemble-on-the-chip-deck.md) | Entry 5's ensemble on 101's chip deck is 0.788 pair AUC, between wd (0.726) and the noun head (0.825): -0.037 [-0.060, -0.013] behind the head, and still -0.030 [-0.052, -0.006] refit on the chips; entries 101 and 5 close |
| [14jy](tag-verification/14jy-opus-on-caption-nouns-ties-the-judge.md) | Opus 5.5 checking the generator's qwen3-vl caption nouns, on 363 owner chips: kappa 0.547, +0.028 [-0.017, +0.074] accuracy over qwen3-vl's judge at a matched absent rate - not resolved better, so the 5,000-row pass stopped at 400 |
