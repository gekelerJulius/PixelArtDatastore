# The image and text embedders, the fine-tune, and `emb_image` itself

Part of the measurement log; [the topic map](README.md) is one level up.

**One section is one file under [embedder/](embedder/); this file is the list.**
A section id is permanent and cited from the code, so a new section is a new file here under the next free id, and a wrong number is corrected by a later section, never by editing an old one.

| § | Claim |
|---|---|
| [3](embedder/3-how-much-corpus-training-data.md) | How much of the corpus is training data |
| [4](embedder/4-fine-tuning-verifier-moved-wrong-number.md) / [4b](embedder/4b-freeze-image-works-image-tower-bit.md) / [4c](embedder/4c-embpixel-better-verifier-moves-every-gate.md) | The fine-tune moved the wrong number; `--freeze-image` fixes it; `emb_pixel` is a better verifier and moves every gate |
| [4d](embedder/4d-embpixel-must-touch-notpix-worse-than.md) / [4e](embedder/4e-notpix-measured-against-real-negatives-ranking.md) | `emb_pixel` must not touch `notpix`; `notpix` against real negatives — the ranking is fine, the cutoff is not |
| [4f](embedder/4f-a-learned-head-over-prompt-cosines.md) | A learned head over the prompt cosines beats the prompt formula with sources held out (2026-09-14) |
| [4g](embedder/4g-more-prompts-help-kind-head-little.md) | More prompts help the kind head a little; the file scalars help neither (2026-09-14) |
| [14l](embedder/14l-embimage-two-encoders.md) | **`emb_image` was two encoders** — every cosine before § 14y was read off the mixture |
| [14m](embedder/14m-entry-11-s-per-source-breakdown.md) | Per source, `emb_pixel` wins on all 14 |
| [14v](embedder/14v-embed-image-61-5-img-s.md) / [14w](embedder/14w-entry-22-needs-no-delete-insert.md) / [14y](embedder/14y-entry-22-landed-embimage-encoder-now.md) | The re-embed: 61.5 img/s; no delete needed (`INSERT OR REPLACE` never worked on vec0); landed, 4,000 of 4,000 identical pairs at 1.0000 |
| [14ax](embedder/14ax-entry-1-s-second-run-finished.md) | Entry 1's second run is 0.001 *below* the first, and `pad bench embed` cannot see a `--freeze-image` run |
| [14ba](embedder/14ba-the-image-tower-has-gradient-available.md) | The image tower has free supervision: 42% of proved variant families lose to a random negative |
| [14bb](embedder/14bb-embimage-nowhere-near-isotropic-making-isotropic.md) | `emb_image` is far from isotropic, and making it isotropic fixes nothing we have |
| [14bc](embedder/14bc-the-image-tower-s-training-path.md) | The image tower's training path, and the two things the sampler had to be told |
| [14bi](embedder/14bi-the-image-tower-s-kill-gate.md) | The image tower's kill-gate: family violations 40.0% -> 26.7% for -0.0103 tag AUC (issued as a second `14bd`) |
| [14bg](embedder/14bg-entry-36-retrieval-cannot-see-image.md) | Retrieval cannot see the image tower (±0.034), the duplicate cosine can: 0.4505 -> 0.8393 held out — **its pair count corrected by § 14bj** |
| [14df](embedder/14df-entry-51-model-every-per-image.md) | Entry 51: no per-image task gains from another task's labels (reject ±0.0015 AUC); the shared MLP loses reject by 0.0055 |
| [14dh](embedder/14dh-entry-52-dinov3-s-unscaled-pixels.md) | Entry 52: DINOv3-S on unscaled pixels - LoRA ties frozen on every task (reject ±0.003 AUC), its own heads lose, frozen adds +0.0009 pixel-art AUC; not adopted |
| [14dl](embedder/14dl-entry-37-s-kill-gate-embpixelimg.md) | Entry 37's kill-gate: `emb_pixel_img` moves `GATE` 0.115 -> 0.105, puts the median recolour at 0.983 under `VETO` 0.99, and is equivalent on reject/pixel-art heads (±0.0017 AUC) |
| [14dn](embedder/14dn-entry-37-veto-re-read-held.md) | Entry 37: VETO re-read held out (§ 14dl ignored --heldout) - 0.9947 on proved pairs, 0.9969 on the band; at today's recolour share moved pairs clearing it fall 12.1% -> 1.1% |
| [14eb](embedder/14eb-the-medium-head-re-read-7.md) | **The medium head at 7,623 answers: P(pixel art) AUC 0.9846 family-folded and beats zero-shot on every held-out source - but `spriters` has 210 labels against 4.42M rows and `pixilart` none against 2.10M, so the number is read on the corpus this project used to be** |
| [14ec](embedder/14ec-medium-rank-6-linear-subspace-embimage.md) | "Medium" is a rank-6 linear subspace of `emb_image` holding 1.6% of its energy, and content retrieval does not need it (2026-09-20) |
| [14ed](embedder/14ed-palette-wide-shallow-subspace-embimage-retrieval.md) | Palette is a wide, shallow subspace of `emb_image`, and it is what retrieval trips over: removing 64 directions is +0.28 cat@1 (2026-09-20) |
| [14ee](embedder/14ee-projecting-colour-out-does-give-neighbours.md) | Projecting colour out does not give `neighbours` better material (2026-09-20) |
| [14eo](embedder/14eo-pixel-correct-input-is-not-better.md) | A pixel-correct SigLIP input (per-axis integer NEAREST + BOX) is **-0.010 top-1** on proved families and no better on subjects; compositing alpha is neutral (±0.013); not adopted (2026-09-23) |
| [14ep](embedder/14ep-alpha-levels-add-nothing-to-the-heads.md) | Pixel art's alpha is not 1-bit (31% of transparent live files have semi levels, median 17, mostly interior); level count alone is 0.648-0.794 AUC for pixel art, but added to the medium head it is **+0.0019 [-0.0011, +0.0045]** - the vector already carries it; not adopted, corpus pass not booked (2026-09-23) |
| [14er](embedder/14er-embedding-before-clean-fails.md) | Embedding before `clean` fails its kill-gate: on 3,000 changed rows cos(raw, clean) p50 0.994 but GIFs 0.894, and medium flips **3.0%** of rows while retiring 5.2% (head77 top-20%: 4.3% flips), mostly toward retiring more; the gate stays after `clean` (2026-09-23) |
| [14ey](embedder/14ey-visreg-appended-to-the-heads.md) | The VISReg vector appended to the heads: **pixel +.0018 [+.0006, +.0030]**, +.0007 over the shipped arm; reject bounded ±.007, kind and the SEEN four blind; the seventh representation change inside ±.002, so the heads stay on SigLIP2 and are label-limited (2026-09-27) |
| [14fa](embedder/14fa-file-scalars-on-held-out-sources.md) | The file scalars on held-out sources: the first run's **+0.049 on pixilart was retirement leaking through missing values** (not-pixel rows lacked the axes 10.1% vs 0.4%); complete-case pixilart +0.0015 [-0.010, +0.014], live-only nothing clears zero; not adopted (2026-09-27) |
| [14fc](embedder/14fc-rules-as-a-medium-label-audit.md) | Two file-evidence rules as a medium-label audit: each fires on the label it calls wrong 26% of the time; 61 askable, 46 already in cleanlab's 200; dealt to the front of `/label?q=again`, flip rate per band pending answers (2026-09-27) |
| [14fd](embedder/14fd-a-caption-ridge-is-not-a-content-subspace.md) | A caption ridge does not name a content subspace: W, reduced-rank and PLS readings all tie random on KnownWorld (≤ +0.067) and § 14ee's neighbour material (≤ +0.055); the fit is 0.16 cos above its shuffled floor and flat past 80k rows; entry 81 ruled out (2026-09-28) |
| [14fe](embedder/14fe-a-nonlinear-caption-head-is-not-content-either.md) | A nonlinear caption head predicts better and retrieves no better: an MLP beats the ridge by +0.016 held-out cos, but no head, alone or blended, beats the stored vector on KnownWorld (≤ +0.029) or neighbour material (≤ +0.041), and a shuffled head ties them all; entry 105 ruled out (2026-09-28) |
| [14ff](embedder/14ff-the-axis-catalogue.md) | The axis catalogue: dither (r23), aa (r25) and perspective (r70, a rank) die under INLP while random holds and cost recolour ≤0.002; bg (r32) survives but sits 0.63 inside colour and costs the kind head -0.118; the flip fails (recolour **-0.026**); 2x/3x NEAREST is near-invariant (cos 0.998); bases stored in `STORE/axes/v1.npz` (2026-09-28) |
| [14fv](embedder/14fv-a-content-lora-on-the-image-tower.md) | A content LoRA on the image tower (captions + noun P(yes), leashed at drift=4) moves entry 101's deck +0.004 [-0.002, +0.010] MLP, under a third of the 0.035 to the teacher, and costs variant mAP -0.048; run 2 (nouns through the text tower) pending (2026-10-02) |
