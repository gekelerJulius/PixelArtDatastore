# Captions, the carried map, and the move to Colab (2026-12-12)

previous: [commitment, noise and the coarse code](40-commitment-noise-and-the-coarse-code.md) ·
[index](../8-any-vs-raster.md)

one3_pyr7s forked pyr6 with A's carried soft map. Its draws got worse, and a sweep narrowed down why. In parallel,
probes measured what the captions carry, which led to one3_pyr8's caption data. The work paused here on the owner's
call to move to Colab; [todo 219](../../../../../todo/219-one-model-end-to-end.md) says where to pick it up.

## The carried map at 32 draw steps hurts

pyr7s (`pad/gen/recipes/one3_pyr7s.toml`): zero-initialised input projections read the last pass's probabilities on
the hidden pixels, palette channels and plan cells. Half the training steps read a gradient-free first pass at the
same mask (A's recipe, rule 48). The draw carries the previous step's map. Eval-only reads of the same weights
(`scratchpad/one3_pyr7s/step153007.pt`, 1140 train-min, logs `scratchpad/one3_pyr7s_<tag>.log`):

| draw | DINO | cap DINO | stat_gap | lone1 | struct | stroke | named | colour |
|---|---|---|---|---|---|---|---|---|
| carry off (`carry=0`) | 32.8 | 32.9 | .56 | .022 | .765 | .817 | .682 | .772 |
| **carry off, 128 steps (`s128c0`)** | **28.3** | **29.5** | **.16** | **.007** | **.732** | .784 | **.636** | **.721** |
| carry, 32 steps | 38.9 | 39.9 | 1.29 | .047 | .853 | .861 | .853 | .870 |
| carry, 128 steps (`s128`) | 34.3 | 36.4 | .73 | **.016** | .768 | **.788** | .836 | .860 |
| carry, 128 steps, palette map off (`s128p0`) | 34.5 | 37.1 | .85 | .018 | .750 | .785 | .867 | .868 |
| carry, map half flattened (`m50`) | 43.0 | 43.8 | 2.79 | .067 | .892 | .890 | .934 | .948 |
| carry, 128 steps, half flattened (`s128m50`) | 39.5 | 39.6 | 1.05 | .027 | .792 | .797 | .918 | .932 |
| carry, 128 steps, temperature 1.5 (`s128t15`) | 37.0 | 37.4 | .94 | .021 | .744 | .771 | .888 | .907 |
| no carry, a fresh map each step (`s128f`) | 35.5 | 37.2 | .85 | .018 | .792 | .784 | .876 | .887 |
| carry plus a fresh map each step (`s128cf`) | 34.4 | 35.3 | .67 | .018 | .757 | .778 | .821 | .850 |
| carry, 512 steps (`s512`) | 33.5 | 35.2 | .73 | .014 | .810 | .797 | .844 | .857 |

AUCs: a probe telling draws from reals, lower is better. The same weights drawn twice move DINO by about 0.1 and an AUC
by about 0.01, and pyr6 moved at most 2.5 DINO an hour, so the 6-point gap is the map, not noise. Carry off reads as
pyr6 did, so the projections cost nothing when unused.

Reading:
* **Step size is part of it.** At 32 steps each step un-hides many tokens, so the carried map describes a state
  far from the one the model now sees; training only ever showed it a map of the same mask. 128 steps closes most
  of the structure gap (struct .853 to .768) but not the colour one (.870 to .860).
* **The palette map is not the colour cost** (`s128p0` equals `s128`).
* **Flattening toward uniform hurts** at either step count: it puts mass on options a training map never spreads
  to, a state the model never saw (rule 92).
* **The map costs at every step count, and steps help on their own.** Carry off at 128 steps is the best draw
  the lineage has read (28.3 against 32.8 at 32 steps); carry at 128 is 34.3, the same ~6 points behind as at 32.
  A map made exactly as training makes it (`s128f`, a fresh first pass at each step's own state) is no better, so
  the cost is not a train/draw mismatch of the map: the model leans on its own doubt and that doubt misleads it.
  Knobs: `Draw.ctemp`, `Draw.fresh`, `Draw.cpal`, `Draw.cplan`, `Draw.cmix`.

The owner's reading: A was trained much longer before its soft map was added, so one3 may still be too
under-trained for the map to help, and there may be a turning point. The plan is to repeat carry on and off every
few hours on the pyr8 lineage, which keeps the self-conditioning training.

## What the captions carry

Text to image retrieval on held whole rows: each composed caption ranks 512 images by SigLIP2 cosine (the direction
conditioning needs; image to text is confounded by caption-kind hubness). `probes/palette/v3_cap_mix.py`, top-1 /
top-5:

| caption | top-1 | top-5 |
|---|---|---|
| tags only | .121 | .268 |
| tags, idf-weighted | .204 | .427 |
| training's mix (KEEP rates as fixed weights) | .432 | .574 |
| training's mix, KEEP sampled | .419 | .559 |
| the mix with idf tags | .453 | .623 |
| **title 1, view .3, desc 1.5, idf tags 1, author .5** | **.468** | **.643** |

Generic tags (hair, shirt, eye) dilute the one tag that names the image; weighting a tag's noun by its idf nearly
doubles tags-only retrieval (rule 93). Coverage on those rows: title .20, view .18, desc .35, tags 1.0, author .98.

**Rejected florence2 descriptions still pay.** `v3_side` keeps a florence2 description only when `agrees_any` finds
a title or tag that vouches for its subject. `probes/palette/v3_f2_reject.py --n 320`, title / view / idf tags /
author as the base, top-1 / top-5 within each group of 320:

| group | no desc | desc alone | desc x0.5 | desc x1 | desc x1.5 |
|---|---|---|---|---|---|
| desc kept | .447 / .650 | .791 / .950 | .784 / .934 | .825 / .959 | **.831 / .966** |
| desc rejected | .303 / .469 | .438 / .691 | .522 / .722 | **.547 / .731** | .544 / .741 |

A description with the wrong franchise or subject still gets colours, layout, pose and objects right, which tags
cannot say. Rule 91. Over the whole data: florence2 exists for 46.7% of 4.45M sources, 32.0% kept, 14.6% rejected.

**Windows were captioned as their source.** 80% of v3's rows are 128 px windows of larger scenes; the window's own
SigLIP2 vector sits at cos 0.852 to its source's (whole rows 0.988), and composed source captions often describe
what the window does not show (`probes/palette/v3_cap_quality.py`, `scratchpad/v3_cap_quality.log`). Built:
`Train.crop_text` (`Data.crops`): a window's image vector is the tower on the window itself, its caption the noun
head's tags off that vector. Vectors are cached in `scratchpad/v3/crop_sig.npy` (sparse, filled as read);
`crop_replay` reuses encoded windows to save tower passes.

## one3_pyr8's data

`probes/palette/v3_text2.py` writes `scratchpad/v3/text2.npz` (with a weight per segment, `w`: a tag's idf, 1
otherwise), `text2_vecs.npy` (text_vecs plus 650,435 rejected descriptions) and `noun_idf.npy`. Recipe
`one3_pyr8.toml`: pyr7s with `text = "text2"`, `pw = [1, .3, 1.5, 1, .5]`, `crop_text = 1`, `crop_replay = 0.5`;
fork of `scratchpad/one3_pyr7s/step153007.pt`. cap_* metrics change meaning at the fork; the others compare.

## Captioning the rest

Whole-image sources: 1.95M kept, about 0.95M with no florence2. florence2-large runs at 10.3 img/s with the card at
95% (`docs/measured/throughput/14ij-florence2-is-the-model-at-10-3-rows-a-second.md`), so about 26 card-hours.
Windows need none (crop tags). The web has no captioning benchmark on pixel art or game art; on the store's own
ruler qwen3-vl-8B names the subject at 0.376 against florence2's 0.243 at about 3 img/s
(`docs/measured/captioners/14cd-five-candidates-measured-their-own-task.md`). Candidates for a bake-off: florence2
large and base, Qwen3-VL-2B at native resolution (16-64 image tokens for a 128 px image) through vLLM, LFM2-VL-450M
or SmolVLM2. Score img/s with the card beside it, and the text to image lift on 512 held whole rows without florence2.

**The bake-off** (`probes/palette/v3_capgen.py`, `scratchpad/v3_capgen.log`, captions in `scratchpad/v3_capgen/`):
512 held whole rows with no florence2, drawn from v3 itself; text to image among them with the base caption
(title / view / idf tags / author) plus 1.5 x the generated description. Plain transformers `generate`, batch 16,
greedy; chat models asked for two short sentences at a 256 px long side, florence2 at 768.

| captioner | img/s | GB | top-1 / top-5 | description alone | words |
|---|---|---|---|---|---|
| none | | | .318 / .488 | | |
| florence2-large, 200 tokens (the store's) | 9.9 | 8.8 | .670 / .834 | .602 / .824 | 79 |
| florence2-large, 72 tokens | 11.7 | 8.8 | .670 / .834 | .602 / .824 | 62 |
| florence2-base | 23.8 | 4.8 | .572 / .812 | .516 / .783 | 62 |
| **Qwen3-VL-2B** | 10.2 | 5.7 | **.723 / .887** | **.732 / .875** | 47 |
| LFM2-VL-1.6B | 11.4 | 4.8 | .711 / .877 | .732 / .887 | 44 |
| LFM2-VL-450M | 18.5 | 2.5 | .658 / .857 | .645 / .830 | 52 |
| SmolVLM-256M | 4.5 | 8.3 | .396 / .596 | .264 / .438 | 18 |

florence2 past ~64 tokens is never read (SigLIP2's text tower stops there), so the cap is free but only 18%:
the 768 px encoder sets its pace. Qwen3-VL-2B writes the most specific text (counts, grid layout, colour per part).
None of these ran through vLLM, which serves Qwen3-VL and LFM2-VL; that rate is unmeasured.

## Caption following

The CE probe (`probes/palette/one3_cap_given.py`) shows the caption is used at the top level: shuffling it costs
1.52 nats at the 1 x 1 frontier. Draws still find their own caption in the top 5 of 256 only 0.02-0.04 of the time
(reals 0.28), so the loss is at draw time. Giving the draw the real plan levels does not bring it back
(`one3_cap_given.py scratchpad/one3_pyr6/last.pt --rows 64 --draw 64`, CPU, `scratchpad/one3_cap_given_draw.log`;
own caption's rank among the 64 rows, chance .016 / .078):

| draw | top-1 | top-5 |
|---|---|---|
| reals | .250 | .391 |
| free | .047 | .156 |
| real 1 x 1 code given | .047 | .172 |
| real 1 x 1 and 2 x 2 given | .047 | .125 |
| the whole real plan given | .047 | .125 |

One row is .016 and top-5's standard error about .045, so a given plan recovers at most about .09 of the .23 gap.
The caption is lost below the plan, in the palette and pixels, which fits the colour gap above: follow work starts
there, not at the first commitment.
