# § 14ex. The captioner is told the head's medium: calling a non-pixel image pixel art 0.805 -> 0.249; freeing the opening buys no subject (2026-09-25)

TODO entry 84. `caption.PROMPT` opens "Pixel art, shown enlarged." for every
row, so the prompt already handed the model a medium - one medium for all of
them, and wrong wherever the kind head (`image_facts` `medium:kind`) says
otherwise. `probes/caption_medium.py` runs three arms on qwen3-vl, each one
clause away from the last, at temperature 0 (an arm whose prompt equals base on
a row reuses base's caption, which is what the stage would write):

* **base** - `prompt_for` as it was: "Pixel art" for every row.
* **given** - the opening replaced by the head's kind ("A 3D render, shown
  enlarged.").
* **quiet** - given, plus "The medium is already known, so do not name it."

Card saturated throughout (94%, 187 W), ~15 minutes for both sets.

## The hand-written subjects (`evalset(source='opus')`, n=363)

Only 7 of the 363 get a non-pixel given, so this set measures the no-harm side
and the *quiet* arm, which is entry 79's premise asked cheaply.

```
                          base    given                      quiet
subject@12                0.490   0.490 (+0.000)             0.477 (-0.014 [-0.044,+0.017])
opening names a medium    0.548   0.545 (-0.003)             0.314 (-0.234 [-0.278,-0.190])
```

Told not to name the medium, the model stops putting "pixelated" in the opening
phrase of a quarter of the captions, and the subject does not move. The upper
bound, +0.017, is a fifth of the +0.08 that subject-first wording bought the
same model (0.32 -> 0.40). **The words spent on the medium were not taking the
subject's place.** "Moves the phrase, not the budget" (entry 79) is now a
measurement and not an argument. It cuts against 79's own motivation, too: the
opening was not the bottleneck.

## The labelled media (live `human_medium` rows, no subject)

60 per kind where that many exist, plus 120 pixel-art rows the head gets wrong
and 60 it gets right. The score is the caption's claim about the medium. A
non-pixel image is scored wrong if the caption says pixel / pixelated / 8-bit /
16-bit anywhere. A pixel-art image is scored wrong if the caption names another
medium and never says pixel. Not naming a medium at all does not count as
wrong.

```
caption contradicts the label   n     base    given                      quiet
not pixel art                  385   0.805   0.249 (-0.556 [-0.605,-0.504])  0.242
  3d render                     60   0.650   0.083                           0.050
  line art or sketch            59   0.627   0.119                           0.119
  digital painting              53   0.849   0.415                           0.321
  photograph                    60   0.767   0.183                           0.167
  screenshot                    56   0.893   0.339                           0.375
  user interface or text        57   0.930   0.263                           0.281
  vector or flat illustration   25   1.000   0.160                           0.240
pixel art, head wrong          120   0.000   0.242 (+0.242 [+0.167,+0.325])  0.117
pixel art, head right           60   0.000   0.000                           0.000
```

**The model believes the prompt.** Under the old opening, 80.5% of captions on
non-pixel images called them pixel art: "Pixel art sign reading GAME OVER" over
a 3D render, "Pixel art mural of a man's face" over a photograph. The few that
disagreed spent their opening on disagreeing ("Not a pixel art image - this
is..."). Given the head's kind, the rate falls by 0.556. The failure mode
entry 84 warned about is real: on real pixel art that the head calls something
else, 24.2% of captions then name that other medium.

The per-kind "head right" rows are in-sample - the kind head trained on these
same `human_medium` answers - so the head is right on nearly all of them. The
effect of the given, conditional on what it says, is not in-sample; how often
it says the wrong thing in production is, and is estimated below from other
cards.

## Where it fires, and whether that is a win

Every one of the **245,179** live, gated rows whose head kind is not pixel art
has `pix_conf` < 0.5, and 219k of them are "line art or sketch". So the given
changes 4.9% of what the captioner sees, and only below the medium gate's
0.5. The change pays off when the head is right on more than
0.242 / (0.242 + 0.556) = **0.30** of those rows. The uniform `:random` card
stratum is the only unbiased read there. Of its answered rows that are live
today with `pix_conf` in [0.05, 0.5) and a non-pixel kind at deal time,
**8 of 9 are not pixel art**, with one more answered "unclear". The Wilson
95% lower bound on 8/9 is 0.57, nearly twice the break-even. The sample is
small, and the kind is the one at deal time rather than today's round.

## What shipped

* `caption.prompt_for` opens with `caption.MEDIUM[kind]` when the row's
  `medium:kind` is not pixel art, and with PROMPT's own opening otherwise. The
  stage's row query reads `kind` through the `image_facts` primary key: 0.2s
  for 500 rows.
* **quiet** is not shipped: it moves only the phrase.
* The subject effect of the given *on non-pixel images* is not measured: the
  hand-written subjects hold 7 of them. A subject set drawn from non-pixel
  rows would answer that. For these rows the claim about the medium is the
  larger error either way.
* Nothing changes for florence2, which cannot be told, or for `attrs`, which
  already has `human_medium` among its facts.
