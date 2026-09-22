# 14ej. The medium gate fired at 0.5, not 0.15: 1,788,820 retired for 4.52% of the pixel art

*2026-09-21/22. `pad medium --retire-gate --gate-cut 0.5 --apply`, medium v4
fit on all 6,731 answered `is_pixel_art` cards; `medium.gate_loss`.*

Entry 76 charged 0.15 because 97-card bands could not tell 0.15 from 0.4. The
answered `:gate` deck is now 2,982 cards spread over the thirteen `EDGES` bands
(194-299 apiece), and at that width the upper bound stops swamping the point
estimate: the whole 0.05-0.5 range costs **288,572 pixel art at the 95% upper
bound, 4.52% of the corpus's, against the 5% budget** - so 0.5 is the highest
`EDGES` boundary that clears, and it is what fired.

|      band | cards | pix | rate ub |    pool | lost ub |
|----------:|------:|----:|--------:|--------:|--------:|
|  0.0-0.01 |   194 |   1 |   0.028 |  27,172 |     771 |
| 0.01-0.02 |   158 |   6 |   0.081 |  83,274 |   6,730 |
| 0.02-0.03 |   160 |   9 |   0.104 |  90,358 |   9,406 |
| 0.03-0.05 |   268 |  18 |   0.104 | 146,987 |  15,297 |
|  0.05-0.1 |   299 |  15 |   0.081 | 259,301 |  21,106 |
|  0.1-0.15 |   255 |  15 |   0.095 | 198,743 |  18,913 |
|  0.15-0.2 |   245 |  30 |   0.170 | 171,659 |  29,211 |
| 0.2-0.25  |   240 |  30 |   0.174 | 156,719 |  27,209 |
| 0.25-0.3  |   225 |  39 |   0.229 | 144,619 |  33,153 |
|  0.3-0.35 |   237 |  41 |   0.227 | 148,750 |  33,808 |
|  0.35-0.4 |   235 |  48 |   0.262 | 127,161 |  33,256 |
|  0.4-0.45 |   241 |  47 |   0.251 | 120,550 |  30,229 |
| 0.45-0.5  |   225 |  44 |   0.253 | 116,306 |  29,482 |

The shape is the point. The rate climbs from 0.028 to ~0.25 and then **flattens
across the top half of the range**: 0.25-0.3 and 0.45-0.5 are the same band
within noise. A model that separated pixel art from the rest anywhere near 0.5
would show a rate still rising there. It does not, so the cards above 0.25 are
buying a nearly constant ~25% loss rate per image and the budget, not the
score, is what picks the cut.

**Result**: 1,788,820 rows retired as `medium:v4:gate`, live **5,929,115**.
`reason LIKE 'medium:%gate%'` is 1,805,240, which includes 16,431 older
`medium:v2:gate` rows. Nothing is lost - `ingest.retire` keeps the row, the url
and the vector, so a wrong cut is one `--restore` away.

**The caveat § 14eb opened is still open.** `_pixpop`'s denominator - the
corpus's pixel art, which every `lost ub` share is quoted against - is measured
on `:random` cards dealt *before* `borderline` existed as an answer, so it
counts borderline as pixel art and is too large. Every share above is therefore
an **under**statement of the loss, 4.52% included. 200 fresh `:random` cards
fix it and have not been dealt. Entry 43's second bar - a fresh cohort before a
rule that rejects without asking stands per round - is likewise unmet: this was
one fire, authorised by the owner, not a standing rule yet.
