# The soft share is the palette's (TODO 171)

previous: [chain-af: 25 steps, the padding kept, and two recall arms
(2026-10-23)](10-chain-af-25-steps-the-padding-kept-and-two-recall.md) · part of [Past DDO: what the critics read, what
the literature adds, and the next steps per outcome](../past-ddo.md) · next: [Queued steps, each with its outcomes and
the next step for each](12-queued-steps-each-with-its-outcomes-and-the-next-s.md)

The named-stats critic's lead statistic, soft share, is mostly made *after* the model.
k-means lays the colour budget along the drawing's smooth gradients. At k 16 soft is 0.25,
and at the prompt's ~24 colours it is 0.53, against the reals' 0.096 at 25. A Potts prior on
the image's own palette (ICM, Besag 1986; `POTTS` in the sampler, `probes/potts_offline.py`)
brings soft, speckle, edge and run length to the reals' range. On round 1 at CFG 1 (whose
chroma, 0.066, needs no x0.8) it gives soft 0.077, iso 0.038, edge 0.188 and run 4.48,
against 0.096 / 0.031 / 0.156 / 5.11. What Potts cannot reach is luminance high frequency:
CFG 3 draws 0.09, CFG 1 draws 0.11 and reals 0.143. SDEdit from a real at t0 <= 0.7
recovers 0.13-0.14, which puts that gap at high t. Potts does not rescue CFG 1, though:
its SigLIP is 0.873, since unguided samples miss the caption's content. chain-v samples CFG 1.5 / 2 raw at
the prompt's budget, so that Potts and chroma can be applied offline.
