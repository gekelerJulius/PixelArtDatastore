# New representations for A: scales, boundaries, merges and continuous maps

[index](../idea-survey.md) · previous: [training on whole draws](04-training-on-whole-draws.md) · next: [gates and
order](06-gates-and-order.md)

Each of these is days to weeks of work and a big architecture change, so each needs the owner's heads-up. They are
ordered by how directly they attack the measured tell: region-scale layout, missing turns, and moves that are
single links.

## I19. Boundaries as strokes on the crack lattice, with corners as tokens

**Sources.** Vector-icon ARs draw closed paths as command sequences (IconShop
[2304.14400](https://arxiv.org/abs/2304.14400), OmniSVG [2504.06263](https://arxiv.org/abs/2504.06263)).
Floorplan models generate wall junctions and segments as a planar graph (HouseDiffusion
[2211.13287](https://arxiv.org/abs/2211.13287), the AAAI 2025 structured-graph model
[2408.16258](https://arxiv.org/abs/2408.16258)). Kopf and Lischinski's *Depixelizing Pixel Art* (SIGGRAPH 2011)
resolves which diagonal of a 2x2 crossing is connected, with four heuristics. That is the same decision A's diagonal
links make.

**Adapted.** The boundaries between pixels lie on a 65x65 crack lattice. A window's links are recovered losslessly
from two things:

* the set of crack edges, which gives the horizontal and vertical cuts;
* one diagonal bit pair at each X-junction, where all four cracks meet.

Wherever the four cracks around a 2x2 block are not all present, transitivity fixes the diagonals. The model is an
AR over strokes. A stroke is a start vertex, then moves from {straight, left, right, stop}, and it ends when it
meets a drawn boundary or the window edge. So every face is closed, and every region is a face. Then the X-junction
bits follow.

**Why.** A turn becomes one token, so the 18% turn deficit is a token rate the loss sees directly, not a pattern of
four links. Closure and consistency hold by construction. A stroke's error moves a whole edge, which is the move
size where critics have worked (learning 57). **Odds** 15%. **Cost** 1-2 weeks.

## I20. A merge-split process: the artist's order, generated top-down

**Sources.** Edit Flows ([2506.09018](https://arxiv.org/abs/2506.09018)) generates by edit operations whose
training path comes from an auxiliary alignment. Recurrent instance segmentation (Romera-Paredes and Torr 2016)
draws one instance a step. The waiting idea here, "artist order", is to merge down to a 2-4 colour draft and then
split.

**Adapted.**

* **Forward process.** Merge a real window's adjacent regions, closest colours first with jittered order, down to
  the partition its plan implies (adjacent plan cells with one code merged).
* **Reverse process.** The learned one splits: each step picks regions and cuts each one along links inside it.
* **The net.** A hold1-like trunk, with a region-level "split now" head and a cut field masked to the inside of the
  chosen regions.
* **What B gets.** The draft colours arrive with the hierarchy, so B can colour top-down as well.

**Rules.** Learning 49 says undoing random noise teaches smoothing. Here the noise is a sequence of real merges, and
every target is a real split, so the corruption has the data's own shape. That is the argument for overturning it,
and the first gate checks it: train 2 h, then draw from the real merged partitions (an oracle start) and read
region-count W1 and DINO on painted maps. **Odds** 15%. **Cost** 2 weeks. It is the step toward part 29's option 8.

## I21. A continuous region map with analog bits, polished by DUO (part 29 option 7)

**Source.** Pix2Seq-D ([2210.06366](https://arxiv.org/abs/2210.06366)) generates panoptic masks with continuous
diffusion on analog bits of the class and instance ids, then thresholds. Scaling the bits to 0.1 is reported to
matter.

**Adapted.**

* **What is generated.** Each region gets a random 8-d code, resampled every epoch, since region ids are unlabelled.
  A flow then draws the 64x64x8 map, which is region_map_probe's random-colour painting in continuous form.
* **Links.** Two neighbours are joined when their codes are within τ of each other. Clustering the codes before
  thresholding keeps the result transitive.
* **Why a continuous output.** The output is smooth, so the pathwise critics that worked here (DUO on Iris, sduo4)
  apply. Learning 57 says that every critic route that worked had a smooth output.

**Risk.** The edges have to land on pixels exactly. A blurred boundary quantises to jaggies and lone pixels, which
is the old raster line's failure (learning 12, conditional means). Use a flow with a sharp target, never MSE to a
mean. **Odds** 15%. **Cost** 1-2 weeks.

## I22. Next-scale A with within-scale dependence (part 29 option 5, plus Infinity)

**Sources.** VAR and Infinity ([2412.04431](https://arxiv.org/abs/2412.04431)), with Infinity's bitwise
self-correction (I4).

**Adapted.** Draw links at 8, 16, 32 and 64 px. A scale's partition is the index map downscaled by majority within
each block. VAR draws all of a scale's tokens in parallel, which is fine for latents behind a decoder. For link
tokens, a factorised draw within a scale gives speckle (learning 11). So each scale needs a short masked draw
(hold1-like, 16-64 steps) or a small AR, with the I1 mask. BSC-style corruption of the coarser scale lets the finer
one correct it. **Odds** 15%. **Cost** 1 week. It is worth running only if I6's next-cell AR shows that a shorter
sequence helps.

## I23. Pattern support: WFC's overlapping model as a gate, then motif tokens

**Sources.** WaveFunctionCollapse's overlapping model only places NxN patterns seen in the example. Karth and
Smith frame it as constraint solving, and later work learns the constraint
([1809.04432](https://arxiv.org/abs/1809.04432), [2605.13570](https://arxiv.org/abs/2605.13570)). The motif-token count
here: the top 4,096 4x4 tiles cover 76%.

**Gate (CPU).** Count the share of each draw's 3x3 and 4x4 partition patterns (canonical, colour-free) that are
absent from a few million real windows. Do it for hold1, arl1 and held reals; the reals give the floor. Learning
60's 13x13 statistics are averages, and support is a different question: a lone diagonal join may be a rare
pattern in an impossible context.

**If off-support patterns are well above the floor and cluster where the critics look,** give I6's local model a
vocabulary of 4x4 partition patterns as its output: a pattern id plus its joins to the drawn boundary. **Odds**
20% that the gate says yes.

## I24. Retrieval of a real link map as A's reference (G4, open again)

**Adapted.** Give A, either form, the real links of the nearest real window by plan and palette (never itself) as a
cross-attended reference, and train with retrieved neighbours. This is a source of real local shape in context,
which is exactly the tell.

**Rules.** Learning 41 asks for a retrieval control. Learning 53 found that caption-retrieved plans read worse,
because what counts is fit to the window. So use the window's own plan for retrieval, and check copying against
the reference by nearest-neighbour distance. **Gate:** an oracle read first (learning 51). Retrieve the nearest
*other* window by real-link similarity, the best reference retrieval could ever find, and see whether A gains at
all. A tie ends it. **Odds** 15%.
