# Caption pressure: where the caption can act (2026-11-11)

Part of [the native palette-index model](../palette-index.md).

**Question (owner, 2026-11-11).** Every index model so far ignores its caption. Following the caption is a must,
and it is tied to getting the right objects and structure. Should the caption be pushed harder?

**Where it stands.**

| Model | Input beside the caption | Held-out CE with / without caption | Gap |
|---|---|---|---|
| g3a, layout from the caption alone, random 128 crops | none | 1.7005 / 1.7044 | 0.004 |
| g3d, detail | the real's 4 px layout | | 0.0005 |
| G5, detail, autoregressive | the real's 4 px layout | 0.4143 / 0.4149 | 0.0006 |
| G6, 4 -> 2 px | the real's 4 px layout | 0.5051 / 0.5054 | 0.0003 |
| G6, 2 -> 1 px | the real's 2 px map | 0.3162 / 0.3165 | 0.0003 |

**Reading.**
* **The detail models are right to ignore it.** Given the layout, the caption says almost nothing more about the
  pixels. Pressure there would teach the model to contradict its layout.
* **The layout model is the failure.** It has nothing but the caption and still gains only 0.004. Two suspected
  causes, both untested until C1: a whole-scene caption does not describe a random 128 crop, and one pooled
  vector carries no "what is where".
* The caption and the structure are decided at the same place, the top of the [coarse-to-fine](coarse-to-fine.md)
  chain. Fixing one is fixing the other.

**Plan, in order.**
1. **C1, the path and the ceiling** (queued behind G6's bench, 2 x 30 min; `scratchpad/c1.sh`, `g3_layout.py` with
   `WHOLE=1` and `COND`). g3a's model and budget on **whole scenes**: each scene's centre square pooled to 32x32
   (cell = short side // 32, the cell's mode; `scratchpad/g2/whole.npy`), mirrored only. Two arms:
   * `c1_img`: conditioned on the image's own stored SigLIP2 vector. That is the most any caption could say, so
     its gap is the ceiling and it shows whether the conditioning path works at all.
   * `c1_cap`: the caption, as before. Its gap against g3a's 0.004 is what whole scenes buy, and against
     `c1_img`'s it is the caption's share of the ceiling.
2. **Whole scenes for every coarse level** of the chain (32 and 16 px cells of a 512 scene are a small grid).
3. **The caption as per-word tokens with cross-attention**, not one vector.
4. **Guidance at draw time.** Caption dropout is already trained in.
5. **Last resort:** a loss that scores the drawn layout against the caption with SigLIP. Heavy, and it has to
   pass a gradient through discrete tokens.

**If the caption stays the weak point: the text-encoder options** (owner, 2026-11-11), in the order to try.
Today every model reads the frozen SigLIP2 text tower's one pooled vector (`reward.text`). It was trained to match
whole images, so it names the kind of picture and carries little "what is where".

| # | Option | Cost | Try when |
|---|---|---|---|
| 1 | the same frozen tower's 64 per-word outputs, cross-attended (step 3) | only the cross-attention trains; cache once, about 7 GB at fp16 for 50k captions | `c1_img` opens a gap and `c1_cap` does not |
| 2 | a frozen language-model encoder (the T5 kind) in its place: better at positions, relations and counts | a second cache, a new dependency | option 1's gap is still small |
| 3 | fine-tune the pre-trained encoder with a small adapter, end to end | card memory; forgetting on 50k scenes | a frozen gap opens and then stalls |
| - | a text encoder trained from scratch | | **not planned**: 50k captions cannot teach language |

**C1, expected and what follows.**

| Outcome | Reading | Next |
|---|---|---|
| `c1_img` gap large (0.1 or more), `c1_cap` gap small | the path works, the pooled caption is the weak part | step 3; then a caption -> image-vector prior if the gap stays |
| both gaps large | crops were the cause | step 2: the chain's top levels on whole scenes, caption as is |
| `c1_img` gap near zero | the model ignores any condition | fix the architecture (condition in every block, not one token) before any pressure |

Expected: the first row. SigLIP's image vector knows the layout's colours and big shapes; a title mostly names
the subject.

**C1 result, `c1_img` (2026-11-11).** 5,695 steps in 30 min on whole scenes. Held-out CE with / without the
image's own vector: 1.981 / 2.000, 1.808 / 1.837, 1.658 / 1.687 at 10 / 20 / 30 min. The gap is 0.029, seven
times g3a's and still small. Split by how much of the layout is hidden (`scratchpad/c1_bymask.py`, the 509
held-out scenes, CPU):

| Hidden | CE with | CE without | Gap |
|---|---|---|---|
| 1.0 | 3.212 | 3.582 | **0.370** |
| 0.9 | 1.560 | 1.567 | 0.007 |
| 0.7 | 1.243 | 1.244 | 0.001 |
| 0.5 | 1.115 | 1.115 | 0.000 |
| 0.2 | 1.028 | 1.027 | -0.001 |

* **The path works.** With nothing drawn, the vector is worth 0.37 a cell.
* **A tenth of the layout replaces it.** Once 10% of the cells show, the vector adds nothing the loss can see: the
  visible cells already give the colours and the big shapes.
* **So the averaged gap is the wrong yardstick.** A condition acts on the first cells drawn, and "which object" is
  a few nats out of about a thousand for a layout. A likelihood loss will always price the caption near zero even
  when the draw follows it. From here the caption is read two ways: the gap with everything hidden, and SigLIP
  caption retrieval (R@1) on drawn layouts against the reals' layouts pooled the same way.
* It also says where the pressure goes: the first cells of the draw. Guidance there, and an order that commits a
  few cells at a time, matter more than a stronger encoder.

**C1 result, `c1_cap` (2026-11-11).** The caption on whole scenes, 30 min: held-out CE 1.709 with, 1.715 without
(gap 0.006; g3a on crops 0.004). By hidden share: 3.482 / 3.564 with everything hidden, **gap 0.082**, and zero
from 0.9 down. So the caption carries 22% of what the image's own vector does at the start of the draw (0.082 of
0.370). Whole scenes alone did not open it. First row of the outcome table: the path works and the pooled caption
is the weak part, with the correction above that the CE can only see it on the first cells.

**Caption following, measured directly** (`scratchpad/c1_follow.py`, the 509 held-out scenes; layouts coloured
with the scene's own palette, SigLIP2 caption retrieval among the 509; sheet `scratchpad/c1_cap/follow.png`).
Draws are 64 rounds in random order at temperature 1, the honest sampler.

| Layout | Caption cos | R@1 | Cos to the real's stored vector |
|---|---|---|---|
| the real image (stored vector) | 0.166 | 0.493 | 1 |
| the real's own 32x32 layout | 0.137 | **0.151** | 0.809 |
| a real layout under another scene's caption (chance) | 0.078 | 0.002 | 0.699 |
| `c1_cap`, CFG 1 / 3 / 6 | 0.081 / 0.084 / 0.086 | 0.010 / 0.016 / 0.016 | 0.685 / 0.689 / 0.689 |
| `c1_img`, CFG 1 / 3 / 6 | 0.086 / 0.084 / 0.082 | 0.012 / 0.022 / 0.018 | 0.696 / 0.696 / 0.695 |

* **The drawn layouts are speckle**, with at most a horizon. They sit at chance on every column, even drawn from
  the image's own vector, and guidance does not move them. It is the masked model's sampler again, at the layout
  level: this row measures the sampler, not the caption.
* **A 32x32 layout keeps under a third of the caption** (R@1 0.151 of the image's 0.493). The chain needs levels
  below a 6 px cell to carry "which object", or the caption must also reach the detail hops.

**G7** (`g3_layout.py` with `AR=1`, `scratchpad/g7.sh`): the same 15.1M transformer drawing the
whole-scene layout in raster order, 30 min an arm. `g7_cap` reads the pooled caption, `g7_words` the frozen text
tower's 64 per-word outputs as a prefix (option 1 above). Its NLL with and without the caption is the caption's
whole worth, and its draws are exact. Then `c1_follow.py` on both. Expect: layouts with real shapes, R@1 well
above 0.02 and under the real layout's 0.151, the per-word arm ahead. If R@1 stays at chance with clean layouts,
the caption is the weak point and the encoder options apply; if the layouts are still noise, the model is too
small or too short.

**G7 result, `g7_cap` (2026-11-11).** 6,411 steps in 30 min. Held-out NLL a cell with / without the pooled
caption: 0.956 / 0.958, 0.905 / 0.907, 0.889 / 0.892 at 10 / 20 / 30 min. A whole layout is about 910 nats and
the caption is worth 2.8 of them (0.0027 a cell x 1,024). That is the honest size of the caption for a
likelihood loss: 0.3% of the layout.

**G7 result, both arms (2026-11-11).** `g7_words`, the per-word prefix: NLL 0.891 with, 0.894 without at 30 min,
the pooled arm's gap. Caption following on the 509 held-out scenes, exact draws (`scratchpad/g7_cap/follow.png`):

| Layout | Caption cos | R@1 | Cos to the real's stored vector |
|---|---|---|---|
| the real's own 32x32 layout | 0.137 | 0.151 | 0.809 |
| chance | 0.078 | 0.002 | 0.699 |
| `g7_cap`, CFG 1 / 3 | 0.092 / 0.096 | 0.018 / 0.029 | 0.689 / 0.694 |
| `g7_words`, CFG 1 / 3 | 0.090 / 0.095 | 0.012 / 0.018 | 0.688 / 0.695 |

* **The sampler is fixed at the layout level too.** The AR draws are layouts: skies, horizons, ground, framed
  objects, coherent regions, no speckle. Sequence fixed texture in G5 and it fixes layout here.
* **They are layouts of some other scene.** R@1 0.02-0.03 against the real layout's 0.151, and no closer to their
  own real than a stranger's layout is (0.69 against 0.70).
* **Per-word tokens did not help** at this size and budget. Encoder option 1 is spent for now.
* The cause is the one the NLL shows: the caption is 0.3% of the loss, and 50k pairs in 30 minutes do not make a
  15M model learn it from that.

**The ceiling for the AR model, `g7_img`** ( `scratchpad/g7i.sh`): the same model on the image's
own vector, then the same table. If R@1 and the cosine to the real rise clearly, the layout model can follow a
vector, and the route is a caption -> image-vector step in front of it (a learned prior, or the retrieved
neighbours' vectors). If they stay at chance, a 15M model in 30 min cannot follow any global condition, and
the route is a stronger signal than likelihood: best-of-k by SigLIP at draw time, or a SigLIP loss on the draw.

**`g7_img` result (2026-11-11).** NLL with / without the image's own vector: 0.950 / 0.960, 0.898 / 0.910,
0.882 / 0.895 at 10 / 20 / 30 min. The vector is worth 13 nats a layout, five times the caption, and its share
was still growing. Drawn: R@1 0.018 / 0.020 at CFG 1 / 3, cosine to the real's vector 0.704 / 0.716 (chance
0.699). **Even told what the image is, the draw is some other scene.** So the caption is not the weak point yet:
a 15M model on 30 minutes of likelihood follows no global condition, whatever encodes it. The text-encoder
options above wait until a layout model follows the image vector.

**What follows from C1 and G7.**
* Sequence solves sampling at both scales; conditioning is the open half of the layout stage.
* The routes, by cost: (1) a longer and larger `g7_img`, since the vector's share was rising; (2) best-of-k by
  SigLIP at draw time, no training; (3) a retrieved real's layout as the condition (G4, now with aligned
  references), which hands over structure and caption together; (4) a SigLIP reward on the draw
  ([policy gradient](../../../todo/195-index-model-critic-policy-gradient.md)).
* Until one works, Iris's layouts remain the source (R@1 0.891 on whole scenes), and the detail stage's garbled
  objects on a *real* layout are the nearer blocker for the goal. The card goes back to that first.
