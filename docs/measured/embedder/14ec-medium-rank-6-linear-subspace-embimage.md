# § 14ec. "Medium" is a rank-6 linear subspace of `emb_image` holding 1.6% of its energy, and content retrieval does not need it (2026-09-20)


`probes/medium_axes.py 20000`, CPU, no card, stored vectors only.

`medium.py`'s kind head is linear in the stored vector end to end - the prompt
block is `V @ text.T` and the scaler is affine - so the whole head folds into
one direction per kind,

    W_k = text.T @ (coef_k[:P] / scale[:P]) + coef_k[P:] / scale[P:]

Centred over the kinds (softmax is shift-invariant) v2's seven directions have
singular values 94.3 82.6 71.0 65.3 61.9 52.1 0.0: a **rank-6** subspace, no
dominant axis, and the sixth is worth more than half the first - medium is not
one "style dimension" but a small flat.

Removing it destroys the head, which is what makes it the medium subspace and
not an artefact of the fit. On 1,614 `human_medium` answers over the 7 kinds
(chance 0.143):

    stored vectors  0.774
    minus 1 axes    0.736      minus 4 axes   0.205
    minus 2 axes    0.532      minus 5 axes   0.102
    minus 3 axes    0.491      minus 6 axes   0.079

0.079 is *below* chance, i.e. the information is gone rather than merely
weakened. And the subspace is small: it holds **0.0161** of a unit vector's
energy.

Content retrieval is untouched by taking it out. `--set variants` at n=20,000
(20,001 images, 7,786 families of 2-8), paired bootstrap over items:

    stored vectors  cat@1 0.5576                          mAP 0.6321
    minus 6 axes    cat@1 0.5570 (-0.0005 [-0.0011,+0.0000])  mAP 0.6313 (-0.0008 [-0.0011,-0.0005])

The cat@1 interval covers zero; the mAP loss is real but is -0.13% relative,
against 1.6% of the energy and 0.695 of the head's accuracy removed. Medium and
content are **separable directions in this space**, not one entangled signal.

Two consequences.

* A content-conditioned caption prefix (the "a pixel art ..." problem, where
  the medium words match everything) can be fed `V - proj(V)` and lose
  essentially nothing of what the image *is*. The prefix stops carrying the
  medium and the decoder cannot spend its budget restating it.
* It is evidence for the same trick on any other axis we have labels for. The
  recipe needs nothing but a linear head and a label set: fit, fold the head
  into `W`, SVD, and measure what the projection costs on a task the axis
  should be irrelevant to. Colour is the obvious next one - `variants`
  families are recolours, so a colour subspace should *raise* cat@1 when
  removed, which is a sharper test than this one.

The absolute 0.5576 is not comparable with the 0.982 cat@1 quoted for `--set
variants` in TODO 78: that was the default n against a tiny candidate pool and
the pre-dedupe grouping (§ 14ef). Everything here is the paired delta on one
draw, which does not depend on the pool size.
