# Evaluation (for `pad bench gen`, TODO 92)

previous: [Dithering: the in-between colour, drawn with two](01-dithering-the-in-between-colour-drawn-with-two.md) ·
part 2 of [Dithering: the in-between colour, drawn with two](../dithering.md)

* **Dither rate** of generations, with the same `dither.of` detector, per
  conditioning value of D6, against the training set's rate at the same
  `pref_pred` band (§ 14jo's table is the reference).
* **Speckle share**: near-colour pixels that differ from all four
  neighbours but sit in no checkerboard window. A factorised sampler shows
  up here first. The training set's own rate is the baseline.
* **Off-palette midpoints**: share of generated pixels that sit within
  MID_TOL of the midpoint of two neighbouring palette colours. This counts
  averaging where a dither belonged, and should match the truth's low rate.
* **Coarse-tone fidelity** (D1's loss as a metric) on reconstructions, at
  box 2/4/8, read beside per-pixel accuracy.
* **Sweep the sampler**: steps (D2), temperature, and the D6 condition's CFG,
  since each moves dither in ways a single FID never shows.

## Gates, cheapest first

1. **A toy that tests the theory on a model, CPU, minutes.** Train tiny
   generators on synthetic two-colour ramps and dithered shapes:
   (a) factorised CE, (b) (a) + D1 on straight-through samples,
   (c) masked diffusion at 1/4/16 steps, (d) a small one-step generator
   with D1 + D4. Read speckle share and box-4 tone against Bayer.
   *Prediction*: (a) speckles, (b) speckles less but cannot order,
   (c) orders with steps, (d) orders. A miss tells us the analysis above
   is wrong before any card time. *Run with the continuous flow added
   (§ 14jp):* (c) held at 1/4/16 steps, and the flow ordered without D1,
   which cost it.
2. **Pattern vocabulary from the 5s (CPU, minutes).** Over two-colour 4x4
   windows of dithered 4s/5s, how many distinct patterns (up to colour
   swap) cover 90% of windows, and what share are Bayer levels? This
   decides D3: a small vocabulary means a learned M is cheap, and a long
   tail means D4/D5 carry it.
3. **D6 in TODO 157's kill-gate run (free).** Add `dither` to the
   conditioning of both arms and read the dither rate of 200 samples by
   condition. It costs nothing extra.
4. **D1 as a second loss** in whichever arm survives 157 and the Iris
   head-only probe (learning-pixel-art gate 2), against the same arm
   without it, on the speckle and dither-rate rows above.

## Sources

* Halftoning as optimisation: Analoui and Allebach, [Model-based halftoning
  using direct binary
  search](https://proceedings.spiedigitallibrary.org/conference-proceedings-of-spie/1666/0000/Model-based-halftoning-using-direct-binary-search/10.1117/12.135959.full)
  (SPIE 1992); [Noise shaping for
  DBS](https://ebooks.spiedigitallibrary.org/journals/journal-of-electronic-imaging/volume-29/issue-3/033003/Noise-shaping-for-direct-binary-search-image-halftoning/10.1117/1.JEI.29.3.033003.full)
  (JEI 2020); Ulichney, *Digital Halftoning* (MIT Press 1987) for blue
  noise.
* Learned halftoning: Xia et al., [Deep Halftoning with Reversible Binary
  Pattern](https://openaccess.thecvf.com/content/ICCV2021/html/Xia_Deep_Halftoning_With_Reversible_Binary_Pattern_ICCV_2021_paper.html)
  (ICCV 2021): tone + blue-noise objectives on a binary CNN output, and a
  noise-incentive block against CNNs' flat-region degradation.
* Discrete gradients: [Gumbel-softmax](https://arxiv.org/abs/1611.01144)
  and its straight-through variant;
  [Gapped straight-through](https://arxiv.org/abs/2206.07235).
* Factorisation error in parallel discrete decoding:
  [DEMASK](https://arxiv.org/abs/2604.02560),
  [FeF-DLLM](https://arxiv.org/abs/2605.14305),
  [Breaking the Factorization Barrier](https://arxiv.org/html/2603.00045),
  [Jump Your Steps](https://arxiv.org/abs/2410.07761).
* Texture statistics: Gatys et al., *Texture synthesis using convolutional
  neural networks* (NeurIPS 2015).
* The rest (ReDDiT, UniGRPO, DMD2, drifting, SD-πXL) are cited in
  [learning pixel art](../learning-pixel-art.md#sources).
