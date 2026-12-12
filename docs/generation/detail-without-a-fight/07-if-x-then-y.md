# If X, then Y

previous: [Where it is lost, measured (2026-10-22)](06-where-it-is-lost-measured-2026-10-22.md) · part of [Detail
without a fight: where the Iris LoRA loses it, and losses that agree with MSE](../detail-without-a-fight.md)

- **CFG 1 against CFG 3.**
  - If CFG 1 has more detail and less background, guidance simplifies the
    layout, and the interval runs should confirm it.
  - If CFG 1 is messier, or the two are equal, guidance is not the cause,
    and the interval runs are expected to be null.
- **Guidance interval (0.22, 0.84) and (0, 0.7).**
  - If one lifts edge and lowers background share with both C2STs inside
    their CIs, it becomes the default sampler, with late projection, and DDO
    is re-benched with it.
  - If (0, 0.7) lifts detail but loses the prompt's composition, the high-t
    guidance is needed but too strong there. Try a ramped scale (1.5 at
    t > 0.7, 3 below) or APG, about 1 h each.
  - If both are null, drop the guidance family (APG, CFG-Zero*) unrun.
- **DDO's 1 h kill-gate** (alpha 4, tau 1e-3).
  - *Crash or OOM.* It is two graphs plus two reference forwards at 3B. Fall
    back to reference losses computed first under no_grad, or to alternating
    real and fake steps.
  - *Divergence.* That is d_real or d_fake running away, or held-out loss
    rising. Raise tau to 1e-2 (smaller beta) and set alpha 1, as 30 min
    arms.
  - *Null.* If d stays near 0, beta is too weak: tau 3e-4. If d separates
    and the samples do not move, the reference samples are stale, so run
    round 2 on fresh samples. Check the colour and size statistics of fakes
    against reals first. A discriminator that learns colour count instead
    of detail moves nothing useful.
  - *Pass.* Run self-play rounds: fresh 512 samples from the new weights,
    reference := new weights, 1 h each, benched each round. Continue while
    both C2STs fall. Then the alpha/tau grid and an n = 256 bench.
  - *One critic up, one down.* Read the arm stats (colours, Lrange, dither)
    for what it traded, and pair it with late projection.
- **TODO 162 SIZE arm.** If large-canvas detail rises, size tags join the
  default prompts and the next DDO round. If it is null, 162 closes.
- **If DDO and the sampler stall together:** the t 0.5-0.7 window is a
  capacity question after all. Run T_MU > 0 (logit-normal shifted towards
  high t, MSE kept) for 1 h; it is the positive reweighting that cannot
  fight MSE. Then discriminator guidance on DDO's sample set, then 163.
- **Not on the card, built while it is busy:**
  - ~~a prompt-following number~~: built, above;
  - dither-conditioned data: not needed as stated. 20% of the training
    set carries the tag, and it is followed at a third and rising. Longer
    training is the cheaper lever.

[Kynkäänniemi et al. 2024]: https://arxiv.org/abs/2404.07724
[Sadat et al. 2024]: https://arxiv.org/abs/2410.02416
[Fan et al. 2025]: https://arxiv.org/abs/2503.18886
[Karras et al. 2024]: https://arxiv.org/abs/2406.02507
[AutoLoRA]: https://arxiv.org/abs/2410.03941
[Chung et al. 2022, MCG]: https://arxiv.org/abs/2206.00941
[Ning et al. 2023]: https://arxiv.org/abs/2301.11706
[Li et al. 2023, time-shift]: https://arxiv.org/abs/2305.15583
[MixFlow 2025]: https://arxiv.org/abs/2512.19311
[Ma et al. 2025]: https://arxiv.org/abs/2511.19365
[Zheng et al. 2025]: https://arxiv.org/abs/2503.01103
[Zheng et al. 2025b]: https://arxiv.org/abs/2509.16117
[Kim et al. 2023]: https://arxiv.org/abs/2211.17091
[CAFM 2026]: https://arxiv.org/abs/2604.11521
[Li & He 2025]: https://arxiv.org/abs/2511.13720
[SD-πXL 2024]: https://arxiv.org/abs/2410.06236
