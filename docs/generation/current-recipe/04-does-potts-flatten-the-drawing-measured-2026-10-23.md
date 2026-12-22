# Does Potts flatten the drawing? (measured 2026-10-23)

previous: [What is still wrong, where it sits, and the likely
fix](03-what-is-still-wrong-where-it-sits-and-the-likely-f.md) · part of [The current recipe: data, model, loss,
sampler, and what is still wrong (2026-10-23)](../current-recipe.md) · next: [Why not train from scratch, or a bigger
LoRA?](05-why-not-train-from-scratch-or-a-bigger-lora.md)

No, but it erases dithering. The same 128 deploy samples (W, 25 steps, chroma x0.8 on both rows),
scored with and without it (`scratchpad/score_nopotts.sh`):

| | SigLIP | pixel | named | dither | soft | edge | isolated | hf | recall |
|---|---|---|---|---|---|---|---|---|---|
| no Potts | 0.844 | 0.567 | 0.875 | 0.0131 | 0.41 | 0.164 | 0.107 | 0.118 | 0.707 |
| Potts (deploy) | **0.813** | 0.579 | **0.777** | 0.0016 | ~0.10 | 0.224 | 0.064 | 0.125 | 0.701 |
| reals | | | | 0.0052 | 0.10 | 0.194 | 0.038 | 0.151 | 0.833 |

Edge density and high frequency both rise under Potts: merging near-duplicate shades turns soft
steps into real edges. SigLIP and the named stats improve clearly, and the pixel critic and recall
do not move. What Potts does flatten is the checker: a 2 x 2 checker pixel disagrees with all four
neighbours, so it pays the "differ at all" cost on every pixel. The raw sample has 2.5x the reals'
dither pattern, much of it noise, and Potts leaves 0.3x. TODO 169 had measured the fix, a Potts that
holds the drawing's checkers on prompts that ask for dither (requested dither tripled with every
critic unmoved), and the deploy preset never took it. On the same deploy samples it again moves no
critic (pixel 0.580, SigLIP 0.816, named 0.773, recall 0.701) and lifts dither's rank agreement with
the matched real from +0.47 to +0.55, but the share only goes 0.0016 -> 0.0018: at CFG 3 the model
draws few checkers for it to hold. So the post-process is not the dither problem; the drawing is.
TODO 169's CFG 2 drew the reals' requested dither raw. The hold is `DITHER_HOLD=1` in the sampler,
opt-in until the queued benches that pair against today's deploy are read, and the default after.
