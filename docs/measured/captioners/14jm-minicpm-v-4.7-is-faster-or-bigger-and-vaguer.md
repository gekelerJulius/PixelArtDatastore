# § 14jm. MiniCPM-V 4.7 names the subject worse than the 4B at both sizes: the 1B Q8 is 1.48x the rate (527 img/min) and -0.061 [-0.101, -0.020] judged, the 35B-A3B Q4_K_M is 41 img/min with CPU-offloaded experts and -0.042 [-0.083, -0.004]; opus's lexical subj@12 read both as ties or wins because their subjects are generic; as video the 1B ties its own montage reading of a GIF and writes no usable motion (2026-10-19)

The model was a Hugging Face trending pick, read as a slot 4 challenger and as
a way into GIFs through its native video input (`openbmb/MiniCPM-V-4.7-1B`,
`-35B-A3B`). Both are Apache-2.0, with a SigLIP2 tower and a Qwen3.5 / Qwen3.6-MoE decoder.

## What ran

* **The 1B in transformers.** It ran in a sidecar `.venv-mcpv` (transformers
  5.20; the main venv is 5.17 and the model needs at least 5.18), through
  `caption.minicpm`. It ran at 16x and 4x visual compression (348 against
  1308 tokens for a 768px image) on `pad bench caption --set opus`, paired by
  `probes/capgate.py`.
* **The 1B and 35B as GGUF.** Both were served by `probes/serve-gguf.sh` from
  a llama.cpp built at f174553 (2026-10-19). MiniCPM-V 4.7 support landed on
  2026-10-10, after `llama.cpp-head`. The 1B ran with the production
  entry's flags (`-np 6 --kv-unified`, q8 KV). The 35B ran with
  `--n-cpu-moe 24 -c 8192`, because its 20.2 GB Q4_K_M only fits a 4070 with
  the experts of 24 of its layers on the CPU. Each model captioned § 14ja's
  corpus ruler (`probes/cheap_teacher.py gen`) and was judged by the 8B there.
  The pipeline was stopped.
* **GIFs as video.** `probes/gif_video.py` handed the 1B the same keyframes
  the montage is built from (`clean.keyframes`, sampled to 25), each frame
  through `caption.prepare`. It ran on opus's 96 GIF montages.

| model | img/min | card | peak VRAM | words | judged subject, corpus | against the 8B | opus subj@12 against stored qwen3-vl (lexical) |
|---|---|---|---|---|---|---|---|
| Qwen3-VL-4B Q8 (`qwen3-vl`, § 14ja) | 357.4 | 89%, 177 W | 7.1 GB | 23 | 0.775 [0.738, 0.810] | +0.004 [-0.031, +0.041] | (0.463) |
| Qwen3-VL-2B Q8 (§ 14ja) | 483.3 | 84%, 157 W | 4.5 GB | 32 | 0.702 [0.661, 0.740] | -0.070 [-0.110, -0.029] | |
| **MiniCPM-V 4.7 1B Q8** | **527.2** | 77%, 115 W | 2.9 GB | 21 | 0.711 [0.671, 0.749] | **-0.061 [-0.101, -0.020]** | -0.003 [-0.048, +0.043] |
| **MiniCPM-V 4.7 35B-A3B Q4_K_M** | **41.4** | 50%, 60 W | 11.6 GB | 35 | 0.729 [0.690, 0.766] | **-0.042 [-0.083, -0.004]** | +0.057 [+0.011, +0.102] |
| 1B, transformers, 16x, serial | 73.6 | 34%, 75 W | 10.9 GB | | | | +0.006 [-0.043, +0.054] |
| 1B, transformers, 4x, serial | 94.0 | 45%, 92 W | 4.4 GB | | | | +0.011 [-0.037, +0.060] |

Against stored qwen3-vl the judged differences are -0.066 [-0.109, -0.026]
for the 1B and -0.048 [-0.088, -0.009] for the 35B. Opus's minimum
detectable difference is ±0.044-0.050.

* **Both sizes lose on the judged ruler.** The 1B is the Qwen3-VL-2B's shape
  again. It is 1.48x the 4B's rate, a little faster than the 2B, for about
  the same loss.
* **The 35B is worse than the 4B and a ninth of its rate.** The card sits at
  50% because the routed experts run on the CPU. At 41 img/min the live
  corpus is about 99 days, before any question of whether it is better.
* **Opus's lexical score was blind to the failure.** On the same corpus rows
  the 1B's lexical hit is the highest of any arm (0.810 against the 4B's
  0.790), while the judge puts it 0.06 below. Of the 81 rows the judge
  rejected for the 1B and passed for the 4B, 43 were lexical hits. Read by
  hand, they are subjects named at a level too general to be the answer: "a
  pixelated character in a room" for a boss room, "running figure" for a
  ninja mid-kick, "character portrait" for a girl in a beret, and "Pixel
  amorphus" for a mushroom. A generic noun such as "character" sits in many
  truth lists. The 1B also echoes the prompt now and then ("One short noun
  phrase: Flash the sword"). A few rejections are the judge's own errors
  ("Staircase with Mario"), but not enough to move the result. **So the
  +0.057 the 35B shows on opus is the lexical metric rewarding the generic
  word, and this is a case for reading the judged ruler before quoting
  subj@12.**
* **GIFs as video add nothing that can be measured, and the motion text is
  not usable.** At 50 GIF/min serial (1,317 frames), the judged subject is
  0.344 for both video and stored qwen3-vl. That is +0.000 [-0.094, +0.094]
  at n=96, a set too small to see anything under ±0.09. Against its own
  montage reading the video arm is +0.052 (judged, inside the same width).
  Its motion sentences are boilerplate: "the character's form shifts subtly
  across the frames" is the modal answer. Where qwen3-vl names the action on
  the montage ("lunges forward, then recoils"), the video arm names none. The
  montage stays.

## Packaging notes, in case a later MiniCPM is tried

* **transformers.** `downsample_mode` has to reach both `apply_chat_template`
  and `generate`, or the processor builds 16x tokens and the model expects
  4x. `enable_thinking=False` is a template kwarg.
* **Video input.** A list of PIL frames needs `do_sample_frames=False`,
  because the processor otherwise demands `VideoMetadata` with fps and
  duration.
* **`_hf_chat` ignored a row's own prompt.** It used the bare PROMPT and
  never read `im.info["prompt"]`, so GIF and sheet rows benched through it
  (the eagle and joycaption arms) were not asked the stage's question.
  `caption.minicpm` does not reuse it for that reason.
* **llama.cpp.** PR #30510 ("fix MiniCPM-V 4.7 marker positions in image
  prompts") was still open at f174553. The GGUF arms may read the image
  slightly worse than the model can. The transformers 1B landed at the same
  opus score as the GGUF 1B, which bounds the effect on that ruler and not on
  the judged one.
* **What a rerun needs.** The weights were deleted after this pass:
  both GGUFs under `~/llm/models/`, and with them the Qwen3-VL-2B that
  § 14ja had already rejected. The llama.cpp build that reads 4.7 is kept at
  `~/rand/llama.cpp-mcpv` (f174553), and `.venv-mcpv` is kept too. Re-download
  from `openbmb/MiniCPM-V-4.7-{1B,35B-A3B}-gguf` once #30510 lands.
