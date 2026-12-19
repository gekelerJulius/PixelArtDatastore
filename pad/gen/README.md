# pad.gen: the pixel-art generator

The Iris line: a rank-64 LoRA on Iris (3B text-to-image DiT), trained on the flow loss while its own deploy draws are
pulled toward the reals by live critics (DUO), or tilted by a frozen reward (EAM). Here is the trainer and the sampler;
`probes/` keeps the measurements that chose each piece (TODO 180, 186, `docs/generation.md`). This line hit the wall
on 2026-11-09 ([the-wall](../../docs/generation/the-wall.md)). The lead line since then is the native palette-index
model in [probes/palette/](../../probes/palette/README.md). What generator work has learned, and must not re-learn, is
[docs/generation/learnings.md](../../docs/generation/learnings.md): read it before planning a run.

## Run paths

Each one is a CLI command, and a recipe is the whole configuration.

```bash
./gpu-job.sh gen-train .venv/bin/python -m pad gen-train pad/gen/recipes/duo6.toml --out DIR --hours 33
.venv/bin/python -m pad gen-draw pad/gen/recipes/deploy.toml --lora DIR/last.pt --prompts P.json --out ARM_DIR
.venv/bin/python -m pad gen-reward prompts|feats|fit ...       # EAM's frozen reward, one resumable step at a time
./gpu-job.sh eam .venv/bin/python -m pad gen-eam pad/gen/recipes/eam.toml --out DIR --hours 4
python -m pad.gen.edgecol.train pad/gen/recipes/edgecol_b.toml --out DIR             # region B (edge-then-colour)
python -m pad.gen.edgecol.train pad/gen/recipes/edgecol_a.toml --out DIR --b B.pt    # stage A, judged through B
python -m pad.gen.scene.train pad/gen/recipes/scene_prior.toml --out DIR          # palette + plan from the caption
python -m pad.gen.edgecol.grpo pad/gen/recipes/edgecol_grpo.toml --out DIR [--hours 5]  # I14, A on its own draws
python -m pad.gen.edgecol.eval A.pt|real B.pt [--seeds 0,100] [--set ...]   # one eval -> content-addressed dir + metrics.json
python -m pad.gen.one pad/gen/recipes/one_g1.toml --out DIR [--hours 6]   # the one model (part 36, todo/219)
python -m pad.gen.jobs add|ls|run|hold|release|wait ...    # the one queue every card job goes through
```

* `--set train.captions='"parts"'` overrides one key; the value is TOML, so a string keeps its quotes.
* A TOML recipe loads into frozen dataclasses with no defaults (`config.py`). A missing, misspelt or retired key
  stops the run before it touches the card.
* No setting is read from the environment. duo6 silently trained without duo5's recipe for hours, because its
  ~90 env knobs came from another launcher's shell. That is why this package exists.
* Every checkpoint stores its recipe. A resume under a different recipe stops and lists the keys that differ.
* `scratchpad/duo7.sh` is the hourly two-arm chain on `gen-train` and `gen-draw`.

## One file, one job

| file | owns |
|---|---|
| `config.py` | Sampler / Draw / Train dataclasses, TOML loading, `--set`, diff |
| `recipes/*.toml` | the recipes; a comment beside a value says what measured it |
| `iris.py` | the base model, its text encoder, the adapter, the one forward |
| `colour.py` | Oklab, k-means, Lloyd, nearest colour, Potts |
| `palette.py` | the palette head network, the fitted palette, the prompt's colour budget, picking |
| `solver.py` | the projected FlowDPM sampler; `rollout` is the one draw loop (train and deploy) |
| `finish.py` | what happens to a draw after the sampler (Potts, chroma, twins, dither hold) |
| `draw.py` | a prompt set -> `samples.npz` for `probes/bench.py` |
| `data.py` | the training rows (store query + decode cache) |
| `style.py` | the measured style line appended to every caption |
| `caption_match.py`, `captions.py` | what each training visit is conditioned on |
| `siglip.py` | frozen SigLIP2 towers |
| `critics.py` | the critic networks and their accuracy controller |
| `critic_step.py` | the critics' update after each generator step |
| `reals.py` | training rows as the critics see them |
| `rollout.py` | the training fake: a deploy draw with gradient |
| `excess.py`, `pull.py` | the generator's extra terms and how they weigh into one gradient |
| `dpo.py` | online preference tuning on the critics' verdicts, in place of the pull (`train.dpo`) |
| `dg.py` | discriminator guidance on the deploy sampler (`draw.dg`; todo/185, closed) |
| `reward.py`, `eam.py`, `eam_train.py` | EAM: the frozen-feature reward, the tilt target, and its trainer (todo/186) |
| `distill.py` | guidance distillation: the caption velocity learns the teacher's guided one (`train.distill`) |
| `palhead_train.py` | the palette head's own update |
| `evaluate.py` | every eval the runs share: a flow LoRA's held-out score and `pull`, the band split, drawn images' pixel stats against the reals, variety, prompt following, palette metrics |
| `checkpoint.py` | what a run writes, and the resume rule |
| `train.py` | the step loop, which only calls the files above |
| `harness.py` | a run's clock, 30-min `last.pt`, save-before-eval, `best.pt`, stall rule, stop file, recipe check |
| `jobs.py` | the card and CPU queue: priorities, preemption via the harness stop file, events log |
| `judges.py` | every critic and statistic a draw is judged on (DINO / CLIP FD, struct, colour, pixel AUC) |
| `tokens.py` | palette-index maps: windows, tokens, their compression |
| `edgecol/nets.py` | the palette-index line's stage A (links) and region B (colours), and their losses |
| `edgecol/draw.py` | A's link draw and B's region draw, with their typed draw specs |
| `one.py` | the one model's G1: 64 px windows of s64b, palette and plan given (todo/219) |
| `one3.py` | the one model on data v3: whole images <= 128 px, exact R, G, B palette, CLEAR pixels (part 37) |
| `edgecol/data.py` | the scene maps, the held split, training windows and their DINOv3 plans |
| `edgecol/eval.py` | the one eval of an A + B pair (or B on real links) |
| `edgecol/train.py` | A's and B's trainer on the harness |
| `edgecol/grpo.py` | GRPO on A's own draws, a refitted critic as the reward (I14, recipe `edgecol_grpo.toml`) |
| `scene/nets.py`, `scene/train.py` | the scene prior (a window's palette and plan from caption + geo) and its trainer |

## Keeping it this way

* **A new knob is a dataclass field and a recipe line, both in the same edit.** Write the measurement that justifies
  the value beside it in the recipe. Never read `os.environ`.
* **A knob that every recipe sets to its off value is deleted, together with its branch.** An arm that lost has its
  result in `docs/measured/`, not as a flag nobody sets.
* **Training and deploy share one code path.** The trainer's fake is `solver.rollout` + `finish`, the same as
  `draw.py`'s. When the two were separate code, the critics judged images deploy never drew.
* **The RNG order of a step is part of the contract.** Read `train.py`'s docstring before you move a draw: a resume,
  and the equivalence probe (`probes/gen_equivalence.py`), replay it exactly.
* **A file over ~200 lines has two jobs.** Split it along the table above, and add the new row.
* **Tests:** `pytest tests/test_gen_*.py` runs on the CPU in a few seconds. A module's tests are
  `tests/test_gen_<module>.py`. The GPU-only modules are covered by the equivalence probe instead.
* **What breaks equivalence:** a change to what a stored LoRA sees, or to the RNG order. It needs a bench row
  (`probes/bench.py --diff`) before it lands.
