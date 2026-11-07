# pad.gen: the pixel-art generator

A rank-64 LoRA on Iris (3B text-to-image DiT), trained on the flow loss while its own deploy draws are pulled toward
the reals by live critics (DUO). Here is the trainer and the sampler; `probes/` keeps the measurements that chose
each piece (TODO 180, `docs/generation.md`).

## Run paths

There are two, and both are CLI commands. A recipe is the whole configuration.

```bash
./gpu-job.sh gen-train .venv/bin/python -m pad gen-train pad/gen/recipes/duo6.toml --out DIR --hours 33
.venv/bin/python -m pad gen-draw pad/gen/recipes/deploy.toml --lora DIR/last.pt --prompts P.json --out ARM_DIR
```

* `--set train.captions='"parts"'` overrides one key; the value is TOML, so a string keeps its quotes.
* A TOML recipe loads into frozen dataclasses with no defaults (`config.py`). A missing, misspelt or retired key
  stops the run before it touches the card.
* No setting is read from the environment. duo6 silently trained without duo5's recipe for hours, because its
  ~90 env knobs came from another launcher's shell. That is why this package exists.
* Every checkpoint stores its recipe. A resume under a different recipe stops and lists the keys that differ.
* `scratchpad/duo7.sh` is the hourly two-arm chain on these two commands.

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
| `distill.py` | guidance distillation: the caption velocity learns the teacher's guided one (`train.distill`) |
| `palhead_train.py` | the palette head's own update |
| `evaluate.py` | the held-out score `best.pt` is kept on |
| `checkpoint.py` | what a run writes, and the resume rule |
| `train.py` | the step loop, which only calls the files above |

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
