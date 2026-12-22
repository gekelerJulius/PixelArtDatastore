# Part 3: the deep run on the home card (handoff, 2026-12-21)

This part is for the agent on the home box (RTX 4070) that starts part 2's deep run, and for the owner. The cloud
session wrote it and cannot reach the home box. It reads the run's evals from Hugging Face, which the run mirrors to.
Every command runs from the repo root.

## What the owner does first

1. **Check out this branch.** `git status` must be clean first; commit or stash anything local. Then
   `git fetch origin claude/gallant-galileo-is4bu9 && git switch claude/gallant-galileo-is4bu9`. The branch is about
   800 commits past `master`, and `pyproject.toml` changed, so run `uv sync` after the switch.
2. **Log in to Hugging Face:** `.venv/bin/hf auth login`. Use a token with write access: `pad-data` and `pad-runs`
   are private, and the sync uploads to `pad-runs`. The token stays on the home box.
3. **Hand over.** Start Claude Code in the repo and tell it to follow this file, or run the steps below yourself.

## What the agent does

1. **Check the box.** Check that the store is up (`./status.py`), that `nvidia-smi` shows the card, and that
   `scratchpad/v3` is there. Also check that no `pad-job-*` scope is running
   (`systemctl --user list-units 'pad-job-*'`).
2. **Fetch, check only first.** Run `.venv/bin/python colab/home_fetch.py --check-only`. It hashes data v3 against
   `pad-data`'s manifest and names each file that differs. The training data must be HF's: run4 and the held split
   were made on it. A file that differs is fetched and the home copy is moved to `<name>.home-<date>`. If more than
   the small files differ, the home copy of v3 is another build. Tell the owner before fetching gigabytes.
3. **Read the store's captions** (below), then decide which store models, if any, go into `STORE_CAPS`.
4. **Start it:** `STORE_CAPS=<models> colab/home_deep.sh 12`, or `colab/home_deep.sh 12` for HF's captions alone.
   The script:
   - fetches and checks the data and run4's `last.pt`;
   - writes `scratchpad/v3/caps.npz`;
   - grows the 24-block net on CPU and checks that it is at step 227074;
   - queues `words_deep_a`, `words_deep_b` and `words_deep_sync` on `pad/gen/jobs.py`, and starts its runner.

   The queue stops `pad-pipeline.scope` for the card jobs and restarts it after them. Part 2 gives each job and the
   gate.
5. **Watch.** Follow `scratchpad/jobs/events.log` and `scratchpad/one3_words_deep/run/probe.jsonl`.
   - The gate reads a's last held probe at 2 train-h. It must be below 2.315, or b is skipped and the pipeline
     comes back.
   - Report every eval line, which lands about every 120 train-min.
   - If a job fails, read its log (`logs/pad-job-<name>.log`). A compile refusal falls back to eager by itself.
     Resume with `.venv/bin/python -m pad.gen.jobs retry <name>`.

## The store's captions

The Kaggle captioner reached 804,110 rows: the bench, 753k windows and part of the whole images. The order left the
whole images for the store's text once this box was up (owner 2026-12-18). The store captions each image, so its
text describes a whole row's own pixels, but not a window's. Only whole rows can take it.

`PYTHONPATH=. .venv/bin/python probes/palette/v3_store_caps.py stats` reads the following for each model in the
`captions` table:
- how many uncaptioned whole rows it would fill;
- its R@1 on up to 2,000 rows that also have a Kaggle caption, measured by SigLIP2 text against the row's stored image
  vector, next to the Kaggle caption's R@1 on the same rows;
- the paired own-image cosine, with a bootstrap 95% CI;
- caption length, and examples side by side.

**Which store models to add.** Add a model when all three hold:
- it fills a real share of the uncaptioned whole rows (at least 10%);
- its R@1 is within 0.05 of the Kaggle caption's on the same rows (the bake-off's CI width);
- its captions describe the picture, as the examples show.

Without a caption a row trains on its tags alone (`Data.words_pool`). The `dataset` model holds the source's own
text, which is usually not a description, so leave it out. Several models go in priority order, for example
`STORE_CAPS=qwen3-vl,florence2`.

**Held rows keep their inputs.** `merge` adds store text to training rows only, so held CE, the gate and every eval
read the same inputs as run4's end. The new rows are listed in `scratchpad/v3/caps_store_rows.npy`. With store
captions in, the gate reads depth and the extra captions together. Part 2 found data not binding (each captioned row
drawn under once per 12 train-h), so most of any gain should be the depth. A clean depth read is
`colab/home_deep.sh 12`.

## When it ends

- Run the part 2 yardstick on the end: follow top5 and the ladder's L0 against run4's end, `cap_dino_fd32` no more
  than 1.0 worse, and the hole fills at 8 and 16 px (`probes/palette/one3_holes.py`).
- Write the result into part 2, and any general lesson into `docs/generation/learnings.md`.
- Check that the queue has brought `pad-pipeline.scope` back up.
