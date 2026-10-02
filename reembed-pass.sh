#!/usr/bin/env bash
# Entry 22: one encoder for `emb_image`, then the scores that read it.
#
# Nothing is deleted. `pad embed --redo` overwrites each vector in place via
# UPDATE, so every row holds a valid vector at every moment of the 3.8h pass
# and `dupes`, `notpix`, `align`, `neighbours` and `pad search` are never
# blind - which a `DELETE FROM emb_image` would have cost for the whole run
# (docs/measured/embedder.md § 14l, § 14v).
#
# The pipeline restart is `;` and not `&&` on purpose: leaving the card idle is
# the one real mistake here, so it comes back up whether or not the pass
# finished. `align --redo` is `&&` because rescoring against a half-rebuilt
# table is worse than not rescoring at all.
#
# Resuming: the embed pass prints "resume: --redo <id>" every 512 images, and
# `id` order plus a commit per batch makes that exact. Start again with
#   .venv/bin/python -m pad embed siglip2 --redo <that id>
set -u
cd "$(dirname "$0")"
systemctl --user stop pad-pipeline.scope || true
.venv/bin/python -m pad embed siglip2 --redo \
  && .venv/bin/python -m pad align --redo
./run-all.sh
