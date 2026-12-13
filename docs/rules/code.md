# Code, comments, docs and the backlog

Read before adding a dependency, a command, a browse view, a doc or a TODO entry. The short form is in
[CLAUDE.md](../../CLAUDE.md).

**Prefer a well-used, documented dependency over our own code.** Writing it
ourselves needs a reason stated in a comment: a measured problem with the
library, or a dependency far out of proportion to a few lines. `scipy`,
`imagehash`, `pgvector`, `transformers` and `Pillow` already carry the load.

**Comments record why, not what.** They name the bug, the measurement, or the
rejected alternative ("0.71s decode + 1.66s preprocess against 1.07s on the
GPU"). A comment that restates the code is worse than none. When you change
behaviour a comment justifies, update the comment in the same edit.

**Keep [TODO.md](../../TODO.md) current, best entry first.** It is the ranking; each
entry is its own file under `todo/`, and a finished one moves to `todo/done/`
with its number. Finish something and delete its line; learn something that
changes an entry's worth and move it; rule something out and record the
measurement in `docs/measured/README.md`. "Best" is expected value **per hour
of work**: a change that lifts every stage outranks one stage's polish, and a
half-hour fix outranks days of card. Every entry opens with **Status quo**,
**Improvement** (with its yardstick), **Code ready** and **Time**; an entry
with no yardstick is not ready.

* `pad/cli.py`: one `cmd_<name>(db, args)` and one `add_<name>(parser)` per
  command, wired in `COMMANDS`. Commands do presentation; the work lives in
  the module they import.

* **The Iris generator is `pad/gen/`, and [its README](../../pad/gen/README.md) is
  the map.** Four run paths (`pad gen-train`, `gen-draw`, `gen-reward`,
  `gen-eam`); a TOML recipe is the whole configuration, checked on load and on
  resume, and nothing reads an env var (duo6 trained for hours on another
  launcher's knobs). `probes/iris_*.py` chose its pieces; they are not a second
  trainer. The lead line since 2026-11-10 is the palette-index chain in
  [`probes/palette/`](../../probes/palette/README.md).

* **`browse.py` is the server; the views are `browse_util` -> `browse_views`
  -> `browse_review` -> `browse_dash` -> `browse_label`, in dependency
  order.** `browse.py` re-exports them, but a `monkeypatch.setattr` names the
  owning module, because a function resolves helpers in its own globals.
* `browse*.py` render HTML and hold no stylesheet or script. `pad/static/`
  holds Pico.css, our `app.css`, and `label.js` / `pair.js` / `cut.js` /
  `dupe.js` / `ab.js`; `browse.static()` serves exactly those seven. Colours
  go through `app.css`'s tokens. **One theme, dark**, pinned by `head()`
  before paint (Pico's light palette leaked under our tokens on a light OS);
  the light half is deleted, not disabled.
* **Nothing in the browse modules is reachable only by typing a url.** Every
  query parameter a view branches on gets a control or a link that sets it
  (`?st=` and `?fam=` had neither). `tests/test_browse_reachable.py` checks it
  offline; a new parameter means a new `sel()`, `check()` or `scoped()`.
* **A sub-deck's place in the default `/label` deck is its number in
  `browse_label.QUEUE`, and nothing else.** Highest with cards left is served;
  0 is off. Do not add a second rule; the comment there says what three cost.
* **Run `./restart-browse.sh` after changing a `browse*.py`**, or the browser
  re-serves the old view. `app.css` and the scripts are read per request.
* **One document is one topic, and a long one is a directory.**
  `docs/measured/` is the topic map, each topic's section list, and one file
  per measurement at `<topic>/<id>-<slug>.md`; `pipeline.md`, `redesign.md`,
  `generation.md` and `model-research.md` have the same shape. Citations name
  the parent and section (`docs/measured/embedder.md § 14ee`), so the parent
  lists every id it owns. Size matters most for the files nearly every agent
  reads. `CLAUDE.md` stays near 75 lines, `README.md` near 100, and
  `docs/generation/learnings.md` holds rules only. A running log is split into
  parts of a few hundred lines each, so a reader opens only the part it needs.
* **A probe whose number is quoted lives in `probes/`; everything else is
  `scratchpad/`, which is untracked.** Cited scripts are evidence, and one
  `rm -rf` from gone is how `scratchpad/pick2.py` was lost. `docs/` is prose.
* Imports of torch/transformers/scipy stay inside the function that needs
  them: `pad stats` must not pay 4 s for torch.
