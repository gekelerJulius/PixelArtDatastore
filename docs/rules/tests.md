# Tests

Read before running or adding tests. The short form is in [CLAUDE.md](../../CLAUDE.md).

`env -u PYTHONPATH .venv/bin/python -m pytest`. The `env -u` matters:
`/opt/ros/jazzy` on `PYTHONPATH` auto-loads a pytest plugin that dies on
`No module named 'lark'`, which looks like the repo is broken and is not.

Tests live only in `tests/`. **A bare `pytest` is the offline suite, about
50 s; run all of it before claiming a change works**, and say what passed and
what was already failing. Do not adjust a stale test to pass; assert the
defence that exists. `conftest.py` caps thread pools (it was 535 s) and hides
the card, so a slow test is a fitting model before it is anything else.

**While editing, a file's tests are named after it**: `pad/<m>.py` is
`tests/test_<m>*.py`, and a new test file takes its module's name as prefix. A module without its own file is
tested where it is used (`aa` and `dither` in `test_pixels`, `caption` in
`test_attrs_order`, `viscache` in `test_visreg`). An edit to `pg`, `db`,
`util`, `ingest` or `features` is the whole suite.

**Only what is in use is tested** (owner 2026-12-13, the suite at 291 s): the store, ingest and browse code, and
the generator code one3 loads (one3, one, harness, judges, config, captions, caption_match, style, colour, evaluate,
jobs). The `test_probe_*` files (one-off research scripts, written up) and the tests of retired generators (edgecol,
eam, reward, dg, critics, solver, prior, palette, finish, excess, scene) were cut; git history has them. A test draw
takes as few steps as it can (`asteps=2`): the draws were most of one3's time.

Anything taking the `db` or `rows` fixture is auto-marked `store`, needs the
live corpus and is deselected by default: `pytest -m store` takes about 7
minutes, for after a schema change or a `browse*.py` edit. The offline suite
stays offline: a test that needs a device goes through `PAD_DEVICE`, since two
tests that grabbed the GPU died whenever a caption job was up. Prefer a test
that builds its own images.
