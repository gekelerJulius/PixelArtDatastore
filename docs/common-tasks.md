# Common tasks

The commands used day to day, grouped by job. Each command's `--help` has its options.

```bash
# the pipeline, detached, with memory ceilings
./run-all.sh && ./status.py         # per-stage rate and ETA
./status.py 60                      # ...sampled over a minute
./stop-all.sh

# the review UI, detached - re-run after editing a browse*.py
./restart-browse.sh                 # --host 0.0.0.0 by default, for a phone
                                    # (app.css and pad/static/*.js need only a reload)

# daily snapshot at 04:30 (pad-backup.timer): last 3 days + ~1 and ~2 weeks old; one on demand
./backup-db.sh                      # pg_dump -Fc to the external disk

# nightly at 05:30 (pad-evals.timer, logs/pad-evals.log): DRIFT marks a head that moved
python -m pad evals                 # --dry measures without storing

# ingest, review, curate
python -m pad ingest ~/some/sprites --source local
python -m pad notpix --top 40       # then label, don't reject: /label?q=notpix
python -m pad reject-like           # then walk it: /label?q=rejectlike

# duplicates: re-score on today's vectors, then re-propose the edges
python -m pad dupes --veto
python -m pad restore --reason 'duplicate of %' --relation-not copy

# after a detector change: re-clean what it answers differently, and move the
# captions written from pixels that are gone somewhere reversible
python -m pad clean --redo --where "NOT was_lossy AND width/native_w > pixel_scale"
python -m pad retire-captions --ids changed_ids.txt --apply

# search, once things are embedded: live images ranked against the phrase
# through pixel_nouns' text tower - the same search as /images' box
python -m pad search "a knight holding a shield"

# measure a model instead of guessing
python -m pad bench embed siglip2,dinov3 --set ~/Projects/TheKnownWorld/assets
python -m pad bench caption florence2,qwen3-vl --set opus   # hand-labelled subjects
python -m pad bench caption merged,qwen3-vl --set corpus --judge   # the comparison table: judged subject, floor, paired CI (needs the card)
probes/capgate.py qwen3-vl <challenger> -n 500              # paired, split at 32px
```
