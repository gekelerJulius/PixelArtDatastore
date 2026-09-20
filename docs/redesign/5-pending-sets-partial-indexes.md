# 5. Pending sets: partial indexes


Every stage's pending set becomes a predicate with a partial index over
exactly it — what `idx_unclean` already proves works, and what entry 70's
marker columns were a manual simulation of:

    CREATE INDEX ON images (id) WHERE state='live' AND clean_path IS NULL;

For the anti-join stages the predicate moves onto the core as a `NOT NULL`
column the stage itself writes (`embedded_at`, `stats_at`, ...) — **not** as a
separate marker that can drift, but as the timestamp the stage writes anyway.
This is entry 70's design with its own objection answered: entry 70 worried
that a missed clearing site is a row that never pends again, and the answer is
that the column is written in the same statement as the output, so there is no
second site to miss.

Yardstick: every probe in § 14dw's table under **0.1s**, re-measured with
`probes/pending_plans.py` ported.
