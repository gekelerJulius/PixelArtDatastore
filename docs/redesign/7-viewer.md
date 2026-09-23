# 7. The viewer


Every corpus-wide aggregate becomes a materialized view refreshed hourly — the
owner's choice of approximate and up to an hour stale is
what makes this a three-line answer instead of the counter tables entry 72
was weighing:

    CREATE MATERIALIZED VIEW dash_sources AS SELECT source, count(*) ... ;
    REFRESH MATERIALIZED VIEW CONCURRENTLY dash_sources;   -- hourly, no lock

`srcs_list`, `reject_kinds`, `totals`, `timeline`, `palette_top`, `dash_rows`,
`label_rows`, `scoring` all become selects over a view with a handful of rows.

**What the port got wrong here, found 2026-09-19.** "A pipeline phase" was
never written: `pg.refresh_matviews` had no caller anywhere, so all four views
held whatever the `CREATE MATERIALIZED VIEW` populated them with on an empty
schema — nothing. The dashboard read 0 sources, 0 rejects and an empty facet
cloud for the whole window and none of it looked like an error. It is a
`run-all.sh` job now (`pad dashviews`, hourly), beside the scraper walks,
because "an hour has passed" is not a pending set and so cannot be a stage.
Three more views (`dash_tags`, `dash_meta`, `dash_palette`) took the clouds
the port had left as per-load scans: the cold page was **14.5s** against its 1s
gate and is **6.8s**. `pending_counts()` is live on purpose and was ~6s of
that; it runs its fifteen counts on fifteen connections now, so it costs the
slowest one rather than their sum and the page is **3.8s**. One connection
could not do it - psycopg runs one statement at a time on it - so the fan-out
is connections, and `pending_iter()` stays serial because `pad status` prints
each stage as its count lands. The 1s gate is still unmet and the floor is
`attrs`' own pending query, 2.08s, which every other count now finishes
waiting on.
The `lru_cache` decorators, `clear_caches()` and `?refresh=1` all disappear;
so does the rule that `./restart-browse.sh` costs 340s of recomputation.

`pending_counts()` is the exception and stays live — once pending sets are
partial indexes it is a handful of near-empty index lookups, and pipeline
progress is the one number that must not be an hour old.

Retires TODO 71 and 72 entirely.
