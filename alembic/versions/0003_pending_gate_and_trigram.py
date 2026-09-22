"""the four gated pending indexes carry the gate, and `?q=` gets trigrams

Two of entry 73's three misses (docs/measured/bookkeeping.md § 14dz).

* The partial index for a gated stage covered the stage's own predicate and
  nothing of `pg.GATE`, so the four gate columns were re-read off the heap for
  every candidate row - a filter whose cost grows as the backlog drains. The
  predicate now includes the gate, with its two literals frozen as
  `pg.GATE_CONF` / `pg.GATE_TIERS` and `tests/test_pg_gate.py` watching them.
* `?q=` is five unanchored `LIKE '%term%'`, which no btree can serve: 12.05s
  for `?q=knight`. pg_trgm's GIN is the index for an infix match.

CONCURRENTLY throughout, in an autocommit block, and **every** statement -
the first draft of this revision used a plain `DROP INDEX` for the four it was
replacing, which takes ACCESS EXCLUSIVE on `images`: it queued behind a running
`medium` pass and every reader and writer of the corpus then queued behind
*it*, for the twelve minutes before it was cancelled. Nothing was dropped and
nothing was lost, but that is the whole store stopped by a statement that looks
like bookkeeping.

The gated indexes are also built under a new name (`..._gated`) and the old
ones dropped after, so the four stages are never without an index and a failed
build leaves the previous one serving. Two consequences of CONCURRENTLY worth
knowing: it waits out every transaction open when it starts - `pad browse`
holds one idle for the life of the process, so restart it first - and a build
that fails leaves an INVALID index behind, which this revision's own
IF NOT EXISTS would then skip. Drop that one by name and re-run.

Revision ID: 0003
Revises: 0002
"""
from pad import pg

revision = "0003"
down_revision = "0002"
branch_labels = depends_on = None

GATED_IDX = [f"idx_pend_{s.replace('-', '_')}" for s in pg.GATED]


def _conc(stmt):
    return stmt.replace("CREATE INDEX", "CREATE INDEX CONCURRENTLY", 1)


def upgrade():
    from alembic import op
    with op.get_context().autocommit_block():
        op.execute(pg.TRIGRAM[0])                    # CREATE EXTENSION pg_trgm
        for stmt in [pg._pend_index(s, pg.PENDING[s]) for s in pg.GATED] + pg.TRIGRAM[1:]:
            op.execute(_conc(stmt))
        for name in GATED_IDX:                       # only now they are replaced
            op.execute(f"DROP INDEX CONCURRENTLY IF EXISTS {name}")


def downgrade():
    from alembic import op
    with op.get_context().autocommit_block():
        for stage in pg.GATED:
            op.execute(f"CREATE INDEX CONCURRENTLY IF NOT EXISTS"
                       f" idx_pend_{stage.replace('-', '_')} ON images (id)"
                       f" WHERE {pg.LIVE} AND {pg.PENDING[stage]}")
        for stmt in [pg._pend_index(s, pg.PENDING[s]) for s in pg.GATED] + pg.TRIGRAM[1:]:
            op.execute("DROP INDEX CONCURRENTLY IF EXISTS "
                       + stmt.split(" ON ")[0].split("EXISTS ")[1])
