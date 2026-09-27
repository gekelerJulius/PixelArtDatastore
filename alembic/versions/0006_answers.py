"""answers: the append-only log every human answer goes through (TODO entry 100)

A new table, so no lock on anything that exists. The backfill is in the same
revision because the table without it is a log that says every past answer was
never given: the re-ask draw would find nothing old enough, and the resolver
would write "no answer" back over 30k labels.

Every store keeps its row; this only copies them in, with their original `at`.
Two things are not a straight copy. `reject_suspect:again` was entry 47's way
of holding a second answer under a key that already had one, so it lands as a
re-ask of `v:reject_suspect` - a re-ask only where a first answer exists, since
the gate reads dealt retirements with no earlier look. And `human_medium` has
no timestamp of its own: every one of the 5,078 was written beside an
`is_pixel_art` or `:notpix` verdict (checked 2026-09-27), whose `at` it takes.

The stores are not re-resolved here: `pad reask --reconcile` does that, and
moves the images a resolved answer disagrees with, which is not a schema step.

Revision ID: 0006
Revises: 0005
"""
revision = "0006"
down_revision = "0005"
branch_labels = depends_on = None


def upgrade():
    from alembic import op
    from pad import pg
    pg.answers.create(op.get_bind())
    op.execute("""
        INSERT INTO answers (image_id, task, value, at, deck, reask)
        SELECT v.image_id,
               'v:' || CASE WHEN v.model LIKE 'reject_suspect:again%'
                            THEN replace(v.model, '\\:again', '') ELSE v.model END,
               v.ok::text, v.at,
               CASE WHEN v.model LIKE 'reject_suspect:again%' THEN 'again' END,
               v.model LIKE 'reject_suspect:again%' AND EXISTS (
                   SELECT 1 FROM verdicts f WHERE f.image_id = v.image_id
                    AND f.model = replace(v.model, '\\:again', '') AND f.at < v.at)
          FROM verdicts v""")
    op.execute("""
        INSERT INTO answers (image_id, task, value, at, deck)
        SELECT f.image_id, 'f:' || f.attr, f.value, f.at, d.value
          FROM image_facts f
          LEFT JOIN image_facts d ON d.image_id = f.image_id AND f.attr = 'pref'
               AND d.attr = 'pref_deck' AND d.source = 'deck'
         WHERE f.source = 'human'""")
    op.execute("""
        INSERT INTO answers (image_id, task, value, at)
        SELECT i.id, 'medium', i.human_medium,
               (SELECT max(v.at) FROM verdicts v WHERE v.image_id = i.id
                  AND (v.model = 'is_pixel_art' OR v.model LIKE '%\\:notpix'))
          FROM images i WHERE i.human_medium IS NOT NULL""")
    op.execute("""
        INSERT INTO answers (image_id, other_id, task, value, at)
        SELECT a_id, b_id, 'pair', kind, at FROM pair_verdicts""")


def downgrade():
    from alembic import op
    op.drop_table("answers")
