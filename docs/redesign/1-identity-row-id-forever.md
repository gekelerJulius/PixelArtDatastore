# 1. Identity: one row, one id, forever


The single most load-bearing change, and the one that deletes the most code.

Today `ingest.retire` moves a row from `images` to `rejects`, **destroying the
id**. Everything downstream is a workaround for that: `dupe_edges` and
`pair_verdicts` are keyed by *path* because there is no id to key by;
`emb_retired` exists as a whole separate 4.6 GB table because `embed.forget`
would otherwise destroy the only copy of a reject classifier's positive class;
`ingest.restore` re-adds under a new id and lost 12,930 edges doing it
(§ 14ca); and retire hand-deletes from seven tables because no foreign key
cascade exists.

    state  IN ('live', 'rejected', 'unusable')

Retire becomes `UPDATE images SET state='rejected', reason=..., retired_at=...`.
Restore is the same statement backwards. Nothing moves, nothing is deleted, no
id is ever reused. `rejects` and `emb_retired` both disappear as tables —
9.6 GB of the store is structural duplication caused by one missing column.

This makes CLAUDE.md's **"never delete an image or a row"** structural rather
than a convention seventeen call sites have to remember. Every `WHERE` that
means "live images" becomes `WHERE state='live'`, carried by a partial index.

*Verification this is safe:* the rule to preserve is that a retired row keeps
everything needed to reverse it. It keeps strictly more here — today retire
deletes the stats, captions, align and text-embedding rows; under this design
it can keep them, and restore stops being a re-derivation.
