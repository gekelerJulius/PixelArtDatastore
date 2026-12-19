"""The Postgres store: schema, engine, and the pending predicates over it.

docs/redesign.md is the argument for all of this; what follows is only its
shape. Three things it is worth knowing before reading:

* **An id is forever.** `state` replaces the `rejects` and `emb_retired`
  tables, which existed only because `ingest.retire` destroyed the id and every
  other table had to work around it. "Never delete an image or a row" stops
  being a convention seventeen call sites remember and becomes one column.
* **The core is narrow on purpose.** Everything wide (palette, meta,
  artist_text) is in `image_side`, read only by a detail page, because a filter
  over 6.6M rows wants the core to fit in `shared_buffers` and 828 B a row does
  not. See PENDING below for the other half of that bargain.
* **Every pending set is a predicate over the core alone**, so it can have a
  partial index. That is why `pix_conf`, `tier` and `has_meta` are columns here
  rather than reads of `image_facts` - the gate three GPU stages share was an
  anti-join over a side table per stage per call, 3.2-8.3s each (§ 14dw).
"""
import os

import sqlalchemy as sa
from pgvector.sqlalchemy import HALFVEC
from sqlalchemy.dialects.postgresql import JSONB

URL = os.environ.get("PAD_PG") or "postgresql+psycopg://juli@/pad"

DIM = 1152          # SigLIP2 so400m. emb_text is 1024; see `vectors` below.
STATES = ("live", "rejected", "unusable")

meta = sa.MetaData()


def _ts(name, **kw):
    return sa.Column(name, sa.DateTime(timezone=True), **kw)


images = sa.Table(
    "images", meta,
    sa.Column("id", sa.BigInteger, primary_key=True),
    sa.Column("path", sa.Text, nullable=False, unique=True),
    sa.Column("sha256", sa.Text, nullable=False),
    sa.Column("source", sa.Text),
    sa.Column("license", sa.Text),
    _ts("added_at", nullable=False),

    # Identity. A rejected row keeps everything - its stats, its captions, its
    # vector - so `restore` is this statement backwards rather than a
    # re-derivation that lost 12,930 edges last time (§ 14ca).
    sa.Column("state", sa.Text, nullable=False, server_default="live"),
    sa.Column("reason", sa.Text),
    _ts("retired_at"),

    # deterministic, from ingest
    sa.Column("width", sa.Integer, nullable=False),
    sa.Column("height", sa.Integer, nullable=False),
    sa.Column("pixel_scale", sa.Integer, nullable=False),
    sa.Column("n_colors", sa.Integer, nullable=False),
    sa.Column("has_alpha", sa.Boolean, nullable=False),
    sa.Column("alpha_ratio", sa.Float, nullable=False),
    sa.Column("format", sa.Text, nullable=False),
    sa.Column("bytes", sa.BigInteger, nullable=False),
    sa.Column("phash", sa.BigInteger, nullable=False),
    sa.Column("dhash", sa.BigInteger, nullable=False),
    # NOT NULL from birth: `frames` is no longer a stage, it is one getattr
    # inside the decode `features.extract` already pays (redesign § 8).
    sa.Column("n_frames", sa.Integer, nullable=False, server_default="1"),

    # from clean / split / sign
    sa.Column("clean_path", sa.Text),
    sa.Column("native_w", sa.Integer),
    sa.Column("native_h", sa.Integer),
    sa.Column("true_colors", sa.Integer),
    sa.Column("was_lossy", sa.Boolean),
    sa.Column("sheet", sa.Integer),
    sa.Column("pix_sha", sa.Text),
    sa.Column("shape_sha", sa.Text),

    # The captioners' gate, as three scalars instead of three EXISTS over
    # `image_probes`. They are facts too and `image_facts` keeps its copy - but
    # a predicate a partial index can answer has to live on the row it filters.
    sa.Column("human_medium", sa.Text),
    sa.Column("pix_conf", sa.Float),        # medium.PIX probability
    sa.Column("tier", sa.Text),             # suspects v38's tier; history, unwritten since 2026-10-09
    sa.Column("has_meta", sa.Boolean, nullable=False, server_default="false"),
    sa.Column("reject_p", sa.Float),        # reject.CUT reads it; the gate's P(bad)
    # bg.SCENE's P(scene), copied beside the fact: the LLM stages work scenes
    # first and an index key cannot reach into `image_facts`
    sa.Column("scene_p", sa.Float),

    # One timestamp per stage whose pending set was an anti-join. Written in
    # the same statement as the stage's output, so there is no second site to
    # miss - which was entry 70's objection to marker columns and is the whole
    # of the answer to it. Clearing one re-pends the row; that is `--redo`.
    _ts("measured_at"),      # the merged stats+pixels stage
    _ts("embedded_at"),
    _ts("arrival_at"),
    _ts("tier_at"),
    _ts("medium_at"),
    _ts("reject_at"),
    # Two captioners, two columns. ponytail: a third captioner is a column and
    # an Alembic revision; a `stage_state` side table would be the anti-join
    # this design exists to delete.
    _ts("cap_florence2_at"),
    _ts("cap_wd_at"),
    _ts("cap_qwen_at"),
    # `noun-tags`' stamp: the tags are rows of `image_tags`, so no score
    # column can stand in for it the way `scene_p` does
    _ts("nountag_at"),
    _ts("aligned_at"),
    _ts("text_at"),
    _ts("focus_at"),
    _ts("neigh_at"),
    _ts("attrs_at"),
    # `pad palette` (entry 58). The stamp, not an anti-join on `image_facts`:
    # three quarters of the gated corpus matches no published palette, and a
    # `NOT EXISTS` over the facts would re-scan those rows on every run,
    # forever. Written in the same commit as the tag.
    _ts("palette_at"),

    sa.CheckConstraint(f"state IN {STATES}", name="images_state"),
)

# The wide columns, off the hot path. One row per image, created with it.
image_side = sa.Table(
    "image_side", meta,
    sa.Column("image_id", sa.BigInteger, sa.ForeignKey("images.id", ondelete="CASCADE"),
              primary_key=True),
    sa.Column("palette", JSONB),
    sa.Column("true_palette", JSONB),
    # JSONB, so `meta->>'sheet_of'` is an operator with a GIN index behind it
    # rather than json_extract() and a hand-built expression index.
    sa.Column("meta", JSONB),
    sa.Column("artist_text", sa.Text),
)

# The measurement vector. One shape that was already right: twelve axes read
# together by the robust z-scores, so it stays wide and typed.
# `seam`/`tile_unit`/`bbox`/`fill` (entry 57, pad/geom.py) are the four facts a
# canvas has before a model reads it. Nullable with no default, so 0014 is a
# catalogue change: the pass that fills them is the pending predicate widening,
# which is the owner's attended step and not this schema change.
image_stats = sa.Table(
    "image_stats", meta,
    sa.Column("image_id", sa.BigInteger, sa.ForeignKey("images.id", ondelete="CASCADE"),
              primary_key=True),
    *(sa.Column(c, sa.Float) for c in (
        "brightness", "contrast", "luma_range", "sat_mean", "sat_std",
        "cast_rg", "cast_yb", "colorfulness", "hue_conc", "edge_density",
        "entropy", "dom_share", "noise", "emb_iso", "cap_iso", "notpix",
        "dither", "aa", "snow", "seam", "fill")),
    sa.Column("tile_unit", sa.Integer),
    sa.Column("bbox", JSONB),
)

# Categorical claims, from whoever made them. Tall because the facts really are
# (image, attr, source) triples: a human's answer and a probe's answer to the
# same question have to coexist and be scored against each other, which is
# exactly what a column cannot express. Absorbs `attributes`, `image_probes`,
# the ten paused facet columns. Tags are not here: see `image_tags`.
image_facts = sa.Table(
    "image_facts", meta,
    sa.Column("image_id", sa.BigInteger, sa.ForeignKey("images.id", ondelete="CASCADE"),
              primary_key=True),
    sa.Column("attr", sa.Text, primary_key=True),
    sa.Column("source", sa.Text, primary_key=True),   # 'human'|'probe:siglip2'|'attrs'|'wd-tagger'
    sa.Column("value", sa.Text, nullable=False),
    sa.Column("conf", sa.Float),
    _ts("at", nullable=False),
)

# A tag set is not a fact. A fact is one value per (image, attr, source) -
# `suspects:tier = 3` - and all 10.4M probe rows measure at exactly 1.00 rows
# per (image, attr, model). wd-tagger writes 19.1 tags per image, 14,216,670
# rows over 746,155 images, which is more than every other fact combined; in
# `image_facts` they collide on its primary key, carry an always-NULL `conf`,
# and force every single-valued write to DELETE before INSERT to avoid
# accumulating contradictory answers. Its own table keeps that upsert clean and
# gives /label's GROUP BY a narrow one to scan (2026-09-18; redesign.md § 3).
# The comma list in `captions` is the source and `ingest.sync_tags` the only
# writer: for three weeks nothing was, and the table stood at those 746k images
# while the list reached 3.93M (entry 131, § 14ih).
image_tags = sa.Table(
    "image_tags", meta,
    sa.Column("image_id", sa.BigInteger, sa.ForeignKey("images.id", ondelete="CASCADE"),
              primary_key=True),
    sa.Column("tag", sa.Text, primary_key=True),
    sa.Column("source", sa.Text, primary_key=True),
    _ts("at", nullable=False),
)

captions = sa.Table(
    "captions", meta,
    sa.Column("image_id", sa.BigInteger, sa.ForeignKey("images.id", ondelete="CASCADE"),
              primary_key=True),
    sa.Column("model", sa.Text, primary_key=True),
    sa.Column("text", sa.Text, nullable=False),
    _ts("created_at", nullable=False),
)

# Where `pad recaption --retire` parks the captions of a re-clean. Same shape
# as `captions`, and one INSERT ... SELECT brings a row back: "never delete"
# applies to a caption too, and this used to be an ATTACHed second sqlite file.
captions_retired = sa.Table(
    "captions_retired", meta,
    sa.Column("image_id", sa.BigInteger, primary_key=True),
    sa.Column("model", sa.Text, primary_key=True),
    sa.Column("text", sa.Text, nullable=False),
    _ts("created_at", nullable=False),
)

verdicts = sa.Table(
    "verdicts", meta,
    sa.Column("image_id", sa.BigInteger, sa.ForeignKey("images.id", ondelete="CASCADE"),
              primary_key=True),
    sa.Column("model", sa.Text, primary_key=True),
    sa.Column("ok", sa.Boolean, nullable=False),
    _ts("at", nullable=False),
)

align = sa.Table(
    "align", meta,
    sa.Column("image_id", sa.BigInteger, sa.ForeignKey("images.id", ondelete="CASCADE"),
              primary_key=True),
    sa.Column("source", sa.Text, primary_key=True),
    sa.Column("cos", sa.Float),
)

groups = sa.Table(
    "groups", meta,
    sa.Column("id", sa.BigInteger, primary_key=True),
    sa.Column("kind", sa.Text, nullable=False),   # animation|sheet|variant|copy
    sa.Column("rep", sa.BigInteger, sa.ForeignKey("images.id")),
)

# `group_id` and `variant_id` were two columns because an image can be a
# sheet's cell *and* a recolour of another cell at once. A membership table is
# that statement without the arbitrary limit of two, and takes sheet parentage
# (`meta.$.sheet_of` and its expression index are deleted) and animation
# sequences with it.
membership = sa.Table(
    "membership", meta,
    sa.Column("image_id", sa.BigInteger, sa.ForeignKey("images.id", ondelete="CASCADE"),
              primary_key=True),
    sa.Column("group_id", sa.BigInteger, sa.ForeignKey("groups.id", ondelete="CASCADE"),
              primary_key=True),
)

# "These two might be the same", by id now that ids survive retirement - which
# is what `path` was a workaround for. `dupes` (42M hash/cosine candidate
# pairs) merges in here with `origin` naming the method: two tables saying the
# same sentence is one table. A suspicion is still a pair and not a membership;
# nothing is retired on these (entry 16), the ORDER BY in `last()` is.
dupe_edges = sa.Table(
    "dupe_edges", meta,
    sa.Column("a_id", sa.BigInteger, sa.ForeignKey("images.id", ondelete="CASCADE"),
              primary_key=True),
    sa.Column("b_id", sa.BigInteger, sa.ForeignKey("images.id", ondelete="CASCADE"),
              primary_key=True),
    sa.Column("origin", sa.Text, primary_key=True),  # dedupe|apply|veto|sha256|phash|clip|text
    sa.Column("relation", sa.Text),
    # Two numbers, because they are two opinions. `score` is what the method
    # that proposed the pair thought of it (a hash similarity); `cos` is the
    # embedder's, written by `dupes.veto`, and `dupes.VETO` is a threshold on
    # that scale and no other. The ETL wrote `coalesce(cos, score)` into one
    # column, which read fine - both are in [0, 1] - and silently emptied
    # veto's pending set, because that set is "cos IS NULL" (revision 0002).
    sa.Column("score", sa.Float),
    sa.Column("cos", sa.Float),
    # `variants.audit`'s third number, on `relation = 'moved'` only: the share
    # of pixels that differ between the two files. A third column and not
    # `score`, for the reason above - it was the string `moved 0.017`, one
    # relation per thousandth (todo/done/135, revision 0022).
    sa.Column("dpix", sa.Float),
    _ts("at", nullable=False),
)

# Who made an image, resolved (TODO entry 109). The scraper's string stays in
# `image_side.meta` and is the *uploader*; claims that disagree with it (a
# title's credit, a proved repost) are `image_facts` rows; `author.resolve`
# folds both and the aliases below into this one row per image, so the six
# consumers that each spelled "same author" as their own SQL over meta read one
# indexed column. `raw` is the key before merging, which is what makes a merge
# an edit of `author_alias` and a re-run, never a rewrite. `kind` is 'person'
# or 'game': a spriters game groups a split and a sampling weight but has many
# artists, so nothing fits an author style on it. All states, because a copy
# family's earliest post is often the retired one.
image_author = sa.Table(
    "image_author", meta,
    sa.Column("image_id", sa.BigInteger, sa.ForeignKey("images.id", ondelete="CASCADE"),
              primary_key=True),
    sa.Column("author", sa.Text, nullable=False),
    sa.Column("raw", sa.Text, nullable=False),
    sa.Column("kind", sa.Text, nullable=False),     # person|game
    sa.Column("source", sa.Text, nullable=False),   # scrape|title|ocr|human
    sa.Index("idx_image_author", "author"),
)

# "These two keys are one author", as an edge with the method that proposed it
# - `dupe_edges` for names. A merge is a row here and nothing else.
author_alias = sa.Table(
    "author_alias", meta,
    sa.Column("a", sa.Text, primary_key=True),
    sa.Column("b", sa.Text, primary_key=True),
    sa.Column("origin", sa.Text, primary_key=True),  # handle+space|handle+copy|human|link
    sa.Column("score", sa.Float),
    _ts("at", nullable=False),
)

# Every answer a person gave, in order, and never overwritten (TODO entry 100).
# The stores above hold one answer per key - `verdicts` (image, model),
# `image_facts` (image, attr, source), `human_medium` one column - so a second
# look either overwrote the first or needed an attr of its own, which is what
# `reject_suspect:again` was. Those columns are now what this log *resolves*
# to (pad/answers.py), so no reader of them changed. `task` names the store row:
# `v:<model>`, `f:<attr>`, `medium`, or `pair` with `other_id` the second image.
answers = sa.Table(
    "answers", meta,
    sa.Column("id", sa.BigInteger, primary_key=True),
    sa.Column("image_id", sa.BigInteger, sa.ForeignKey("images.id"), nullable=False),
    sa.Column("other_id", sa.BigInteger, sa.ForeignKey("images.id")),
    sa.Column("task", sa.Text, nullable=False),
    sa.Column("value", sa.Text, nullable=False),
    _ts("at", nullable=False),
    sa.Column("deck", sa.Text),
    # drawn as a blind second look at an answer at least answers.AGE old
    sa.Column("reask", sa.Boolean, nullable=False, server_default="false"),
    sa.Index("answers_key", "task", "image_id", "other_id"),
    sa.Index("answers_image", "image_id"),
)

# A number a person sets in the app and every process reads live (entry 16's
# `dupe_cut`). A table rather than a constant because the pipeline builds its
# gate once at import: a cut that took a code edit and a restart to move is
# not one a person sets from /pairs.
settings = sa.Table(
    "settings", meta,
    sa.Column("key", sa.Text, primary_key=True),
    sa.Column("value", sa.Float, nullable=False),
    _ts("at", nullable=False),
)

# One row per (head, metric) per `pad evals` run: each stored head's
# predictions against the owner's key, so a column going stale shows up as a
# move here and is not found by accident, as `notpix` was on 28.5% of rows
# (§ 14de, todo/done/151).
evals = sa.Table(
    "evals", meta,
    sa.Column("head", sa.Text, primary_key=True),
    sa.Column("metric", sa.Text, primary_key=True),
    _ts("at", primary_key=True),
    sa.Column("value", sa.Float, nullable=False),
    sa.Column("lo", sa.Float),
    sa.Column("hi", sa.Float),
    sa.Column("n", sa.Integer, nullable=False),
)

pair_verdicts = sa.Table(
    "pair_verdicts", meta,
    sa.Column("a_id", sa.BigInteger, sa.ForeignKey("images.id"), primary_key=True),
    sa.Column("b_id", sa.BigInteger, sa.ForeignKey("images.id"), primary_key=True),
    sa.Column("kind", sa.Text, nullable=False),   # copy|recolour|frame|different
    sa.Column("auto", sa.Text),
    _ts("at", nullable=False),
)

# `url` is the dedupe key but cannot be the primary key: a url has no length
# bound and btree's is 2704 bytes. One row of 3,572,787 is over it (a 4,613-char
# reddit preview url; p50 is 47), and it failed the COPY outright. The key is
# `md5(url)` as a unique index instead - fixed width, so no url can ever be
# unindexable - and the scraper's dedupe check and ON CONFLICT both go through
# it. An md5 collision would silently skip one fetch; at 3.5M urls that is
# ~10^-27, against a defect that has already happened once.
seen = sa.Table(
    "seen", meta,
    sa.Column("url", sa.Text, nullable=False),
    sa.Column("source", sa.Text),
    sa.Column("image_id", sa.BigInteger),
    _ts("at"),
    sa.Column("err", sa.Text),
    sa.Column("item", sa.Text),
    sa.Column("tries", sa.Integer),
)


def vectors(name, dim=DIM):
    """One table per model, fp16. 31 GB of fp32 becomes ~15.5 GB.

    `emb_retired` is gone: a retired image keeps its row and its vector, and
    `WHERE state='live'` is what excludes it from /similar - a predicate,
    rather than a second table plus the dance in `ingest.retire` a comment had
    to explain.
    """
    if name in meta.tables:
        return meta.tables[name]
    return sa.Table(
        name, meta,
        sa.Column("image_id", sa.BigInteger, sa.ForeignKey("images.id", ondelete="CASCADE"),
                  primary_key=True),
        sa.Column("v", HALFVEC(dim), nullable=False),
        _ts("at", nullable=False),
    )


emb_image = vectors("emb_image", DIM)
emb_text = vectors("emb_text", 1024)


# --- pending sets -----------------------------------------------------------
#
# Each is a WHERE over `images` alone, and INDEXES below has a partial index
# over exactly it. The yardstick is § 14dw's table under 0.1s a probe.
LIVE = "state = 'live'"

# The captioners' gate (pipeline.GATE), as a predicate rather than
# correlated EXISTS. `dupes.last` stays an ORDER BY and is not part of it.
# It read `tier IN ('train', 'kept', 'unscored')` as well until 2026-10-07.
# Suspects' v38 was fit on 2.16M rows on 09-17 and called 79% of a 7.87M-row
# corpus "not certified" (78% of pixeljoint), so 4.1M live rows sat uncaptioned
# beside an idle card. Every one had already survived the `reject` stage,
# which retires what a person would throw away (5.46M). A live row is the
# reject half of the gate now. Nothing has written `tier` since the stage left
# on 2026-10-09 and its pending set went with revision 0020 (todo/done/136):
# the column is what v38 last said, on the rows that existed then.
GATE = ("(human_medium = 'pixel art' OR (coalesce(human_medium, 'unclear') = 'unclear'"
        " AND pix_conf >= {conf})) AND arrival_at IS NOT NULL")

PENDING = {
    "clean":             "clean_path IS NULL",
    "measure":           "clean_path IS NOT NULL AND measured_at IS NULL",
    "sign":              "clean_path IS NOT NULL AND shape_sha IS NULL",
    "embed-image":       "clean_path IS NOT NULL AND embedded_at IS NULL",
    "split":             "embedded_at IS NOT NULL AND sheet IS NULL",
    "arrival":           "shape_sha IS NOT NULL AND embedded_at IS NOT NULL"
                         " AND arrival_at IS NULL",
    "medium":            "embedded_at IS NOT NULL AND medium_at IS NULL",
    # no stamp of its own: the score is the column, and a refit rescores
    # every row itself (bg.scene_score)
    "scene":             "embedded_at IS NOT NULL AND scene_p IS NULL",
    # measured too: `reject.features` reads `image_stats`, and a row scored
    # before `measure` would be judged on NaNs and never rescored
    "reject":            "embedded_at IS NOT NULL AND measured_at IS NOT NULL"
                         " AND reject_at IS NULL",
    "caption-florence2": "clean_path IS NOT NULL AND cap_florence2_at IS NULL",
    "caption-wd-tagger": "clean_path IS NOT NULL AND cap_wd_at IS NULL",
    # scene rows only: a paragraph has one reader, the scene model, and one
    # qwen3-vl call names the subject more often than any merge of the other
    # captioners, 0.728 against 0.609 (docs/measured/captioners.md § 14hu,
    # § 14hv). `scene` writes the score it waits for.
    "caption-qwen3-vl":  "clean_path IS NOT NULL AND cap_qwen_at IS NULL AND scene_p >= 0.5",
    # the noun head's tags (nouns.tag_run), every live row with a vector:
    # wd-tagger's `content_tags` arm without its card or its gate (todo/143)
    "noun-tags":         "embedded_at IS NOT NULL AND nountag_at IS NULL",
    "align":             "embedded_at IS NOT NULL AND aligned_at IS NULL",
    # "has a caption, has no text vector", which was a GROUP BY anti-join over
    # `captions` - one of the scan class this redesign is about.
    "embed-text":        "text_at IS NULL AND (cap_florence2_at IS NOT NULL"
                         " OR cap_wd_at IS NOT NULL)",
    # `cap_wd_at IS NOT NULL` was here, an ordering left from `attrs`; the
    # tagger left `STAGES` (todo/143), so it would strand every new row
    "artist-focus":      "has_meta AND focus_at IS NULL",
    "neighbours":        "aligned_at IS NOT NULL AND neigh_at IS NULL",
    "attrs":             "cap_wd_at IS NOT NULL AND attrs_at IS NULL",
}
# ...of which these three are what the gate holds back (pipeline.GATE).
GATED = ("caption-florence2", "caption-wd-tagger", "caption-qwen3-vl", "artist-focus", "attrs")
# ...and these two work theirs likeliest pixel art first (pipeline.BY_PIXEL),
# so their index is in that order. Not `attrs`: its runner filters on
# `variants.not_inherited()` as well and was not measured.
PIXEL_FIRST = ("caption-florence2", "caption-wd-tagger")
# ...and these two likeliest scene first (pipeline.BY_SCENE): only the scene
# model reads a paragraph, and 28.5% of `attrs`' gated backlog is scenes, ~10
# of its 34 days (docs/measured/captioners.md § 14ht, § 14hu).
SCENE_FIRST = ("artist-focus", "attrs", "caption-qwen3-vl")

# The gate's literal, copied here rather than imported: an index predicate
# is frozen DDL, so `medium.GATE` moving on its own would
# leave four partial indexes the planner silently stops matching - back to the
# filter-on-every-row plan, with nothing to notice it. `pad/pg.py` must also
# stay importable without torch (`pad stats` pays 4s otherwise), and
# `pad.medium` is not. tests/test_pg_gate.py asserts the two agree, so drift is
# a test failure and a new Alembic revision rather than a slow stage.
GATE_CONF = 0.05


def gate_sql(conf=GATE_CONF):
    return GATE.format(conf=float(conf))


def pending(stage, gate=None, live=True):
    """The WHERE for one stage. `gate` is medium.GATE.

    Interpolated rather than parameterised: callers splice this into a larger
    statement (an ORDER BY, a LIMIT, a join) and the number in it is a
    module constant, never anything a user typed.
    """
    w = [PENDING[stage]]
    if live:
        w.insert(0, LIVE)
    if gate and stage in GATED:
        w.append(gate_sql(gate))
    return " AND ".join(w)


# --- indexes ----------------------------------------------------------------
#
# DDL that SQLAlchemy's Column/Index pair cannot say (partial on an expression
# list, HNSW, GIN) or that is clearer as the statement it is. Applied by
# `create_all` below and by the Alembic baseline.
#
# `?q=` is five LIKE '%term%' over four tables, and an unanchored LIKE cannot
# use a btree at all - 12.05s for `?q=knight` (§ 14dz). pg_trgm's GIN index is
# the one thing that indexes an infix match, so these are the whole of the
# viewer's free-text search: no FTS, no tsvector column, no stemming to explain
# when a search for "knight" misses "knights". `gin_trgm_ops` needs three
# characters to work with, so a one- or two-letter term still scans; that is
# the documented ceiling and a debug tool can live with it.
TRIGRAM = [
    "CREATE EXTENSION IF NOT EXISTS pg_trgm",
    # live rows only: search is, and over every state it was 7.5 GB for the
    # 26% of rows anything reads (0024)
    "CREATE INDEX IF NOT EXISTS idx_path_trgm_live ON images USING gin (path gin_trgm_ops)"
    " WHERE state = 'live'",
    "CREATE INDEX IF NOT EXISTS idx_cap_text_trgm ON captions USING gin (text gin_trgm_ops)",
    # no length predicate, unlike idx_facts_attr: btree's 2704-byte key limit is
    # what that one is working around and GIN indexes trigrams, not the value.
    "CREATE INDEX IF NOT EXISTS idx_facts_value_trgm ON image_facts"
    " USING gin (value gin_trgm_ops)",
] + [f"CREATE INDEX IF NOT EXISTS idx_meta_{k}_trgm ON image_side"
     f" USING gin ((meta->>'{k}') gin_trgm_ops)"
     for k in ("title", "description", "caption_normalized")]


# One partial index per pending set. They cost nothing to maintain - a row
# leaves the index when the stage stamps its column - and shrink towards empty
# as the backlog clears, which is what turns "is there work left" from a
# 6.6M-row scan into a lookup on a near-empty index.
def _pend_index(stage, predicate):
    """The partial index for one pending set, gate included where there is one.

    The gate has to be *in the predicate* and not merely implied by it. Without
    it the planner matched the index but re-read `human_medium`, `pix_conf`
    and `arrival_at` off the heap for every row it returned, which is a
    filter that gets more expensive exactly as the backlog drains (§ 14dz).
    """
    w = f"{LIVE} AND {predicate}"
    name = f"idx_pend_{stage.replace('-', '_')}"
    if stage in GATED:
        w += f" AND {gate_sql()}"
        # A new name, not the old one rebuilt: the migration then creates this
        # one CONCURRENTLY *before* dropping its predecessor, so the four
        # stages are never a minute without an index, and a build that fails
        # leaves the old one still serving. Revision 0003; 0013 did the same
        # again (`_gated` -> `_gate2`) when the tier left the predicate.
        name += "_gate2"
    key = "id"
    if stage in PIXEL_FIRST:
        # keyed in the order the runner asks for. On (id) the planner read the
        # whole pending set and top-N sorted it for every chunk: 4.59M rows
        # and 35M buffer hits to return 2,048, 13.1s a select, which was 20%
        # of `caption-wd-tagger`'s wall with the card idle behind it (§ 14hq).
        key, name = "(-pix_conf), id", name + "_px"
    if stage in SCENE_FIRST:
        # the same, for `-scene_p, id`: on (id) `attrs` read 3.09M pending
        # rows to return 512, 9.3s a select (§ 14hu)
        key, name = "(-scene_p), id", name + "_sc"
    return f"CREATE INDEX IF NOT EXISTS {name} ON images ({key}) WHERE {w}"


# Stages that left `pipeline.STAGES` but keep their predicate for a manual
# `--limit n` sample. Nothing stamps them, so a partial index over one only
# grows with every arrival: these five were 1.39 GB on 2026-10-17, written on
# every insert, `embed_text`'s with 0 scans (revision 0023; 0020 was the same
# for `suspects`). A sample run can afford the scan.
RETIRED = ("caption-florence2", "caption-wd-tagger", "embed-text", "neighbours", "attrs")

INDEXES = [_pend_index(s, p) for s, p in PENDING.items() if s not in RETIRED] + [
    "CREATE INDEX IF NOT EXISTS idx_sha ON images (sha256)",
    "CREATE INDEX IF NOT EXISTS idx_dims ON images (width, height)",
    "CREATE INDEX IF NOT EXISTS idx_pix_sha ON images (pix_sha)",
    "CREATE INDEX IF NOT EXISTS idx_shape_sha ON images (shape_sha)",
    # the viewer filters and sorts on these and nothing else; § 14dx's 22.4s
    # source dropdown and 45.2s /rejects page 1 are both here
    f"CREATE INDEX IF NOT EXISTS idx_live_added ON images (source, added_at DESC) WHERE {LIVE}",
    "CREATE INDEX IF NOT EXISTS idx_retired ON images (retired_at DESC)"
    " WHERE state <> 'live'",
    # A fact value is a facet answer: p50 6 bytes, p99 22, over the 10.4M rows
    # the ETL carries in. Eleven of them are over btree's 2704-byte limit and
    # one is 5,618 - a probe that returned a paragraph instead of an answer -
    # and an unqualified index here fails the COPY outright. Partial keeps the
    # rows (they are still facts, still readable, still aggregated by
    # `dash_facts`) and indexes the 99.8% that are answers, so a lookup by
    # value carries the same predicate.
    "CREATE INDEX IF NOT EXISTS idx_facts_attr ON image_facts (attr, value, image_id)"
    " WHERE length(value) <= 200",
    "CREATE UNIQUE INDEX IF NOT EXISTS idx_seen_url ON seen (md5(url))",
    "CREATE INDEX IF NOT EXISTS idx_tag ON image_tags (tag, image_id)",
    "CREATE INDEX IF NOT EXISTS idx_cap_model ON captions (model, image_id)",
    "CREATE INDEX IF NOT EXISTS idx_align_cos ON align (source, cos)",
    "CREATE INDEX IF NOT EXISTS idx_dupe_b ON dupe_edges (b_id)",
    "CREATE INDEX IF NOT EXISTS idx_dupe_rank ON dupe_edges (origin, cos)",
    "CREATE INDEX IF NOT EXISTS idx_member_group ON membership (group_id)",
    "CREATE INDEX IF NOT EXISTS idx_side_meta ON image_side USING gin (meta)",
    # /label's tally polls these every five answers: 5.5k answered media and
    # 124k human facts were each a parallel scan of a 16M / 71M-row table,
    # 1.5s and 0.7s a poll (entry 85's follow-up, § 14gs)
    "CREATE INDEX IF NOT EXISTS idx_human_medium ON images (human_medium, id)"
    " WHERE human_medium IS NOT NULL",
    "CREATE INDEX IF NOT EXISTS idx_facts_human ON image_facts (attr, value)"
    " WHERE source = 'human' AND length(value) <= 200",
    # ...and every /label sub-deck reads its cards by attr alone, whose values
    # are JSON up to 8k - outside idx_facts_attr's length bound, so each deck
    # was a 71M-row scan, ~1s, and the first fetch after a restart walked six
    # of them. text_pattern_ops for `LIKE 'reask:%'` under en_US collation.
    "CREATE INDEX IF NOT EXISTS idx_facts_attr_only ON image_facts"
    " (attr text_pattern_ops)",
] + TRIGRAM


# Built after the bulk load, never before: HNSW over 6.6M rows costs hours and
# an index maintained through a COPY costs more. See docs/redesign.md, day 2.
# What the ETL deliberately did not carry, so `verify` can tell a deficit it
# chose from one it caused. Every count here is a row whose image id names an
# image that exists nowhere - a hard delete from before § 1 made ids immutable -
# and without this table verify reports four MISMATCHes on a migration that is
# exactly right, which is the shape of an alarm nobody reads twice.
etl_skips = sa.Table(
    "etl_skips", meta,
    sa.Column("table_name", sa.Text, primary_key=True),
    sa.Column("n", sa.BigInteger, nullable=False),
    _ts("at", nullable=False),
)


VECTOR_INDEXES = [
    "CREATE INDEX IF NOT EXISTS idx_emb_image_hnsw ON emb_image"
    " USING hnsw (v halfvec_cosine_ops)",
    # 746k rows looked small enough to scan, and it is not: a 16-NN query over
    # emb_text measured 650ms median with no index, which is a viewer keystroke.
    # The table is 2GB, so the build is minutes against emb_image's twenty.
    "CREATE INDEX IF NOT EXISTS idx_emb_text_hnsw ON emb_text"
    " USING hnsw (v halfvec_cosine_ops)",
]

# Corpus-wide aggregates, refreshed hourly by `pad dashviews` (a run-all.sh
# job, not a pipeline stage: "an hour has passed" is not a pending set). The
# comment here said "a pipeline phase" and no such phase was ever written, so
# every one of these was empty from the day it was created and the dashboard
# drew blank charts off it until 2026-09-19. The owner's
# "approximate and up to an hour stale" is what makes this three lines instead
# of the counter tables entry 72 was weighing; `pending_counts()` is the
# exception and stays live, because it is now a handful of near-empty index
# lookups and pipeline progress must not be an hour old.
# every 20th id. The dashboard's own sample, here because these views are its
# sampled panels precomputed; `browse_dash.SAMPLE` is this number.
DASH_SAMPLE = 20
MATVIEWS = {
    # The stage counters ride along on the one live scan this already paid:
    # `totals()` and `dash_rows`' captioned-per-source were that scan again on
    # every load of `/`, 1.4-3.4s and 0.9-1.9s (TODO entry 85).
    "dash_sources": "SELECT source, count(*) n, max(added_at) last,"
                    " sum(bytes)::bigint bytes, avg(width * height)::float8 area,"
                    " avg(n_colors)::float8 col,"
                    " count(*) FILTER (WHERE clean_path IS NOT NULL) cleaned,"
                    " count(*) FILTER (WHERE clean_path <> path) repaired,"
                    " count(*) FILTER (WHERE measured_at IS NOT NULL) measured,"
                    " count(*) FILTER (WHERE embedded_at IS NOT NULL) emb_image,"
                    " count(*) FILTER (WHERE text_at IS NOT NULL) emb_text,"
                    " count(*) FILTER (WHERE cap_wd_at IS NOT NULL"
                    "                  OR cap_florence2_at IS NOT NULL) capped"
                    f" FROM images WHERE {LIVE} GROUP BY source",
    # The three shape panels on `/`, off the dashboard's 5% sample by page.
    # Live they were 0.4-0.7s each over all 16M rows of `images` (entry 85).
    # Every state, as the panels always counted.
    "dash_shape": "WITH s AS MATERIALIZED (SELECT width, height, format, pixel_scale"
                  f" FROM images TABLESAMPLE SYSTEM ({100 / DASH_SAMPLE}))"
                  " SELECT 'size' k, coalesce(width || 'x' || height, '?') v, count(*) n"
                  " FROM s GROUP BY 1, 2"
                  " UNION ALL SELECT 'format', coalesce(format, '?'), count(*) FROM s GROUP BY 1, 2"
                  " UNION ALL SELECT 'scale', CASE WHEN pixel_scale > 8 THEN '>8'"
                  " ELSE coalesce(pixel_scale::text, '?') END, count(*) FROM s GROUP BY 1, 2",
    # per captioner, for /labels and the caption total on `/`: a GROUP BY over
    # every caption, 1.65s, and the same answer for an hour
    "dash_captions": "SELECT model, count(*) n, avg(length(text))::float8 len,"
                     " min(length(text)) mn, max(length(text)) mx"
                     " FROM captions GROUP BY 1",
    "dash_states":  "SELECT state, reason, count(*) n FROM images GROUP BY state, reason",
    # Hourly and three series, because that is what the dashboard's one
    # time chart draws: what the pipeline did lately. A day bucket cannot
    # answer it and an hourly live query is a scan of 6.6M rows.
    "dash_timeline": "SELECT 'ingested' kind, date_trunc('hour', added_at) d,"
                     f" count(*) n FROM images WHERE {LIVE} GROUP BY 1, 2"
                     " UNION ALL SELECT 'rejected', date_trunc('hour', retired_at),"
                     " count(*) FROM images WHERE retired_at IS NOT NULL GROUP BY 1, 2"
                     " UNION ALL SELECT 'captioned', date_trunc('hour', created_at),"
                     " count(*) FROM captions GROUP BY 1, 2",
    # `md5(value)` is a column here so the unique index below can be on one:
    # CONCURRENTLY refuses an expression index, and a plain btree on `value`
    # dies at 2,864 bytes against btree's 2,704 maximum, because a minority of
    # `image_facts.value` (every `suspects` card) is a JSON object. Same bound
    # and same fix as `seen`'s ON CONFLICT (md5(url)).
    "dash_facts":   "SELECT attr, value, source, md5(value) vkey, count(*) n"
                    " FROM image_facts GROUP BY attr, value, source, vkey",
    # The three clouds the dashboard used to scan for on every load: 1.9s,
    # 1.0s, 1.8s, 2.7s and 3.0s of aggregate that is the same answer for an
    # hour. Objects are counted over the whole corpus and source tags on the
    # sample, which is what the page already asked for - a source tag is one
    # row per (image, tag) and objects are one per image.
    "dash_tags":   "SELECT kind, tag, count(*) n FROM content_tags"
                   f" WHERE kind = 'object' OR image_id % {DASH_SAMPLE} = 0"
                   " GROUP BY 1, 2",
    # sampled, and deliberately: a jsonb read over 6.6M meta blobs is seconds,
    # and the ranking of 20 taxonomy families does not move on a 5% sample.
    "dash_meta":   "SELECT 'family' k, meta->>'family' v, count(*) n"
                   f" FROM image_side WHERE image_id % {DASH_SAMPLE} = 0"
                   " AND meta->>'family' IS NOT NULL GROUP BY 1, 2"
                   # the resolved key, which is what `?author=` filters on;
                   # a game is not an author, so only people are counted
                   " UNION ALL SELECT 'author', author, count(*)"
                   f" FROM image_author WHERE image_id % {DASH_SAMPLE} = 0"
                   " AND kind = 'person' GROUP BY 1, 2",
    # sampled for a harder reason: unsampled this is a LATERAL over every
    # stored palette, 11.0M rows and 56.8s, for a chart of 48 colours.
    "dash_palette": "SELECT j colour, count(*) n FROM image_side s,"
                    " LATERAL jsonb_array_elements_text("
                    "   coalesce(s.true_palette, s.palette)) j"
                    f" WHERE s.image_id % {DASH_SAMPLE} = 0 GROUP BY 1",
}
# CONCURRENTLY needs a unique index on the view, or it refuses to refresh.
MATVIEW_KEYS = {"dash_sources": "(source)", "dash_captions": "(model)",
                "dash_shape": "(k, v)",
                "dash_states": "(state, reason)",
                "dash_timeline": "(kind, d)", "dash_facts": "(attr, vkey, source)",
                "dash_tags": "(kind, tag)", "dash_meta": "(k, v)",
                "dash_palette": "(colour)"}


# A cast that returns NULL instead of raising. `image_facts.value` is TEXT
# because most facts are one word, and a minority (every `suspects` card) hold
# a JSON object - so a bare `value::jsonb` is a query that works until it
# reaches the 622k `outline` rows, where it fails the whole scan rather than
# one row. IMMUTABLE, so it can sit in an index or a view.
FUNCTIONS = ["""
CREATE OR REPLACE FUNCTION pad_json(t text) RETURNS jsonb
  LANGUAGE plpgsql IMMUTABLE PARALLEL SAFE AS $$
  BEGIN RETURN t::jsonb; EXCEPTION WHEN others THEN RETURN NULL; END $$
"""]


# --- views ------------------------------------------------------------------
#
# The facet half of `attrs` is deleted (§ 8), so these two are read surfaces
# over `image_facts` rather than anything a stage writes.

FACETS = ("style", "medium", "perspective", "time_of_day", "setting", "mood",
          "objects", "characters", "items", "scenery")
# A recolour inherits only what a palette cannot change. `time_of_day`, `mood`
# and `setting` are exactly what a palette *does* change - a blue recolour
# reads as night - so they stay NULL on a member of a `variant` family and
# transfer only in a `copy` one, where the pixels are identical.
COLOURED = ("time_of_day", "mood", "setting")
# `mood` is a facet and not a tag: it is a vibe, not a thing depicted.
SCALAR_FACETS = ("style", "medium", "perspective", "setting", "time_of_day")
LIST_FACETS = {"objects": "object", "characters": "character",
               "items": "item", "scenery": "scenery"}

_PIVOT = ("SELECT image_id, "
          + ", ".join(f"max(value) FILTER (WHERE attr = '{f}') AS {f}" for f in FACETS)
          + " FROM image_facts WHERE source = 'attrs' GROUP BY image_id")

# One family per image, and it has to be one: an image can be a sheet's cell
# *and* a recolour, which is why `membership` replaced two columns, but only a
# variant or copy family says anything about facets.
_FAMILY = ("SELECT DISTINCT ON (m.image_id) m.image_id, g.id, g.kind, g.rep"
           " FROM membership m JOIN groups g ON g.id = m.group_id"
           " WHERE g.kind IN ('variant', 'copy') ORDER BY m.image_id, g.kind")

VIEWS = {
    # What each image's facets are, including the ones it inherits. `attrs`
    # ran once per family (`groups.rep`) and the other members read the answer
    # through here - one copy, never a second write, so an inherited value
    # stays distinguishable from a computed one and a family split is a no-op
    # rather than a silent wrong answer.
    "image_facets":
        "SELECT i.id AS image_id, g.id AS family, g.kind AS family_kind, "
        + ", ".join(
            f"coalesce(f.{c}, CASE WHEN g.kind = 'copy' THEN r.{c} END) AS {c}"
            if c in COLOURED else f"coalesce(f.{c}, r.{c}) AS {c}"
            for c in FACETS)
        + ", (f.style IS NULL AND r.style IS NOT NULL) AS inherited"
          f" FROM images i LEFT JOIN ({_PIVOT}) f ON f.image_id = i.id"
          f" LEFT JOIN ({_FAMILY}) g ON g.image_id = i.id"
          f" LEFT JOIN ({_PIVOT}) r ON r.image_id = g.rep AND g.rep <> i.id",

    # The content axes as one (image_id, kind, tag) surface, so "give me every
    # robot" is one query that cannot accidentally match provenance: `author`,
    # `title` and `url` are deliberately absent, because a LIKE over the meta
    # blob returns the work of an artist called pixelrobot for "robot", which
    # is how this started. Ask for those by name (`meta->>'author'`) when you
    # actually want provenance.
    #
    # Named `content_tags` and not `image_tags` because the latter is a table
    # now - tags as rows, the noun head's and the retired wd-tagger's, § 3 - and this is the union of it with the
    # facets. A table and not an unnest of the caption's list: `tag = ?` does
    # not push through an unnest, so that arm was a seq scan of `captions`
    # against an index-only scan of `idx_tag` (§ 14ih). It is built on `image_facets`, so an inherited facet is a tag
    # here for free.
    "content_tags":
        "SELECT image_id, 'tag' AS kind, tag FROM image_tags"
        " UNION ALL "
        "SELECT image_id, 'source', j FROM image_side s,"
        " LATERAL jsonb_array_elements_text(s.meta->'tags') j"
        " WHERE jsonb_typeof(s.meta->'tags') = 'array'"
        + "".join(
            f" UNION ALL SELECT image_id, '{c}', {c} FROM image_facets"
            f" WHERE {c} IS NOT NULL" for c in SCALAR_FACETS)
        # The four list facets are JSON arrays inside a TEXT value. `OFFSET 0`
        # is the fence that keeps the cast behind the filter: without it the
        # planner is free to run `::jsonb` over a row the WHERE would have
        # dropped, and one unparseable value then fails the whole scan.
        + "".join(
            f" UNION ALL SELECT image_id, '{k}', j FROM"
            f" (SELECT image_id, {c} v FROM image_facets"
            f"  WHERE {c} LIKE '[%' OFFSET 0) _{c},"
            f" LATERAL jsonb_array_elements_text(_{c}.v::jsonb) j"
            for c, k in LIST_FACETS.items()),
}


# One statement for every writer of a categorical claim. `image_probes` and
# `attributes` were two tables with the same shape and a different opinion
# about whose answer was whose; `source` is that distinction, as data
# ('human' | 'probe:<model>' | 'attrs' | 'wd-tagger').
FACT = ("INSERT INTO image_facts (image_id, attr, source, value, conf, at)"
        " VALUES (?,?,?,?,?,?) ON CONFLICT (image_id, attr, source)"
        " DO UPDATE SET value = EXCLUDED.value, conf = EXCLUDED.conf,"
        " at = EXCLUDED.at")

# ...and the same statement for a writer that must never overwrite: a deck
# draw is additive by contract, because the value it would replace is the
# snapshot somebody's answer was given against (`suspects.draw`).
FACT_KEEP = FACT[:FACT.index(" DO UPDATE")] + " DO NOTHING"


def deal(db, attr, cards, rng, keep=True):
    """Write `cards`, [(image_id, source, value)], as `attr` facts in a fresh
    `rng` permutation (the conf the deck serves them by) and commit. Returns
    the rows written. `keep=False` re-deals over an existing card."""
    import json

    from .db import utcnow
    if not cards:       # psycopg's rowcount for an empty executemany is -1
        return 0
    now, order = utcnow(), rng.permutation(len(cards))
    n = db.executemany(FACT_KEEP if keep else FACT,
                       [(int(i), attr, src, json.dumps(v), float(o), now)
                        for o, (i, src, v) in zip(order, cards)]).rowcount
    db.commit()
    return n


def draw(col):
    """A fixed pseudo-random order over ids, as SQL: the /label draw. A cut on
    it (`< k`) is a uniform slice that stays put between page loads, which
    `random()` is not. `draw_key` is the same order in Python."""
    return f"({col} * 2654435761) % 1000003"


def draw_key(i):
    return (i * 2654435761) % 1000003


def random_ids(n):
    """A CTE `p(id)` of `n` uniform draws over the id range. Joined on the
    primary key it is 7ms, where `ORDER BY random()` over 4.75M rows is 6.5s;
    every id equally likely makes the surviving rows uniform over whatever
    the join keeps."""
    return (f"WITH p AS (SELECT DISTINCT (random() * (SELECT max(id) FROM images))"
            f"::bigint id FROM generate_series(1, {int(n)}))")

# ...and one for a caption: one text per (image, model), the newest wins. Five
# writers spelled it out and the one in /label left the conflict clause off, so
# a typed subject on a re-asked card was a UniqueViolation.
CAPTION = ("INSERT INTO captions (image_id, model, text, created_at) VALUES (?,?,?,?)"
           " ON CONFLICT (image_id, model) DO UPDATE"
           " SET text = EXCLUDED.text, created_at = EXCLUDED.created_at")


def engine(url=URL, **kw):
    return sa.create_engine(url, future=True, **kw)


def create_all(conn, vectors=True):
    """The whole schema, idempotent. Vector indexes are the caller's choice."""
    conn.execute(sa.text("CREATE EXTENSION IF NOT EXISTS vector"))
    meta.create_all(conn)
    for stmt in INDEXES:
        conn.execute(sa.text(stmt))
    for stmt in FUNCTIONS:
        conn.execute(sa.text(stmt))
    for name, body in VIEWS.items():
        conn.execute(sa.text(f"CREATE OR REPLACE VIEW {name} AS {body}"))
    for name, body in MATVIEWS.items():
        # IF NOT EXISTS never re-reads the body, so editing one above would
        # leave an old view standing and its new unique index unbuildable
        # ("column vkey does not exist", which is how this was found). A
        # matview holds nothing that is not re-derivable, so the cheap
        # migration is to drop the one whose columns no longer match.
        # pg_attribute, not information_schema.columns: a materialized view
        # is not in the SQL standard and information_schema does not list one.
        cols = {r[0] for r in conn.execute(sa.text(
            "SELECT attname FROM pg_attribute WHERE attnum > 0"
            " AND attrelid = to_regclass(:n)"), {"n": name})}
        if cols and not set(MATVIEW_KEYS[name].strip("()").split(", ")) <= cols:
            conn.execute(sa.text(f"DROP MATERIALIZED VIEW IF EXISTS {name}"))
        conn.execute(sa.text(f"CREATE MATERIALIZED VIEW IF NOT EXISTS {name} AS {body}"))
        conn.execute(sa.text(f"CREATE UNIQUE INDEX IF NOT EXISTS idx_{name}"
                             f" ON {name} {MATVIEW_KEYS[name]}"))
    if vectors:
        for stmt in VECTOR_INDEXES:
            conn.execute(sa.text(stmt))


def sync_sequences(conn):
    """Point every identity sequence past the largest id in its table.

    A COPY that carries its own ids - which the ETL does, because an id is
    forever (§ 1) - never advances the sequence behind it. `images_id_seq` sat
    at 559 against a max id of 11,361,925 and `groups_id_seq` at 1,426 against
    678,096, so the first `INSERT ... RETURNING id` after the cutover raised a
    UniqueViolation instead of writing a row (`variants.attach`, found by
    probes/lane_rates.py). Idempotent, and cheap: two sequences, one max()
    apiece over a primary key.
    """
    for seq, table, col in conn.execute(sa.text(
            "SELECT s.relname, t.relname, a.attname FROM pg_class s"
            " JOIN pg_depend d ON d.objid = s.oid AND d.classid = 'pg_class'::regclass"
            " JOIN pg_class t ON t.oid = d.refobjid"
            " JOIN pg_attribute a ON a.attrelid = t.oid AND a.attnum = d.refobjsubid"
            " WHERE s.relkind = 'S'")).fetchall():
        conn.execute(sa.text(
            f'SELECT setval(\'{seq}\', greatest((SELECT coalesce(max("{col}"), 0)'
            f' FROM "{table}"), 1))'))

