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
    sa.Column("tier", sa.Text),             # the latest suspects round's tier
    sa.Column("has_meta", sa.Boolean, nullable=False, server_default="false"),

    # One timestamp per stage whose pending set was an anti-join. Written in
    # the same statement as the stage's output, so there is no second site to
    # miss - which was entry 70's objection to marker columns and is the whole
    # of the answer to it. Clearing one re-pends the row; that is `--redo`.
    _ts("measured_at"),      # the merged stats+pixels stage
    _ts("embedded_at"),
    _ts("arrival_at"),
    _ts("tier_at"),
    _ts("medium_at"),
    # Two captioners, two columns. ponytail: a third captioner is a column and
    # an Alembic revision; a `stage_state` side table would be the anti-join
    # this design exists to delete.
    _ts("cap_florence2_at"),
    _ts("cap_wd_at"),
    _ts("aligned_at"),
    _ts("text_at"),
    _ts("focus_at"),
    _ts("neigh_at"),
    _ts("attrs_at"),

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
image_stats = sa.Table(
    "image_stats", meta,
    sa.Column("image_id", sa.BigInteger, sa.ForeignKey("images.id", ondelete="CASCADE"),
              primary_key=True),
    *(sa.Column(c, sa.Float) for c in (
        "brightness", "contrast", "luma_range", "sat_mean", "sat_std",
        "cast_rg", "cast_yb", "colorfulness", "hue_conc", "edge_density",
        "entropy", "dom_share", "noise", "emb_iso", "cap_iso", "notpix",
        "dither", "aa")),
)

# Categorical claims, from whoever made them. Tall because the facts really are
# (image, attr, source) triples: a human's answer and a probe's answer to the
# same question have to coexist and be scored against each other, which is
# exactly what a column cannot express. Absorbs `attributes`, `image_probes`,
# the ten paused facet columns and wd-tagger's tags.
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

captions = sa.Table(
    "captions", meta,
    sa.Column("image_id", sa.BigInteger, sa.ForeignKey("images.id", ondelete="CASCADE"),
              primary_key=True),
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
    sa.Column("cos", sa.Float),
    _ts("at", nullable=False),
)

pair_verdicts = sa.Table(
    "pair_verdicts", meta,
    sa.Column("a_id", sa.BigInteger, sa.ForeignKey("images.id"), primary_key=True),
    sa.Column("b_id", sa.BigInteger, sa.ForeignKey("images.id"), primary_key=True),
    sa.Column("kind", sa.Text, nullable=False),   # copy|recolour|frame|different
    sa.Column("auto", sa.Text),
    _ts("at", nullable=False),
)

seen = sa.Table(
    "seen", meta,
    sa.Column("url", sa.Text, primary_key=True),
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

# The captioners' gate (pipeline.GATE), as a predicate rather than three
# correlated EXISTS. `dupes.last` stays an ORDER BY and is not part of it.
GATE = ("(human_medium = 'pixel art' OR (coalesce(human_medium, 'unclear') = 'unclear'"
        " AND pix_conf >= {gate})) AND tier = ANY(:pass) AND arrival_at IS NOT NULL")

PENDING = {
    "clean":             "clean_path IS NULL",
    "measure":           "clean_path IS NOT NULL AND measured_at IS NULL",
    "sign":              "clean_path IS NOT NULL AND shape_sha IS NULL",
    "embed-image":       "clean_path IS NOT NULL AND embedded_at IS NULL",
    "split":             "embedded_at IS NOT NULL AND sheet IS NULL",
    "arrival":           "shape_sha IS NOT NULL AND embedded_at IS NOT NULL"
                         " AND arrival_at IS NULL",
    "suspects":          "shape_sha IS NOT NULL AND embedded_at IS NOT NULL"
                         " AND measured_at IS NOT NULL AND tier_at IS NULL",
    "medium":            "embedded_at IS NOT NULL AND medium_at IS NULL",
    "caption-florence2": "clean_path IS NOT NULL AND cap_florence2_at IS NULL",
    "caption-wd-tagger": "clean_path IS NOT NULL AND cap_wd_at IS NULL",
    "align":             "embedded_at IS NOT NULL AND aligned_at IS NULL",
    # "has a caption, has no text vector", which was a GROUP BY anti-join over
    # `captions` - one of the scan class this redesign is about.
    "embed-text":        "text_at IS NULL AND (cap_florence2_at IS NOT NULL"
                         " OR cap_wd_at IS NOT NULL)",
    "artist-focus":      "has_meta AND focus_at IS NULL AND cap_wd_at IS NOT NULL",
    "neighbours":        "aligned_at IS NOT NULL AND neigh_at IS NULL",
    "attrs":             "cap_wd_at IS NOT NULL AND attrs_at IS NULL",
}
# ...of which these three are what the gate holds back (pipeline.GATE).
GATED = ("caption-florence2", "caption-wd-tagger", "artist-focus", "attrs")


def pending(stage, gate=None, live=True):
    """The WHERE for one stage. `gate` is (medium.GATE, suspects.PASS)."""
    w = [PENDING[stage]]
    if live:
        w.insert(0, LIVE)
    if gate and stage in GATED:
        w.append(GATE.format(gate=gate))
    return " AND ".join(w)


# --- indexes ----------------------------------------------------------------
#
# DDL that SQLAlchemy's Column/Index pair cannot say (partial on an expression
# list, HNSW, GIN) or that is clearer as the statement it is. Applied by
# `create_all` below and by the Alembic baseline.
#
# One partial index per pending set. They cost nothing to maintain - a row
# leaves the index when the stage stamps its column - and shrink towards empty
# as the backlog clears, which is what turns "is there work left" from a
# 6.6M-row scan into a lookup on a near-empty index.
INDEXES = [f"CREATE INDEX IF NOT EXISTS idx_pend_{s.replace('-', '_')}"
           f" ON images (id) WHERE {LIVE} AND {p}"
           for s, p in PENDING.items()] + [
    "CREATE INDEX IF NOT EXISTS idx_sha ON images (sha256)",
    "CREATE INDEX IF NOT EXISTS idx_dims ON images (width, height)",
    "CREATE INDEX IF NOT EXISTS idx_pix_sha ON images (pix_sha)",
    "CREATE INDEX IF NOT EXISTS idx_shape_sha ON images (shape_sha)",
    # the viewer filters and sorts on these and nothing else; § 14dx's 22.4s
    # source dropdown and 45.2s /rejects page 1 are both here
    f"CREATE INDEX IF NOT EXISTS idx_live_added ON images (source, added_at DESC) WHERE {LIVE}",
    "CREATE INDEX IF NOT EXISTS idx_retired ON images (retired_at DESC)"
    " WHERE state <> 'live'",
    "CREATE INDEX IF NOT EXISTS idx_facts_attr ON image_facts (attr, value, image_id)",
    "CREATE INDEX IF NOT EXISTS idx_cap_model ON captions (model, image_id)",
    "CREATE INDEX IF NOT EXISTS idx_align_cos ON align (source, cos)",
    "CREATE INDEX IF NOT EXISTS idx_dupe_b ON dupe_edges (b_id)",
    "CREATE INDEX IF NOT EXISTS idx_dupe_rank ON dupe_edges (origin, cos)",
    "CREATE INDEX IF NOT EXISTS idx_member_group ON membership (group_id)",
    "CREATE INDEX IF NOT EXISTS idx_side_meta ON image_side USING gin (meta)",
]

# Built after the bulk load, never before: HNSW over 6.6M rows costs hours and
# an index maintained through a COPY costs more. See docs/redesign.md, day 2.
VECTOR_INDEXES = [
    "CREATE INDEX IF NOT EXISTS idx_emb_image_hnsw ON emb_image"
    " USING hnsw (v halfvec_cosine_ops)",
]

# Corpus-wide aggregates, refreshed hourly by a pipeline phase. The owner's
# "approximate and up to an hour stale" is what makes this three lines instead
# of the counter tables entry 72 was weighing; `pending_counts()` is the
# exception and stays live, because it is now a handful of near-empty index
# lookups and pipeline progress must not be an hour old.
MATVIEWS = {
    "dash_sources": f"SELECT source, count(*) n, max(added_at) last FROM images"
                    f" WHERE {LIVE} GROUP BY source",
    "dash_states":  "SELECT state, reason, count(*) n FROM images GROUP BY state, reason",
    "dash_timeline": f"SELECT date_trunc('day', added_at) d, count(*) n FROM images"
                     f" WHERE {LIVE} GROUP BY 1",
    "dash_facts":   "SELECT attr, value, source, count(*) n FROM image_facts"
                    " GROUP BY attr, value, source",
}
# CONCURRENTLY needs a unique index on the view, or it refuses to refresh.
MATVIEW_KEYS = {"dash_sources": "(source)", "dash_states": "(state, reason)",
                "dash_timeline": "(d)", "dash_facts": "(attr, value, source)"}


def engine(url=URL, **kw):
    return sa.create_engine(url, future=True, **kw)


def create_all(conn, vectors=True):
    """The whole schema, idempotent. Vector indexes are the caller's choice."""
    conn.execute(sa.text("CREATE EXTENSION IF NOT EXISTS vector"))
    meta.create_all(conn)
    for stmt in INDEXES:
        conn.execute(sa.text(stmt))
    for name, body in MATVIEWS.items():
        conn.execute(sa.text(f"CREATE MATERIALIZED VIEW IF NOT EXISTS {name} AS {body}"))
        conn.execute(sa.text(f"CREATE UNIQUE INDEX IF NOT EXISTS idx_{name}"
                             f" ON {name} {MATVIEW_KEYS[name]}"))
    if vectors:
        for stmt in VECTOR_INDEXES:
            conn.execute(sa.text(stmt))


def refresh_matviews(conn):
    for name in MATVIEWS:
        conn.execute(sa.text(f"REFRESH MATERIALIZED VIEW CONCURRENTLY {name}"))
