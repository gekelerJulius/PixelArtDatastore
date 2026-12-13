"""Who made an image (TODO entry 109).

The scraper's `meta.author` is the uploader. This module turns it into a key
that means the same thing everywhere, folds in the claims that disagree with
it, and writes the answer to `image_author`:

    human claim > a title's credit > the uploader, unless a claim says the
    uploader is not the artist > nothing

A spriters row has no artist and gets its game, as kind 'game'.
"""
import re

from . import db as dbmod

# reddit is one family whichever subreddit a post was found in: keyed on
# `source`, one person was an author per subreddit (170 of 3,331 in a 1% sample)
FAMILY = {"pixilart": "pixilart", "reddit": "reddit", "reddit-authors": "reddit",
          "hf": "oga", "pixeljoint": "pixeljoint"}
NOBODY = {"", "[deleted]", "none", "unknown"}
ORDER = ("human", "title", "ocr")       # whose `author` fact wins


def _slug(s):
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")


def key(source, author=None, page=None, title=None, platform=None):
    """(key, kind) for what the site itself says, or None."""
    fam = (source or "").split(":")[0]
    if fam == "spriters":
        # Two page shapes. A listing row has `platform` and "Asset - Game"; a
        # row landed off its asset page has "Asset - Game - Platform" and no
        # platform. The last segment of the first shape is 1:1 with the game's
        # url slug on all 9,874 games (952,421 rows, 2026-10-02), so the title
        # keys both and they meet.
        from .scrape import SPRITERS_FIRST, SPRITERS_LATE
        parts = [p.strip() for p in (title or "").split(" - ")]
        if platform:
            game = parts[-1]
        elif len(parts) > 2 and _slug(parts[-1]) in SPRITERS_FIRST + SPRITERS_LATE:
            platform, game = _slug(parts[-1]), parts[-2]
        else:
            platform, game = "?", parts[-1]
        return (f"game/{platform}/{game.lower()}", "game") if game else None
    if fam == "itch":
        m = re.match(r"https://([a-z0-9-]+)\.itch\.io/", page or "")
        return (f"itch/{m[1]}", "person") if m else None
    name = (author or "").strip().lower()
    if fam in FAMILY and name not in NOBODY:
        return f"{FAMILY[fam]}/{name}", "person"
    return None


def credit(name):
    """Key for a name read off a title or the image: `u/x` is a reddit handle,
    anything else is a name with no site until an alias gives it one."""
    name = name.strip().lstrip("@").lower()
    m = re.fullmatch(r"/?u/([a-z0-9_-]+)", name)
    return f"reddit/{m[1]}" if m else f"credit/{name}"


def aliases(db):
    """key -> the smallest key of its `author_alias` component."""
    up = {}

    def find(x):
        while up.setdefault(x, x) != x:
            up[x] = x = up[up[x]]
        return x

    for a, b in db.execute("SELECT a, b FROM author_alias"):
        a, b = sorted((find(a), find(b)))
        up[b] = a
    return {k: find(k) for k in up}


def resolve(db, batch=200_000):
    """Rebuild `image_author` from meta, claims and aliases. Idempotent: an
    unchanged row is not rewritten, a row whose author went away is removed."""
    canon = aliases(db)
    named, repost = {}, set()
    for id_, src, val in db.execute(
            "SELECT image_id, source, value FROM image_facts WHERE attr = 'author'"):
        if src in ORDER and (id_ not in named or ORDER.index(src) < ORDER.index(named[id_][0])):
            named[id_] = (src, val)
    for id_, src, val in db.execute(
            "SELECT image_id, source, value FROM image_facts WHERE attr = 'uploader_is_artist'"
            " ORDER BY source = 'human'"):      # a person's answer is read last and stands
        (repost.add if val == "no" else repost.discard)(id_)
    top = db.execute("SELECT max(id) FROM images").fetchone()[0] or 0
    cur = db.cursor()
    cur.execute("CREATE TEMP TABLE IF NOT EXISTS _au (image_id bigint, author text, raw text,"
                " kind text, source text) ON COMMIT DELETE ROWS")
    n = 0
    for lo in range(0, top + 1, batch):
        rows = db.execute(
            "SELECT i.id, i.source, s.meta->>'author', s.meta->>'page', s.meta->>'title',"
            " s.meta->>'platform' FROM images i LEFT JOIN image_side s ON s.image_id = i.id"
            " WHERE i.id >= ? AND i.id < ?", (lo, lo + batch)).fetchall()
        with cur.copy("COPY _au FROM STDIN") as cp:
            for id_, *site in rows:
                if id_ in named:
                    src, val = named[id_]
                    k, kind = (val if src == "human" else credit(val)), "person"
                else:
                    got = key(*site)
                    if not got or (id_ in repost and got[1] == "person"):
                        continue
                    (k, kind), src = got, "scrape"
                cp.write_row((id_, canon.get(k, k), k, kind, src))
                n += 1
        cur.execute("DELETE FROM image_author a WHERE a.image_id >= %s AND a.image_id < %s"
                    " AND NOT EXISTS (SELECT 1 FROM _au t WHERE t.image_id = a.image_id)",
                    (lo, lo + batch))
        cur.execute("INSERT INTO image_author SELECT * FROM _au ON CONFLICT (image_id)"
                    " DO UPDATE SET author = EXCLUDED.author, raw = EXCLUDED.raw,"
                    " kind = EXCLUDED.kind, source = EXCLUDED.source"
                    " WHERE (image_author.author, image_author.raw, image_author.kind,"
                    " image_author.source) IS DISTINCT FROM (EXCLUDED.author, EXCLUDED.raw,"
                    " EXCLUDED.kind, EXCLUDED.source)")
        db.commit()
        print(f"  authors: ids < {lo + batch:,}, {n:,} resolved", flush=True)
    return n


def _when(created):
    """reddit stores epoch seconds, pixilart 'YYYY-MM-DD HH:MM:SS' (UTC)."""
    import datetime
    if created is None:
        return None
    try:
        return float(created)
    except ValueError:
        return datetime.datetime.fromisoformat(created).replace(
            tzinfo=datetime.timezone.utc).timestamp()


def reposts(db):
    """A copy family posted under two names has at most one artist. The earliest
    post keeps its name; every other member gets `uploader_is_artist = no`
    (source `copy`), and so does the whole family when a post date is missing,
    because then nothing says which one is first. A family of one name is left
    alone, as is a game. Reads the scraped
    name and not `image_author`: a flagged row has left that table, so a re-run
    over it saw a different family each time and could only ever add flags.

    One handle on two sites in one proved family - a copy (an integer rescale
    is one) or a recolour - is the same person on both, and is written as an
    `author_alias` edge, origin `handle+copy` (the owner's call, 2026-10-02).
    A recolour family under two handles is an edit of someone's sprite, not a
    repost, so only copies flag. Returns (families, rows flagged, aliases)."""
    from . import pg
    fams, merge = {}, set()
    for g, kind, id_, src, up, page, title, plat, created in db.execute(
            "SELECT m.group_id, g.kind, m.image_id, i.source, s.meta->>'author', s.meta->>'page',"
            " s.meta->>'title', s.meta->>'platform', s.meta->>'created' FROM membership m"
            " JOIN groups g ON g.id = m.group_id AND g.kind IN ('copy', 'variant')"
            " JOIN images i ON i.id = m.image_id"
            " JOIN image_side s ON s.image_id = m.image_id"):
        k = key(src, up, page, title, plat)
        if k and k[1] == "person":
            fams.setdefault((g, kind), []).append((_when(created), k[0], id_))
    now, rows, n = dbmod.utcnow(), [], 0
    for (_, kind), members in fams.items():
        keys = sorted({raw for _, raw, _ in members})
        merge.update((a, b) for i, a in enumerate(keys) for b in keys[i + 1:]
                     if a.split("/", 1)[-1] == b.split("/", 1)[-1])
        if kind != "copy":
            continue
        # one handle on two sites is the artist posting twice, not a repost:
        # 2,184 pixeljoint rows were flagged against their own reddit posts
        if len({raw.split("/", 1)[-1] for _, raw, _ in members}) < 2:
            continue
        n += 1
        first = None if any(t is None for t, _, _ in members) else min(members)[1]
        rows += [(id_, "uploader_is_artist", "copy", "no", None, now)
                 for _, raw, id_ in members if raw != first]
    # a re-run replaces its own claims, as `credits` does
    db.execute("DELETE FROM image_facts WHERE source = 'copy' AND attr = 'uploader_is_artist'")
    for i in range(0, len(rows), 5000):
        db.executemany(pg.FACT, rows[i:i + 5000])
    db.execute("DELETE FROM author_alias WHERE origin = 'handle+copy'")
    db.executemany("INSERT INTO author_alias (a, b, origin, at) VALUES (?, ?, 'handle+copy', ?)",
                   [(a, b, now) for a, b in sorted(merge)])
    db.commit()
    return n, len(rows), len(merge)


# Titles worth a read: "by" as a word, or a credit marker. 3.4% and 2.1% of
# reddit titles (entry 109); everything else is the uploader's own post as far
# as its title can say.
FLAG = (r"(\mby\M|\mcredit|\martist\M|\mu/[A-Za-z0-9_-]+|@[A-Za-z0-9_.]+"
        r"|\mnot mine\M|\mnot oc\M|\msource\M)")
TITLE_SCHEMA = {"type": "object", "required": ["who", "name"], "properties": {
    "who": {"type": "string", "enum": ["uploader", "other", "unclear"]},
    "name": {"type": "string"}}}
# "by" is mostly not a credit ("hit by a meteor", "inspired by", "frame by
# frame") and a credit is often the poster's own brand ("by 8-Bit Cotton" from
# 8BitCotton), so the examples carry both.
TITLE_PROMPT = """The reddit account "{uploader}" posted an image with the title below.
Who does the title say made the image?

"uploader": the poster made it, or the name given is the poster's own name or brand.
"other": the title credits someone else as the artist or creator. Put that name in
"name" exactly as the title writes it.
"unclear": the title does not say who made it. "by" in "inspired by", "hit by",
"step by step" or "a game by" names no artist of this image.

Leave "name" empty unless the answer is "other".

account "4_bit_forever", title: Dwarf with Axe, by Facet - 1992
{{"who": "other", "name": "Facet"}}
account "8BitCotton", title: "Beach Days" // Internet Daydream created by 8-Bit Cotton
{{"who": "uploader", "name": ""}}
account "8BitBeard", title: Diving Suit tests - inspired by original Cousteau Divers
{{"who": "unclear", "name": ""}}
account "AgentTuer", title: Just had Pixel Portrait done by Reddit User MoeMalik!!
{{"who": "other", "name": "MoeMalik"}}
account "4_bit_forever", title: Classical Lovers (artist unknown)
{{"who": "other", "name": ""}}

account "{uploader}", title: {title}
"""


def _plain(s):
    return re.sub(r"[^a-z0-9]", "", s.lower())


def titles(db, limit=None, workers=None):
    """Ask the LLM who each flagged reddit title credits; one request per
    distinct (uploader, title), the answer stored on every row that carries it
    as fact `title_credit`. Text only, ~30k requests. Returns requests made."""
    import json

    from . import attrs, pg, util
    todo = {}
    for id_, up, title in db.execute(
            "SELECT i.id, s.meta->>'author', s.meta->>'title' FROM images i"
            " JOIN image_side s ON s.image_id = i.id WHERE i.source LIKE 'reddit%'"
            " AND s.meta->>'title' ~* ? AND NOT EXISTS (SELECT 1 FROM image_facts f"
            " WHERE f.image_id = i.id AND f.attr = 'title_credit')", (FLAG,)):
        if (up or "").strip().lower() not in NOBODY:
            todo.setdefault((up, title), []).append(id_)
    todo = list(todo.items())[:limit]
    print(f"titles: {len(todo):,} to read", flush=True)

    def one(item):
        (up, title), ids = item
        try:
            return ids, attrs.ask(TITLE_PROMPT.format(uploader=up, title=title[:400]),
                                  schema=TITLE_SCHEMA, max_tokens=60)
        except Exception as e:      # a rerun asks again
            return ids, e

    n = 0
    for ids, got in util.tmap(one, todo, workers or attrs.PARALLEL):
        n += 1
        if isinstance(got, Exception):
            print(f"  !! {got}", flush=True)
            continue
        now = dbmod.utcnow()
        db.executemany(pg.FACT, [(i, "title_credit", attrs.MODEL, json.dumps(got), None, now)
                                 for i in ids])
        db.commit()
        if n % 500 == 0:
            print(f"  titles: {n:,} of {len(todo):,}", flush=True)
    return n


def credits(db, names=False):
    """Turn the stored title answers into claims. "other" is `uploader_is_artist
    = no`; with `names` (the owner's bar: precision >= 95% on a hand-read
    sample) the credited name becomes an `author` claim, when it is written in
    the title and is not the uploader's own name respelled. Returns (no, named)."""
    import json

    from . import pg
    now, no, named = dbmod.utcnow(), [], []
    for id_, val, up, title in db.execute(
            "SELECT f.image_id, f.value, s.meta->>'author', s.meta->>'title' FROM image_facts f"
            " JOIN image_side s ON s.image_id = f.image_id WHERE f.attr = 'title_credit'"):
        got = json.loads(val)
        name = got.get("name", "").strip()
        own = name and (_plain(name) in _plain(up) or _plain(up) in _plain(name))
        # "by me (NeophiteByte)", "I drew this, ideas by u/x": the model reads the
        # second name as a credit. 13 of 300 hand-read "other" answers (§ 14gb)
        if got["who"] != "other" or own or re.search(r"\bby me\b|\bI (drew|made)\b", title, re.I):
            continue
        no.append((id_, "uploader_is_artist", "title", "no", None, now))
        if names and name and name.lower() in title.lower():
            named.append((id_, "author", "title", name, None, now))
    # a re-run replaces its own claims, so a tightened rule takes rows back
    db.execute("DELETE FROM image_facts WHERE source = 'title'"
               " AND attr IN ('uploader_is_artist', 'author')")
    for rows in (no, named):
        for i in range(0, len(rows), 5000):
            db.executemany(pg.FACT, rows[i:i + 5000])
            db.commit()
    return len(no), len(named)


def coverage(db):
    """[(source family, live, with a person, with a game, distinct authors)]."""
    return db.execute(
        "SELECT split_part(i.source, ':', 1), count(*),"
        " count(*) FILTER (WHERE a.kind = 'person'), count(*) FILTER (WHERE a.kind = 'game'),"
        " count(DISTINCT a.author) FROM images i LEFT JOIN image_author a ON a.image_id = i.id"
        " WHERE i.state = 'live' GROUP BY 1 ORDER BY 2 DESC").fetchall()
