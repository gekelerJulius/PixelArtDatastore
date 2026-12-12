"""What the trainer conditions each visit on. A row's caption is its qwen3-vl text plus the measured style line
(pad.gen.style); Train.captions picks how the middle is filled:

  plan   on plan_share of visits a second paragraph after the title, in plan_prompts' format, so the composer
         learns to read a planner's output and keeps the terse prompt alone as the other share
         (docs/generation/plan-compose-paint.md)
  parts  (owner, 2026-11-03) the caption rebuilt per visit from labelled parts, each kept at its own KEEP rate, in a
         shuffled order behind the title, the style line always last. Every part added to the title raised CLIP
         retrieval of its own image (+0.051 author title to +0.124 florence2, tags alone 0.287 against the title's
         0.491, § 14kp), so the model gets all of them and learns which to trust; dropping each keeps a terse typed
         prompt in distribution. The rates are a first guess, not a measurement.

Both draw from a generator seeded by the data position, so a resume rebuilds the same captions."""
import numpy as np

from pad.gen import caption_match as cm

KEEP = {"title": 0.9, "view": 0.7, "desc": 0.5, "tags": 0.4, "author": 0.4}


def _sources(ids, author=False):
    """-> (florence2 by id, author title by id, noun tags by id, noun vocabulary)"""
    from pad import db, nouns
    from pad.suspects import vectors
    conn = db.connect()
    f2 = dict(conn.execute("SELECT image_id, text FROM captions WHERE model = 'florence2' AND image_id = ANY(?)",
                           (ids,)).fetchall())
    au = dict(conn.execute("SELECT image_id, meta->>'title' FROM image_side WHERE image_id = ANY(?)",
                           (ids,)).fetchall()) if author else {}
    vec = vectors(conn, ids)
    conn.close()
    tags = dict(zip(vec, cm.ranked_tags(np.stack(list(vec.values()))))) if vec else {}
    return f2, au, tags, set(nouns.head()["vocab"].tolist())


def plans(rows):
    """[(id, array, caption)] -> {id: second paragraph} (caption_match.plan: florence2 where it agrees, else tags)."""
    f2, _, tags, vocab = _sources([r[0] for r in rows])
    out = {}
    for r in rows:
        p = cm.plan(r[2].split("\n\n")[0], f2.get(r[0]), tags.get(r[0]), vocab)
        if p:
            out[r[0]] = p
    kept = sum(out[i] == " ".join(f2[i].split()) for i in out if i in f2)
    print(f"plan: {len(out)}/{len(rows)} training rows carry a plan - {kept} florence2 that agrees with the title, "
          f"{len(out) - kept} noun tags ({len(f2)} had a florence2)", flush=True)
    return out


def parts(rows):
    """[(id, array, caption)] -> {id: {part: text or None}} for compose()."""
    f2, au, tags, vocab = _sources([r[0] for r in rows], author=True)
    out = {}
    for r in rows:
        ps = r[2].split("\n\n")  # title, qwen3-vl's view/colour paragraph(s), the style line
        title, d, a = ps[0], f2.get(r[0]), (au.get(r[0]) or "").strip()
        out[r[0]] = {"title": title, "view": "\n\n".join(ps[1:-1]) or None,
                     "desc": " ".join(d.split()) if d and cm.agrees_any(d, (title, a), tags.get(r[0]), vocab) else None,
                     "tags": f"It shows {', '.join(tags[r[0]])}." if tags.get(r[0]) else None,
                     "author": f'Title: "{a}"' if len(a) > 2 else None, "style": ps[-1]}
    print("parts: " + ", ".join(f"{k} {np.mean([p[k] is not None for p in out.values()]):.3f}" for k in KEEP),
          flush=True)
    return out


def compose(p, rng):
    """One visit's caption from a row's parts; at least one content part survives the drops."""
    if not any(p[k] for k in ("title", "desc", "tags", "author")):  # an uncaptioned row would spin the loop below
        return p["style"] or "pixel art"  # forever (3 of s64b's 612k hung queue81); the trainers' no-caption text
    while True:
        got = {k: p[k] for k in KEEP if p[k] and rng.random() < KEEP[k]}
        if any(k in got for k in ("title", "desc", "tags", "author")):
            break
    rest = [got[k] for k in rng.permutation([k for k in got if k != "title"])]
    return "\n\n".join(([got["title"]] if "title" in got else []) + rest + [p["style"]])


class Captions:
    """Train T's caption source over training rows TR, built once from the store."""

    def __init__(self, t, tr):
        self.t, self.extra = t, plans(tr) if t.captions == "plan" else parts(tr)

    def chunk(self, rows, pos):
        """ROWS [(id, array, caption)] visited from data position POS -> their captions this visit."""
        rng = np.random.default_rng(pos)
        if self.t.captions == "parts":
            return [compose(self.extra[r[0]], rng) for r in rows]
        # rng is read only for a row that has a plan, as the trainer always has
        return [r[2].replace("\n\n", f"\n\n{self.extra[r[0]]}\n\n", 1)
                if r[0] in self.extra and rng.random() < self.t.plan_share else r[2] for r in rows]
