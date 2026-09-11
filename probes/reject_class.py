"""What the hand-rejected images actually are, and which instrument can see them.

The evidence behind docs/measured/pixels-and-sheets.md § 14be. `rejects` holds what a person threw
away by hand; `ingest.retire` drops their vectors on the way out, so every
section here starts by embedding the files again (~25 minutes on the E-cores for
486, because a dozen of them are 100-150 Mpx originals - cached in
`<store>/probe-reject-vecs.npy`).

Four questions, four flags:

* `--notpix`  can the zero-shot column separate them from the kept corpus?
  AUC 0.7326 against the stored scores that survive the repair (0.6693 when it
  was first measured, against a sample that still contained the damaged rows),
  either way far from the 0.92-0.95 it scores on the classes it was written for.
* `--prompts` does adding noise/fractal/glitch phrases to NOT_PIXEL fix that?
  0.6594 -> 0.7007 for all seven, while the flagged fraction of the corpus rises
  with it. Not the instrument.
* `--axes`    which stored outlier axis separates them? `dom_share` 0.7878 and
  nothing else above 0.65 - and the direction says why: these rejects are *low*
  on entropy (p50 1.00 against 2.55), colourfulness and saturation, i.e. mostly
  near-empty canvases rather than the colourful noise the newest ones are, which
  is `--damaged` showing up in the axes.
* `--damaged` how many were shown to the reviewer as the cleaner's damage rather
  than as themselves: 137 of the 200 most recent, which is why this queue is a
  ranking to re-judge and not a label set.

Run: .venv/bin/python -m probes.reject_class [--notpix] [--prompts] [--axes]
                                             [--damaged] [--n 200]
"""
import sys

import numpy as np
from scipy.stats import mannwhitneyu

from pad import db, embed, notpix, outliers

CACHE = db.STORE / "probe-reject-vecs.npy"
REASON = "manual_review"


def auc(a, b):
    """P(a > b), the rank statistic - not a p-value: n is 486 against 50,000."""
    return mannwhitneyu(a, b, alternative="two-sided").statistic / (len(a) * len(b))


def reject_vectors(d):
    if CACHE.exists():
        return np.load(CACHE)
    paths = [r[0] for r in d.execute(
        "SELECT path FROM rejects WHERE reason=? ORDER BY at DESC", (REASON,))]
    v = embed.images(paths, batch=16)
    np.save(CACHE, v)
    return v


def kept_vectors(d, n=8000, seed=0):
    """A kept sample the cleaner's damage did not touch (§ 14bd)."""
    ids = [r[0] for r in d.execute(
        "SELECT image_id FROM emb_image WHERE image_id IN (SELECT id FROM images"
        " WHERE NOT (native_w>0 AND native_w<width) AND true_colors>2)"
        " ORDER BY image_id LIMIT 400000")]
    pick = sorted(np.random.default_rng(seed).choice(len(ids), n, replace=False))
    sel = [ids[i] for i in pick]
    q = ",".join("?" * len(sel))
    got = d.execute(f"SELECT embedding FROM emb_image WHERE image_id IN ({q})", sel)
    return np.stack([np.frombuffer(b[0], np.float32) for b in got])


def run_notpix(d):
    qv = reject_vectors(d)
    pos, neg = embed.query_text(notpix.PIXEL), embed.query_text(notpix.NOT_PIXEL)
    r = notpix.score_vectors(qv, pos, neg)
    cs = np.array([x[0] for x in d.execute(
        "SELECT notpix FROM stats WHERE notpix IS NOT NULL")])
    samp = np.random.default_rng(0).choice(cs, min(50000, len(cs)), replace=False)
    print(f"notpix AUC, {len(r)} rejects against {len(samp):,} kept: {auc(r, samp):.4f}")
    for c in (0.0, 0.02, notpix.FLOOR):
        print(f"  cutoff {c:+.3f}: {100 * (r >= c).mean():5.1f}% of rejects,"
              f" {100 * (samp >= c).mean():5.2f}% of the corpus")


def run_prompts(d):
    qv, kept = reject_vectors(d), kept_vectors(d)
    pos = embed.query_text(notpix.PIXEL)
    cands = ["random colourful noise", "a fractal", "an abstract texture",
             "glitch art", "a dense field of coloured dots with no subject",
             "a colourful gradient with no subject",
             "a photograph of a knitted or woven fabric"]
    for extra, label in [([], "as shipped")] + [([c], f"+ {c!r}") for c in cands] \
            + [(cands, "+ all seven")]:
        neg = embed.query_text(notpix.NOT_PIXEL + extra)
        r, k = (notpix.score_vectors(x, pos, neg) for x in (qv, kept))
        print(f"{label:52s} AUC {auc(r, k):.4f}  rejects>0 {100 * (r > 0).mean():5.1f}%"
              f"  kept>0 {100 * (k > 0).mean():5.2f}%")


def run_axes(d, n):
    paths = [r[0] for r in d.execute(
        "SELECT path FROM rejects WHERE reason=? ORDER BY at DESC LIMIT ?", (REASON, n))]
    got = []
    for p in paths:
        try:
            got.append(outliers.measure(p))
        except Exception:
            pass
    cols = ",".join(outliers.COLS)
    kept = np.array([[x for x in r] for r in d.execute(
        f"SELECT {cols} FROM stats s JOIN images i ON i.id = s.image_id"
        " WHERE s.brightness IS NOT NULL AND i.true_colors > 2"
        "   AND (i.id * 2654435761) % 100 < 2")], float)
    print(f"{len(got)} rejects against {len(kept):,} kept")
    for j, c in enumerate(outliers.COLS):
        a, b = np.array([r[c] for r in got]), kept[:, j]
        b = b[~np.isnan(b)]
        print(f"  {c:14s} AUC {auc(a, b):.4f}  reject p50 {np.median(a):9.4f}"
              f"  kept p50 {np.median(b):9.4f}")


def run_damaged(d, n):
    """How many of these were judged on the cleaner's output rather than the art."""
    from PIL import Image

    from pad import clean, features
    from probes.clean_grid import old_detect

    paths = [r[0] for r in d.execute(
        "SELECT path FROM rejects WHERE reason=? ORDER BY at DESC LIMIT ?", (REASON, n))]
    seen = damaged = 0
    for p in paths:
        try:
            with Image.open(p) as im:
                lossy = im.format in ("JPEG", "MPO", "WEBP")
                a = np.asarray(features.fit(im).convert("RGBA"))
        except Exception:
            continue
        seen += 1
        ko = old_detect(a, clean.FLAT_TOL if lossy else 0.0)
        kn = clean.detect_scale(a, clean.FLAT_TOL) if lossy else features.pixel_scale(a)
        damaged += ko > kn
    print(f"{damaged} of {seen} hand-rejected images were shown as the old"
          " cleaner's output, not as themselves")


if __name__ == "__main__":
    d, args = db.connect(), sys.argv[1:]
    n = int(args[args.index("--n") + 1]) if "--n" in args else 200
    if "--notpix" in args:
        run_notpix(d)
    if "--prompts" in args:
        run_prompts(d)
    if "--axes" in args:
        run_axes(d, n)
    if "--damaged" in args:
        run_damaged(d, n)
    if not set(args) & {"--notpix", "--prompts", "--axes", "--damaged"}:
        print(__doc__)
