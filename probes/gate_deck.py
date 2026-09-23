"""Cards for the arrival gate (`probes/gate_combined.py`): the population it
would judge, which no deck so far has sampled.

Every reject deck to date was drawn from somewhere a model already pointed -
a suspects tier, head77's top, medium's uncertain band - so none of them says
what share of *arrivals* is bad, or what a gate's cut costs there. `uniform`
deals UNIFORM cards uniformly over live embedded rows added in the last
DAYS days: the base rate to within ~+-5 points, an unbiased AUC for every
gate, and the training rows the combined model is otherwise missing.

`bands` is the second deck, dealt from the frozen combined gate
(`probes/gate_combined.py --freeze` writes it): SAMPLE arrivals scored, cut into
BANDS by score percentile around where an auto-reject cut would sit, PER_BAND
cards each, interleaved so a half-answered deck still covers every band. What a
band's answers say is the precision of a cut at its edge - the number the uniform
deck is too thin at the top to give.

Cards land in the reject_suspect deck (`/label?q=suspects`), ahead of its
backlog because the attr is `certify:`; keep / reject / notpix as usual.
"""
import json
import sys

sys.path.insert(0, ".")
from pad import db as dbmod, pg, suspects  # noqa: E402
from probes import gate_combined  # noqa: E402

UNIFORM = 400
DAYS = 14
ATTR = "certify:arrivals:uniform"
SAMPLE = 200_000
BANDS = ((0, 5), (5, 10), (10, 15), (15, 20), (20, 25), (25, 30))   # top-% of arrivals
PER_BAND = 120
BAND_ATTR = "certify:arrivals:band"


def uniform(db, n=UNIFORM, seed="gate1"):
    ids = [i for i, in db.execute(
        "SELECT i.id FROM images i WHERE i.state = 'live' AND i.embedded_at IS NOT NULL"
        f"  AND i.added_at > now() - interval '{DAYS} days'"
        "  AND NOT EXISTS (SELECT 1 FROM verdicts v WHERE v.image_id = i.id"
        "    AND v.model LIKE 'reject%')"
        " ORDER BY md5(i.id::text || ?) LIMIT ?", (seed, n))]
    now = suspects._now()
    db.executemany(pg.FACT, [
        suspects._fact(i, ATTR, json.dumps({"stratum": ATTR, "days": DAYS}),
                       float(k), "siglip2", now) for k, i in enumerate(ids)])
    db.commit()
    print(f"dealt {len(ids)} cards as {ATTR}; /label?q=suspects")


def arrivals(db, n, seed):
    return [i for i, in db.execute(
        "SELECT i.id FROM images i WHERE i.state = 'live' AND i.embedded_at IS NOT NULL"
        f"  AND i.added_at > now() - interval '{DAYS} days'"
        "  AND NOT EXISTS (SELECT 1 FROM verdicts v WHERE v.image_id = i.id"
        "    AND v.model LIKE 'reject%')"
        " ORDER BY md5(i.id::text || ?) LIMIT ?", (seed, n))]


def bands(db, seed="gate2"):
    import joblib
    fz = joblib.load(gate_combined.FROZEN)
    ids = arrivals(db, SAMPLE, seed)
    p = {}
    for k in range(0, len(ids), 20_000):
        p.update(gate_combined.score(db, ids[k:k + 20_000], fz))
        print(f"  scored {len(p):,}/{len(ids):,}", flush=True)
    order = sorted(p, key=lambda i: -p[i])
    now, rows = suspects._now(), []
    for b, (lo, hi) in enumerate(BANDS):
        band = order[len(order) * lo // 100:len(order) * hi // 100]
        pick = band[::max(1, len(band) // PER_BAND)][:PER_BAND]
        print(f"  top {lo}-{hi}%: p {p[band[-1]]:.3f}-{p[band[0]]:.3f}, dealt {len(pick)}")
        rows += [suspects._fact(i, BAND_ATTR, json.dumps(
            {"stratum": f"{BAND_ATTR}:{lo}-{hi}", "p": round(float(p[i]), 4), "days": DAYS}),
            k + b / 10, "siglip2", now) for k, i in enumerate(pick)]
    db.executemany(pg.FACT, rows)
    db.commit()
    print(f"dealt {len(rows)} cards as {BAND_ATTR}; /label?q=suspects")


if __name__ == "__main__":
    bands(dbmod.connect()) if "--bands" in sys.argv else uniform(dbmod.connect())
