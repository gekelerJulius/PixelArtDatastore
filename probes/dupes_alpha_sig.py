"""Do suspected-duplicate pairs become proved copies/recolours once RGB under
alpha=0 is zeroed before signing? Read-only."""
import numpy as np
from PIL import Image

from pad import db as dbm
from pad.util import imap
from pad.variants import signature_of

def sig(p):
    with Image.open(p) as im:
        a = np.array(im.convert("RGBA"))
    t = a[..., 3] == 0
    raw = signature_of(a)
    a[t] = 0
    return raw, signature_of(a), bool(t.any())


def job(r):
    try:
        return sig(r[2]), sig(r[3])
    except Exception:
        return None


if __name__ == '__main__':
    d = dbm.connect()
    pairs = d.execute("""SELECT e.a_id, e.b_id, coalesce(a.clean_path,a.path), coalesce(b.clean_path,b.path)
      FROM dupe_edges e JOIN images a ON a.id=e.a_id JOIN images b ON b.id=e.b_id
     WHERE a.state='live' AND b.state='live' AND a.shape_sha <> b.shape_sha
       AND a.shape_sha <> '' AND b.shape_sha <> ''
     ORDER BY random() LIMIT 6000""").fetchall()
    n = alpha = copy = rec = 0
    for out in imap(job, [tuple(r) for r in pairs], chunksize=16):
        if out is None:
            continue
        (ra, ma, ta), (rb, mb, tb) = out
        n += 1
        alpha += ta or tb
        copy += ma[0] == mb[0]
        rec += ma[1] == mb[1] and ma[1] != ""
    print(f"pairs {n}  with transparency {alpha}  masked-equal pix {copy}  masked-equal shape {rec}")
