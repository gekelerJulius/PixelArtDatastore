"""Paired held-card comparisons between decodes: McNemar exact + bootstrap CI of the difference."""
import json, sys, glob
import numpy as np
from scipy.stats import binomtest
L = {k: json.load(open(glob.glob(f"scratchpad/{k}/best/*/held_decodes.json")[0])) for k in ("obj_eomt_tree", "obj_eomt_nopseudo", "obj_m2f_cards5")}
fair = set(map(str, L["obj_m2f_cards5"]["fair"]))
def cmp(a, b):
    (ka, da), (kb, db) = a, b
    A, B = L[ka]["per"][da], L[kb]["per"][db]
    for name, ids in (("held", sorted(A)), ("fair", sorted(i for i in A if i in fair))):
        x = np.array([A[i] - B[i] for i in ids])
        w, l = (x > 0).sum(), (x < 0).sum()
        p = binomtest(w, w + l).pvalue if w + l else 1
        bs = np.random.default_rng(0).choice(x, (10000, len(x))).sum(1)
        lo, hi = np.percentile(bs, [2.5, 97.5])
        print(f"{ka}:{da} vs {kb}:{db} {name}: {x.sum():+d} cards (wins {w}, losses {l}), 95% [{lo:+.0f}, {hi:+.0f}], McNemar p {p:.3f}")
cmp(("obj_eomt_tree", "960"), ("obj_eomt_tree", "whole"))
cmp(("obj_eomt_nopseudo", "960"), ("obj_eomt_nopseudo", "whole"))
cmp(("obj_eomt_nopseudo", "1280"), ("obj_eomt_nopseudo", "whole"))
cmp(("obj_eomt_nopseudo", "960"), ("obj_m2f_cards5", "whole"))
cmp(("obj_eomt_nopseudo", "1280"), ("obj_m2f_cards5", "whole"))
