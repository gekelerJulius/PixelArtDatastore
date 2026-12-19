# stat_gap is the worst of ten pixel statistics (pad.gen.evaluate.STATS), so a read that moves it says nothing of
# which. This prints every statistic's gap (draws' median minus the reals', in reals' IQR) for scene-read dumps.
# usage: stat_gap_read.py draws_*.pkl
import pickle
import sys

from pad.gen.evaluate import STATS, Reference

ref = None
print("dump".ljust(28) + "".join(f"{s:>12}" for s in STATS))
for p in sys.argv[1:]:
    d = pickle.load(open(p, "rb"))
    ref = ref or Reference(d["real"])
    g = ref.gap(d["draw"])
    print(p.split("scene_")[-1][:-4].ljust(28) + "".join(f"{g[s]:>+12.3f}" for s in STATS), flush=True)
