"""qwen3-vl's arm of the blind sample. Prints throughput only - the answers go
to a file unread, because the third answerer is reading this terminal."""
import json, sys, time
from pad import util
from pad.caption import PARALLEL
sys.path.insert(0, "scratchpad")
from qwenattrs import ask

cards = json.load(open("probes/blind_sample.json"))


def go(c):
    try:
        return c["card"], ask(c["path"])
    except Exception as e:
        return c["card"], {"error": repr(e)}


t = time.time()
out = dict(util.tmap(go, cards, workers=PARALLEL))
dt = time.time() - t
json.dump(out, open("probes/blind_qwen.json", "w"), indent=1)
print(f"{len(out)} images in {dt:.1f}s = {len(out)/dt*60:.1f} img/min "
      f"({PARALLEL} in flight); errors "
      f"{sum('error' in v for v in out.values())}")
