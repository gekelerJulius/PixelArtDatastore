"""Entry 22's gate: what does one `embed-image` pass over the corpus cost?

Nothing in docs/ records an `embed-image` rate, so "re-embed emb_image" was an
unbounded commitment on 845,414 rows. The entry's own instruction is to measure
the first chunk before running the pass; this is that, done without deleting
anything - the images already have vectors, and only the encoder is timed, so
the number is available before the irreversible half.

The first 512 images are discarded: they carry the model load and CUDA warmup,
and at ~50 img/s that is otherwise a third of a short run's wall clock.
"""
import sys, time
sys.path.insert(0, ".")
from pad import db, embed

N = int(sys.argv[1]) if len(sys.argv) > 1 else 3000
d = db.connect()
paths = [r[0] for r in d.execute(
    "SELECT COALESCE(clean_path, path) FROM images WHERE clean_path IS NOT NULL"
    f" AND id IN (SELECT image_id FROM emb_image) LIMIT {N}")]
import subprocess, threading
print(f"timing {len(paths)} images through siglip2, no writes on {embed.DEVICE}",
      flush=True)
# CLAUDE.md: a rate is not a measurement without the card beside it. Sampled on
# a thread rather than read once at the end, because the interesting failure -
# a stage that owns the card and does not saturate it - is invisible in a
# single reading taken after the work has stopped.
util = []
stop = threading.Event()
def watch():
    while not stop.wait(1.0):
        out = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,power.draw",
                              "--format=csv,noheader,nounits"],
                             capture_output=True, text=True).stdout.strip()
        if out:
            u, w = out.split(", ")
            util.append((float(u), float(w)))
threading.Thread(target=watch, daemon=True).start()
n = base = 0
t0 = time.time()
# (paths, vecs) per batch, and the paths are the *decodable* ones - counting
# the tuple instead of its first element read 2 an batch and reported 3.4 img/s
# for a card that nvidia-smi said was at 88%.
for got, vecs in embed.image_batches(paths, model_name="siglip2"):
    n += len(got)
    if base == 0 and n >= 512:
        t0, base = time.time(), n
    if n % 512 < 32:
        print(f"  {n} images, {(n - base) / max(time.time() - t0, 1e-9):.1f} img/s",
              flush=True)
stop.set()
r = (n - base) / (time.time() - t0)
print(f"yielded {n} of {len(paths)} paths asked for")
if util:
    print(f"card: {sum(u for u, _ in util) / len(util):.0f}% util, "
          f"{sum(w for _, w in util) / len(util):.0f} W, {len(util)} samples")
total = d.execute("SELECT count(*) FROM emb_image").fetchone()[0]
print(f"warm rate {r:.1f} img/s over {n - base} images")
print(f"emb_image is {total} rows -> {total / r / 3600:.2f} h for a full re-embed")
