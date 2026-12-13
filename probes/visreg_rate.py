"""Entry 98: step-0070600.pt embed rate on 100,000 evenly spaced cached rows.

    ./gpu-job.sh visreg-rate env PYTHONPATH=$PWD .venv/bin/python -u probes/visreg_rate.py

Read nvidia-smi beside it; 2026-09-26: 2,208 img/s at 98-100%, 193-199 W, 2.8 GB.
"""
import time, numpy as np
from pad import visreg, viscache
cache = viscache.Cache()
rows = np.flatnonzero(cache.hw[:, 0] > 0)
rows = rows[::len(rows) // 100_000][:100_000]
model, dev = visreg.load(viscache.STORE / "visreg/runs/main/step-0070600.pt")
visreg.vectors(model, dev, cache, rows[:5000])   # warm
t = time.time()
D = visreg.vectors(model, dev, cache, rows)
dt = time.time() - t
print(f"RATE {len(rows):,} in {dt:.0f}s = {len(rows)/dt:.0f} img/s, finite {np.isfinite(D).all()}", flush=True)
