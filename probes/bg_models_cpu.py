"""ToonOut and BiRefNet backdrops on every f:bg-answered card, on the CPU (§ 14fg).

    taskset -c 8-19 env PAD_DEVICE=cpu OMP_NUM_THREADS=12 .venv/bin/python probes/bg_models_cpu.py <dir>
"""
import sys, time
import numpy as np
sys.path.insert(0, ".")
from pad import db as d, bg
S = sys.argv[1]
db = d.connect()
rows = db.execute("""SELECT DISTINCT ON (a.image_id) a.image_id, i.clean_path, i.was_lossy
  FROM answers a JOIN images i ON i.id=a.image_id WHERE a.task='f:bg' ORDER BY a.image_id, a.at DESC""").fetchall()
from transformers import AutoModelForImageSegmentation
import torch
torch.set_num_threads(12)
models = {"toonout": bg.toonout().float(),
          "birefnet": AutoModelForImageSegmentation.from_pretrained("ZhengPeng7/BiRefNet", trust_remote_code=True).float().eval()}
out = {}
t0 = time.time()
for n, (i, p, lossy) in enumerate(rows):
    a = bg.open_rgba(p)
    out[i] = {k: bg.subject(m, p, a.shape[:2]) for k, m in models.items()}
    print(n, i, f"{(time.time() - t0) / (n + 1):.1f}s/img", flush=True)
np.save(f"{S}/sal.npy", out, allow_pickle=True)
