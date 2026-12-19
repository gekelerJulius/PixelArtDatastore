"""SigLIP C2ST of bench256 fakes on random subsets of the drawn 192 at n = 64 and 128. AUC that climbs with n is critic
power, and AUC that holds is the gap (docs/generation/past-ddo.md § bench256).

    taskset -c 8-19 env -u PYTHONPATH PYTHONPATH=$PWD PAD_DEVICE=cpu .venv/bin/python probes/c2st_power.py \
        scratchpad/iris_palsample/b256_r1_style6_pc pal_p0006_d80
"""
import json, os, sys, subprocess
import numpy as np
src, arm = sys.argv[1], sys.argv[2]
ids = json.load(open("scratchpad/matched256/real_ids.json"))
V = np.load(f"{src}/vecs.npz")[arm]
rng = np.random.default_rng(0)
for n in (64, 128):
    for rep in range(3):
        k = np.sort(rng.choice(np.arange(64, 256), n, replace=False)) if n < 192 else np.arange(64, 256)
        out = f"scratchpad/c2st_power/{n}_{rep}"; os.makedirs(out, exist_ok=True)
        np.savez(f"{out}/vecs.npz", **{arm: V[k]}); json.dump([ids[i] for i in k], open(f"{out}/real_ids.json", "w"))
        r = subprocess.run([sys.executable, "probes/c2st.py", "--siglip", f"{out}/vecs.npz", arm], capture_output=True, text=True,
                           env={**os.environ, "C2ST_REAL": f"{out}/real_ids.json"})
        print(n, rep, [l for l in r.stdout.splitlines() if "AUC" in l], flush=True)
