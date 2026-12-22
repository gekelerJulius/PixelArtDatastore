"""Measured dither share of DUO draws against the prompts' reals by hour (TODO 180): is the fading
style rho the draws dropping dither, or dithering everything?"""
import json, pickle, numpy as np
from pathlib import Path
from PIL import Image
from scipy.stats import spearmanr
from probes.iris_caption import style, DITHER
B = "scratchpad/scene128"
want = json.loads(Path(f"{B}/real_ids.json").read_text())
got = pickle.load(open(f"{B}/style.pkl", "rb"))
rd = np.array([got[i][0] for i in want])
print(f"real  dither p50 {np.median(rd):.4f}  share>{DITHER} {np.mean(rd>DITHER):.2f}")
for h in (17, 18, 19, 20):
    P = Path(f"scratchpad/iris_palsample/s128_duo_{h}h_retr_c3s6")
    fd = np.array([style(np.asarray(Image.open(P / f"pal_{k:03d}.png").convert("RGB")))[0] for k in range(len(want))])
    m = rd > DITHER
    print(f"h{h}  p50 {np.median(fd):.4f}  share>{DITHER} {np.mean(fd>DITHER):.2f}  on dithered prompts p50 {np.median(fd[m]):.4f}  others {np.median(fd[~m]):.4f}  rho {spearmanr(fd, rd)[0]:+.3f}")
