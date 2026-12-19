"""BiRefNet and ToonOut on the judged bg cards: does a learned foreground fix
what the border rule gets wrong? GPU, fp16. Writes <dir>/sal.npy (§ 14fg)."""
import json, sys, time
import numpy as np, torch
from PIL import Image
from pad import db as D, bg, caption

S = sys.argv[1]
torch.set_num_threads(12)
c = D.connect()
rows = c.execute("""SELECT v.image_id, v.ok, f.value, i.clean_path, i.was_lossy
    FROM verdicts v JOIN image_facts f ON f.image_id=v.image_id AND f.attr='bg:card'
    JOIN images i ON i.id=v.image_id WHERE v.model='bg'""").fetchall()
rows = [r for r in rows if json.loads(r[2])["kind"] != "alpha"]

from transformers import AutoModelForImageSegmentation
from huggingface_hub import hf_hub_download
m = AutoModelForImageSegmentation.from_pretrained("ZhengPeng7/BiRefNet", trust_remote_code=True).float().eval()
models = {"birefnet": m}
m2 = AutoModelForImageSegmentation.from_pretrained("ZhengPeng7/BiRefNet", trust_remote_code=True).float().eval()
sd = torch.load(hf_hub_download("joelseytre/toonout", "birefnet_finetuned_toonout.pth"), map_location="cpu")
sd = {k.replace("module.", "").replace("_orig_mod.", "").replace("squeeze_0.", "squeeze_module.0."): v for k, v in sd.items()}
print("toonout load:", m2.load_state_dict(sd, strict=True), flush=True)
models["toonout"] = m2.float()
for k in models: models[k] = models[k].cuda().half()

mean = torch.tensor([0.485, 0.456, 0.406])[:, None, None]
std = torch.tensor([0.229, 0.224, 0.225])[:, None, None]
out, t = {}, {k: 0.0 for k in models}
for n, (i, ok, v, p, lossy) in enumerate(rows):
    a = bg.open_rgba(p)
    kind, col, mask = bg.detect(a, bool(lossy))
    im = caption.prepare(p).resize((1024, 1024), Image.BILINEAR)  # the model's own resize
    x = ((torch.from_numpy(np.asarray(im)).permute(2, 0, 1).float() / 255 - mean) / std)[None]
    rec = {"ok": bool(ok), "kind": kind, "det": mask}
    for name, mod in models.items():
        t0 = time.time()
        with torch.no_grad():
            pr = mod(x.cuda().half())[-1].sigmoid().float().cpu()
            torch.cuda.synchronize()
        t[name] += time.time() - t0
        pr = torch.nn.functional.interpolate(pr, size=a.shape[:2], mode="area")[0, 0].numpy()
        rec[name] = pr
    out[i] = rec
    print(n, i, {k: round(v / (n + 1), 2) for k, v in t.items()}, flush=True)
np.save(f"{S}/sal.npy", out, allow_pickle=True)
