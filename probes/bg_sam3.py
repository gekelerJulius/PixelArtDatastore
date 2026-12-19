"""SAM 3 concept prompts on the judged bg cards. Each prompt is its own query,
so a pixel can be both 'sky' and 'background'. GPU. Writes <dir>/sam.npy (§ 14fg)."""
import json, sys, time
import numpy as np, torch
from pad import db as D, bg, caption
from transformers import Sam3Model, Sam3Processor

S = sys.argv[1]
PROMPTS = ["background", "sky", "grass", "ground", "water", "wall", "floor", "clouds"]
c = D.connect()
rows = c.execute("""SELECT v.image_id, v.ok, f.value, i.clean_path, i.was_lossy
    FROM verdicts v JOIN image_facts f ON f.image_id=v.image_id AND f.attr='bg:card'
    JOIN images i ON i.id=v.image_id WHERE v.model='bg'""").fetchall()
rows = [r for r in rows if json.loads(r[2])["kind"] != "alpha"]

model = Sam3Model.from_pretrained("facebook/sam3", torch_dtype=torch.float16).cuda().eval()
proc = Sam3Processor.from_pretrained("facebook/sam3")
with torch.no_grad():
    tin = {p: proc(text=p, return_tensors="pt").to("cuda") for p in PROMPTS}

out, tv, tt = {}, 0.0, 0.0
for n, (i, ok, v, p, lossy) in enumerate(rows):
    a = bg.open_rgba(p)
    kind, col, mask = bg.detect(a, bool(lossy))
    im = caption.prepare(p)
    rec = {"ok": bool(ok), "kind": kind, "det": mask}
    with torch.no_grad():
        t0 = time.time()
        inp = proc(images=im, return_tensors="pt").to("cuda")
        ve = model.get_vision_features(pixel_values=inp.pixel_values.half())
        torch.cuda.synchronize(); tv += time.time() - t0; t0 = time.time()
        for pr in PROMPTS:
            o = model(vision_embeds=ve, **tin[pr])
            res = proc.post_process_instance_segmentation(
                o, threshold=0.5, mask_threshold=0.5, target_sizes=[a.shape[:2]])[0]
            m = res["masks"].any(0).cpu().numpy() if len(res["masks"]) else np.zeros(a.shape[:2], bool)
            sem = torch.nn.functional.interpolate(o.semantic_seg.float(), size=a.shape[:2], mode="area")
            rec[pr] = m
            rec[pr + ":sem"] = sem[0, 0].sigmoid().cpu().numpy() > 0.5
            rec[pr + ":score"] = float(res["scores"].max()) if len(res["scores"]) else 0.0
        torch.cuda.synchronize(); tt += time.time() - t0
    out[i] = rec
    print(n, i, f"vision {tv/(n+1):.3f}s text {tt/(n+1):.3f}s", {q: round(rec[q + ':score'], 2) for q in PROMPTS}, flush=True)
np.save(f"{S}/sam.npy", out, allow_pickle=True)
