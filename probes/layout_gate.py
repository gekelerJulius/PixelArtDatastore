"""A small pretrained model as the student's layout stage: the kill-gate (todo 174, 2026-10-27).

Iris's draws renoised to t 0.6 and finished by w3 score KID 0.049 against w3's own 0.172 (time-budget.md), so
the student's low-t half is close to sufficient and its high-t layout is the gap. Neither Iris targets nor 2x depth
put that layout into the student, which never sees anything but 1.36M pixel-art images. A model pretrained on
general images already has objects. This asks whether a 0.6B one, untuned, lays out well enough for w3 to finish.

The draw is made on sana_ft.canvas: an integer multiple k of the native size, at the 32 px grid size above it, then
cropped back and divided by k with BOX - exact for a draw that holds a k-pixel grid, which is what sana_ft teaches.
LAYOUT_LORA=OUT/best.pt draws with sana_ft's adapter.

    env PYTHONPATH=. .venv/bin/python -m probes.layout_gate OUT_DIR    # OUT_DIR/samples.npz, key "ims"
"""
import json
import os
import sys
import time

import numpy as np

LORA = os.environ.get("LAYOUT_LORA", "")
# LAYOUT_PROMPTS=student's DUMP_ROWS list ([k, id, caption, h, w]): samples.npz then carries the row ids beside ims,
# DUO_START's input. Encoded and drawn in chunks: one Gemma embedding pair is ~2.7 MB, so 2k of them held at once is 5 GB
PROMPTS = os.environ.get("LAYOUT_PROMPTS", "")
CHUNK = 256
STEPS, CFG = int(os.environ.get("LAYOUT_STEPS", "20")), float(os.environ.get("LAYOUT_CFG", "4.5"))


def main(out):
    import torch
    from PIL import Image

    from pad import util
    from probes import sana_ft
    torch.set_float32_matmul_precision("high")
    dev = util.device(fallback=False)
    pipe = sana_ft.load(dev, train=False)
    if LORA:
        sana_ft.set_lora(pipe, LORA)
    else:
        pipe.transformer.disable_adapters()
    rows = json.load(open(PROMPTS)) if PROMPTS else None
    prompts = [r[2:] for r in rows] if rows else json.load(open("scratchpad/scene128/prompts.json"))
    import inspect

    from diffusers import SanaPipeline
    chi = inspect.signature(SanaPipeline.__call__).parameters["complex_human_instruction"].default
    ims, t0 = [], time.time()
    for k, (cap, h, w) in enumerate(prompts):
        if k % CHUNK == 0:
            pipe.text_encoder.to(dev)
            with torch.no_grad():
                embs = [pipe.encode_prompt(c, do_classifier_free_guidance=True, device=dev, max_sequence_length=300,
                                           complex_human_instruction=chi) for c, _, _ in prompts[k:k + CHUNK]]
            # Gemma's 5 GB beside a 1024 canvas's fp32 decode ran the card out of memory
            pipe.text_encoder.to("cpu")
            torch.cuda.empty_cache()
        f, _, _ = sana_ft.canvas(h, w)
        H, W = sana_ft.ceil_grid(h * f), sana_ft.ceil_grid(w * f)
        g = torch.Generator(dev).manual_seed(k)
        e, m, ne, nm = embs[k % CHUNK]
        im = pipe(prompt_embeds=e, prompt_attention_mask=m, negative_prompt_embeds=ne, negative_prompt_attention_mask=nm, negative_prompt=None,
                  height=H, width=W, num_inference_steps=STEPS, guidance_scale=CFG, generator=g,
                  use_resolution_binning=False).images[0]
        t, l = (H - h * f) // 2, (W - w * f) // 2
        ims.append(np.asarray(im.convert("RGB").crop((l, t, l + w * f, t + h * f)).resize((w, h), Image.BOX)))
        if k % 16 == 15:
            print(f"layout {k + 1}/{len(prompts)} {(time.time() - t0) / (k + 1):.2f} s each", flush=True)
    os.makedirs(out, exist_ok=True)
    extra = {"ids": np.array([r[1] for r in rows])} if rows else {}
    np.savez(f"{out}/samples.npz", ims=np.array(ims + [None], object)[:-1], **extra)


if __name__ == "__main__":
    main(sys.argv[1])
