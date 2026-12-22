"""Where `caption-wd-tagger`'s time goes, one half at a time (todo/138,
docs/measured/throughput.md § 14hq).

The stage ran 41 img/s with the card at 70% against a forward of 58. This
times each thing its loop does on the same 1,600 pending rows, alone: the
decode (`caption.prepare`), the tagger's `prep` on one thread and on three,
the forward on a tensor already on the card, the copy to the card three ways,
and then the whole of `caption.tagger` over images already in memory. It
reads paths and writes nothing.

    systemctl --user stop pad-pipeline.scope
    .venv/bin/python -m probes.wd_split
"""
import itertools
import subprocess
import threading
import time

import torch

from pad import caption, pg, pipeline, util
from pad.db import connect

N, B = 1600, 32


def smi():
    got = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,power.draw",
                          "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
    return [float(x) for x in got.split(",")]


def cell(label, fn, n=N):
    """Run fn(), print n/second with the card's mean utilisation beside it."""
    g, stop = [], threading.Event()
    threading.Thread(target=lambda: [g.append(smi()) for _ in iter(lambda: stop.wait(0.5), True)],
                     daemon=True).start()
    t0 = time.monotonic()
    out = fn()
    torch.cuda.synchronize()
    dt = time.monotonic() - t0
    stop.set()
    u, w = (sum(x[i] for x in g) / len(g) for i in (0, 1)) if g else (0, 0)
    print(f"{label:44s} {n / dt:7.1f} img/s  {dt:6.2f}s | gpu {u:3.0f}% {w:3.0f}W", flush=True)
    return out


def main():
    db = connect()
    paths = [r[0] for r in db.execute(
        "SELECT COALESCE(clean_path, path) FROM images i WHERE "
        + pg.pending("caption-wd-tagger") + " AND " + pipeline.GATE
        + f" ORDER BY {pipeline.BY_PIXEL}, i.id LIMIT {N}").fetchall()]
    db.rollback()
    ims = cell("prepare, 4 threads", lambda: list(util.tmap(caption.prepare, paths, workers=4)))
    ims = [im for im in ims if im is not None][:N // B * B]
    n = len(ims)
    # the model, its transform and the stage's own prep, lifted out of the
    # generator by running it over one batch with tmap watched
    seen = {}
    real = caption.tmap

    def spy(fn, items, workers=4, ahead=2):
        seen["prep"] = fn
        return real(fn, items, workers=workers, ahead=ahead)
    caption.tmap = spy
    list(caption.tagger(iter(ims[:B])))            # load + compile
    caption.tmap = real
    prep = seen["prep"]
    model = caption._load("SmilingWolf/wd-eva02-large-tagger-v3", None)[0]
    chunks = list(map(list, itertools.batched(ims, B)))

    xs = cell("prep, 1 thread", lambda: [prep(c) for c in chunks], n)
    cell("prep, 3 threads", lambda: list(util.tmap(prep, chunks, workers=3)), n)
    cell("prep, 6 threads", lambda: list(util.tmap(prep, chunks, workers=6)), n)
    xs = [x for x, *_ in xs]
    print("prep hands over", xs[0].dtype, tuple(xs[0].shape), "pinned" if xs[0].is_pinned() else "pageable")

    def fwd(batches, to):
        with torch.inference_mode():
            for x in batches:
                torch.sigmoid(model(to(x))).float().cpu()
    on = xs[0].to(caption.DEVICE, torch.half)
    cell("forward, tensor on the card", lambda: fwd([on] * len(xs), lambda x: x), n)
    cell("copy fp32 pageable + forward", lambda: fwd(xs, lambda x: x.to(caption.DEVICE, torch.half)), n)
    half = [x.half() for x in xs]
    cell("copy fp16 pageable + forward", lambda: fwd(half, lambda x: x.to(caption.DEVICE)), n)
    pin = [x.pin_memory() for x in half]
    cell("copy fp16 pinned + forward", lambda: fwd(pin, lambda x: x.to(caption.DEVICE, non_blocking=True)), n)

    cell("tagger(), images in memory", lambda: sum(1 for _ in caption.tagger(iter(ims))), n)
    # ...and as the stage feeds it: decode read ahead by run()'s own tmap
    for ahead in (2, 16):
        def stream():
            yield from (im for im in util.tmap(caption.prepare, paths, workers=4, ahead=ahead)
                        if im is not None)
        cell(f"tagger(), prepare read ahead {4 * ahead}",
             lambda: sum(1 for _ in caption.tagger(stream())), n)


if __name__ == "__main__":
    main()
