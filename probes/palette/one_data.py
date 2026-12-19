"""G0 of the one model: data v3 (part 37, todo/219). Every gated lossless live image whose long side is at most WHOLE
px, whole; and up to NWIN windows of WHOLE x WHOLE from each larger one (long side at most MAXS), each with its
place. A row is exact: its opaque pixels' own colours (at most 64, sorted by pixel count, so slot 0 is the
commonest) and an index map where CLEAR marks a transparent pixel (alpha < 128) instead of a key colour. An
opaque image's stand-in for transparency is CLEAR too: `pad.bg.detect`'s baked-in checker always, its flat canvas
fill (border-connected, part 14fg) when the image is not a scene (images.scene_p < SCENE; a flat sky is content). Rows with
more than 64 colours are dropped and counted. The text is the store's SigLIP2 image vector of the source image
(emb_image); plan codes and caption text vectors are later passes on the card.

    CUDA_VISIBLE_DEVICES= taskset -c 8-19 env -u PYTHONPATH .venv/bin/python probes/palette/one_data.py [--sample 400]

Writes scratchpad/v3: ids, kind (0 whole, 1 window), place (top, left, h, w of the source, px), taste (NaN none),
held (about 0.1% of source images, by id hash: the new bench comes from them), pals (n, 64, 3) uint8, npal,
index (offset, length, h, w), maps.bin (zlib uint8 maps), sig (n, 1152) fp16.
"""
import argparse
import os
import sys
import time
import zlib
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path[:0] = ["."]
OUT, WHOLE, NWIN, MAXS, K, CLEAR = "scratchpad/v3", 128, 4, 2048, 64, 64
SCENE = 0.5  # images.scene_p at or over this keeps its flat fill as content


def held(i):
    """about 1 in 1000 source images, the same on every build (Knuth's multiplicative hash of the id)"""
    return (int(i) * 2654435761 % 2 ** 32) < 2 ** 32 // 1000


def one(job):
    """(id, path, scene_p) -> (rows, stats): rows a list of (zlib map, h, w, palette (64, 3) uint8, k, place (4,))"""
    from PIL import Image
    from pad import bg
    i, path, sp = job
    try:
        a = np.asarray(Image.open(path).convert("RGBA"))
    except Exception:  # noqa: BLE001  (an unreadable file is no rows, counted)
        return [], {"unreadable": 1}
    H, W = a.shape[:2]
    st = {"semi": int(((a[..., 3] > 0) & (a[..., 3] < 255)).sum()), "px": H * W,
          "clear_img": int((a[..., 3] < 128).any())}
    clear = a[..., 3] < 128
    if not clear.any():
        kind, _, fill = bg.detect(a)
        if kind == "checker" or (kind == "flat" and sp is not None and sp < SCENE):
            clear, st[f"fill_{kind}"] = fill, 1
        elif kind == "flat":
            st["fill_kept"] = 1
    if max(H, W) <= WHOLE:
        crops = [(0, 0, H, W)]
    else:
        rng = np.random.default_rng(int(i))
        ch, cw = min(H, WHOLE), min(W, WHOLE)
        crops = [(int(rng.integers(0, H - ch + 1)), int(rng.integers(0, W - cw + 1)), ch, cw) for _ in range(NWIN)]
    rows = []
    for y, x, ch, cw in crops:
        c = a[y:y + ch, x:x + cw]
        op = ~clear[y:y + ch, x:x + cw]
        if not op.any():
            st["all_clear"] = st.get("all_clear", 0) + 1
            continue
        key = c[..., :3].reshape(-1, 3).astype(np.int32) @ np.array([65536, 256, 1], np.int32)
        u, inv, cnt = np.unique(key[op.ravel()], return_inverse=True, return_counts=True)
        st.setdefault("ncol", []).append(len(u))
        if len(u) > K:
            kk = "over64_whole" if len(crops) == 1 and (H, W) == (ch, cw) else "over64_win"
            st[kk] = st.get(kk, 0) + 1
            continue
        rank = np.empty(len(u), np.int64)
        rank[np.argsort(-cnt, kind="stable")] = np.arange(len(u))
        m = np.full(ch * cw, CLEAR, np.uint8)
        m[op.ravel()] = rank[inv.ravel()]
        pal = np.zeros((K, 3), np.uint8)
        pal[rank] = np.stack([u >> 16, u >> 8 & 255, u & 255], 1)
        rows.append((zlib.compress(m.tobytes(), 6), ch, cw, pal, len(u), (y, x, H, W)))
    return rows, st


def decode(blob, h, w, pal):
    """-> (h, w, 4) uint8 RGBA: the round trip"""
    m = np.frombuffer(zlib.decompress(blob), np.uint8).reshape(h, w)
    out = np.zeros((h, w, 4), np.uint8)
    out[..., :3] = pal[m.clip(max=K - 1)]
    out[..., 3] = np.where(m == CLEAR, 0, 255)
    return out


def sheet(sub, out, k1, k2, path, n=48):
    """before | after for the sampled images whose stats carry k1 or k2: CLEAR shown as a checker"""
    from PIL import Image
    tiles = []
    for (i, p_, *_), (rows, st) in zip(sub, out):
        if not rows or not (st.get(k1) or (k2 and st.get(k2))) or len(tiles) >= n:
            continue
        blob, h, w, pal, k, (y, x, H, W) = rows[0]
        a = np.asarray(Image.open(p_).convert("RGBA"))[y:y + h, x:x + w, :3]
        r = decode(blob, h, w, pal)
        chk = np.where(((np.arange(h)[:, None] // 4 + np.arange(w)[None] // 4) % 2)[..., None], 200, 140)
        after = np.where(r[..., 3:] > 0, r[..., :3], chk).astype(np.uint8)
        t = np.full((WHOLE, 2 * WHOLE + 4, 3), 255, np.uint8)
        t[:h, :w], t[:h, WHOLE + 4:WHOLE + 4 + w] = a, after
        tiles.append(np.pad(t, ((2, 2), (2, 2), (0, 0)), constant_values=0))
    if not tiles:
        return
    tiles += [np.zeros_like(tiles[0])] * (-len(tiles) % 4)
    g = np.concatenate([np.concatenate(tiles[j:j + 4], 1) for j in range(0, len(tiles), 4)], 0)
    Image.fromarray(g).resize((g.shape[1] * 2, g.shape[0] * 2), Image.NEAREST).save(path)
    print(f"  sheet: {path} ({len(tiles)} images)", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--sample", type=int, default=0, help="time this many random source images and stop (the kill-gate)")
    args = ap.parse_args()
    from pad import db, dupes, pg
    conn = db.connect()
    BASE = (f"i.state = 'live' AND {pg.gate_sql()} AND i.was_lossy = false AND i.clean_path IS NOT NULL "
            f"AND least(i.native_w, i.native_h) >= 16 AND greatest(i.native_w, i.native_h) <= {MAXS}")
    rs = [tuple(r) for r in conn.execute(f"""SELECT i.id, i.clean_path, greatest(i.native_w, i.native_h), f.conf,
        i.scene_p
        FROM images i LEFT JOIN image_facts f ON f.image_id = i.id AND f.attr = 'pref_pred'
        WHERE {BASE} ORDER BY i.id""").fetchall()]
    L = np.array([r[2] for r in rs])
    print(f"{len(rs)} source images: {(L <= WHOLE).sum()} whole (<= {WHOLE} px), {(L > WHOLE).sum()} larger "
          f"(up to {NWIN} windows each); {sum(held(r[0]) for r in rs)} held", flush=True)
    if args.sample:
        sub = [rs[j] for j in np.random.default_rng(0).choice(len(rs), args.sample, replace=False)]
        t0 = time.time()
        with ProcessPoolExecutor(12) as ex:
            out = list(ex.map(one, [(r[0], r[1], r[4]) for r in sub], chunksize=4))
        dt = time.time() - t0
        rows = [x for o, _ in out for x in o]
        st = {k: sum(s.get(k, 0) for _, s in out) for k in ("unreadable", "over64_whole", "over64_win", "all_clear", "semi", "px",
                                                        "clear_img", "fill_flat", "fill_checker", "fill_kept")}
        for blob, h, w, pal, k, (y, x, H, W) in rows[:50]:  # the round trip on a few: the map and palette give back
            assert decode(blob, h, w, pal).shape == (h, w, 4)  # what one() saw (exact by construction)
        sheet(sub, out, "fill_flat", "fill_checker", f"{OUT}_sample_clear.png")
        sheet(sub, out, "fill_kept", None, f"{OUT}_sample_kept.png")
        ks = np.array([r[4] for r in rows])
        nc = np.array([c for _, s_ in out for c in s_.get("ncol", [])])
        print("  colours a crop, before the cap: share <= 32 / 64 / 128 / 256: " + " / ".join(
            f"{(nc <= c).mean():.1%}" for c in (32, 64, 128, 256)) + f"; p99 {np.percentile(nc, 99):.0f}", flush=True)
        whole = np.array([r[5][2] <= WHOLE and r[5][3] <= WHOLE for r in rows])
        cl = np.array([(np.frombuffer(zlib.decompress(r[0]), np.uint8) == CLEAR).mean() for r in rows])
        print(f"{len(sub) / dt:.1f} images/s -> {len(rs) / (len(sub) / dt) / 3600:.1f} h; {len(rows)} rows "
              f"({whole.sum()} whole, {(~whole).sum()} windows) -> about {len(rows) / len(sub) * len(rs) / 1e6:.2f}M rows, "
              f"{np.mean([len(r[0]) for r in rows]) * len(rows) / len(sub) * len(rs) / 1e9:.1f} GB of maps", flush=True)
        print(f"  dropped: unreadable {st['unreadable']}, over 64 colours {st['over64_whole']} whole and {st['over64_win']} windows of {sum(
            1 if r[2] <= WHOLE else NWIN for r in sub)}, all clear "
              f"{st['all_clear']}; images with transparency {st['clear_img'] / len(sub):.1%}, opaque with a stand-in fill made clear "
              f"{st['fill_flat'] / len(sub):.1%} flat + {st['fill_checker'] / len(sub):.1%} checker, flat fill kept (a scene) "
              f"{st['fill_kept'] / len(sub):.1%}, semi-transparent pixels "
              f"{st['semi'] / max(st['px'], 1):.3%}", flush=True)
        print(f"  colours a row p10/p50/p90 {np.percentile(ks, [10, 50, 90]).astype(int)}; clear share of a row "
              f"(rows with any) {cl[cl > 0].mean():.2f} in {(cl > 0).mean():.1%} of rows", flush=True)
        return
    os.makedirs(OUT, exist_ok=True)
    n_est = int(len(rs) * 2.5)  # grown if short; cut to n at the end
    pals = np.zeros((n_est, K, 3), np.uint8)
    meta = np.zeros((n_est, 9), np.int64)  # src row, offset, length, h, w, place y, x, H, W
    npal = np.zeros(n_est, np.uint8)
    n, off, t0, drop = 0, 0, time.time(), {}
    with open(f"{OUT}/maps.bin", "wb") as fh, ProcessPoolExecutor(12) as ex:  # ponytail: not resumable
        for j, (rows, st) in enumerate(ex.map(one, [(r[0], r[1], r[4]) for r in rs], chunksize=32)):
            for k_ in ("unreadable", "over64_whole", "over64_win", "all_clear"):
                drop[k_] = drop.get(k_, 0) + st.get(k_, 0)
            for blob, h, w, pal, k, pl in rows:
                if n == len(pals):
                    pals, meta, npal = (np.concatenate([x, np.zeros_like(x[:len(x) // 2])]) for x in (pals, meta, npal))
                fh.write(blob)
                pals[n], npal[n], meta[n] = pal, k, (j, off, len(blob), h, w, *pl)
                off += len(blob)
                n += 1
            if j % 100000 == 0:
                print(f"{j}/{len(rs)} images, {n} rows, {time.time() - t0:.0f}s, {off / 1e9:.1f} GB, dropped {drop}",
                      flush=True)
    src = meta[:n, 0]
    ids = np.array([r[0] for r in rs], np.int64)
    np.save(f"{OUT}/ids.npy", ids[src])
    np.save(f"{OUT}/kind.npy", (L[src] > WHOLE).astype(np.uint8))
    np.save(f"{OUT}/place.npy", meta[:n, 5:].astype(np.int32))
    np.save(f"{OUT}/taste.npy", np.array([np.nan if r[3] is None else r[3] for r in rs], np.float32)[src])
    np.save(f"{OUT}/held.npy", np.array([held(i) for i in ids])[src])
    np.save(f"{OUT}/pals.npy", pals[:n])
    np.save(f"{OUT}/npal.npy", npal[:n])
    np.save(f"{OUT}/index.npy", meta[:n, 1:5])
    print(f"maps done: {n} rows from {len(rs)} images, {off / 1e9:.1f} GB, dropped {drop}, {time.time() - t0:.0f}s",
          flush=True)
    vid, V = dupes.vectors(conn, device="cpu", where=f"image_id IN (SELECT i.id FROM images i WHERE {BASE})")
    pos = {int(i): k for k, i in enumerate(vid)}
    sig = np.lib.format.open_memmap(f"{OUT}/sig.npy", "w+", np.float16, (n, V.shape[1]))
    has = np.zeros(n, bool)
    for r, i in enumerate(ids[src]):
        if (k := pos.get(int(i))) is not None:
            sig[r], has[r] = V[k].numpy(), True
    sig.flush()
    np.save(f"{OUT}/has_sig.npy", has)
    print(f"v3 done: SigLIP2 vector on {has.mean():.1%} of rows", flush=True)


if __name__ == "__main__":
    main()
