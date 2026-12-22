"""Entry 56's unmeasured half: the rate of pulling every frame out of a live GIF.

The entry's plan has two sources: a sheet row read off the kept parent sheet,
and a GIF with `n_frames > 1`, which gives frames and durations directly.
Nothing has priced the second. § 14ea counted 459,069 live animated files and
18,977,937 frames, and a pass that touches every frame is decode-bound, so the
rate is what decides whether entry 56 is a day of CPU or a month.

Two shapes are measured, because the corpus stores the frames in both:
`path` is the original file, which has every frame and its duration;
`clean_path` is the keyframe montage `clean` wrote, whose recorded grid
(`meta.grid`) names the cells, so a sheet cut is the other way in.

Read-only: opens files, decodes one frame at a time, writes nothing.
"""
import argparse
import json
import resource
import time

from PIL import Image

from pad.db import connect


def sample(db, rows: int) -> list:
    """`rows` live animated rows in a random order.

    `md5(id::text)` so the draw is not a run of consecutive ids: the store is
    loaded in source order, so a contiguous block is one artist's upload.
    """
    return db.execute(
        "SELECT id, path, clean_path, n_frames, width, height FROM images"
        " WHERE state = 'live' AND n_frames > 1 AND path IS NOT NULL"
        " ORDER BY md5(id::text) LIMIT ?", (rows,)).fetchall()


def population(db) -> tuple[int, int]:
    r = db.execute("SELECT count(*), coalesce(sum(n_frames), 0) FROM images"
                   " WHERE state = 'live' AND n_frames > 1").fetchone()
    return int(r[0]), int(r[1])


def all_frames(path: str) -> tuple[int, int, int, list]:
    """(frames decoded, pixels, bytes, durations) for one file, one frame at a time.

    `seek` then `convert` is what a frame extractor has to do; holding every
    frame is not an option at 19M frames, so nothing is kept beyond the count.
    """
    with Image.open(path) as im:
        n = getattr(im, "n_frames", 1)
        px = by = 0
        dur = []
        for i in range(n):
            im.seek(i)
            a = im.convert("RGBA")
            by += len(a.tobytes())
            px += a.width * a.height
            dur.append(a.info.get("duration"))
        return n, px, by, dur


def montage_cells(path: str, grid: dict) -> int:
    """Cells cut from the keyframe montage through its recorded grid.

    `clean` stores the grid as (rows, cols, cell count, cw, ch), so a cell box
    is arithmetic, not a stored box list.
    """
    with Image.open(path) as im:
        cw, ch = grid["cw"], grid["ch"]
        for i in range(grid["cells"]):
            r, c = divmod(i, grid["cols"])
            im.crop((c * cw, r * ch, c * cw + cw, r * ch + ch)).convert("RGBA")
        return grid["cells"]


def pct(v: list, q: float) -> float:
    v = sorted(v)
    return v[min(len(v) - 1, int(q * len(v)))]


def main() -> None:
    ap = argparse.ArgumentParser(prog="gif_frames")
    ap.add_argument("--rows", type=int, default=1000)
    args = ap.parse_args()

    db = connect()
    n_files, n_frames = population(db)
    print(f"== {n_files:,} live animated rows, {n_frames:,} frames ==")

    rows = sample(db, args.rows)
    print(f"== {len(rows)} sampled rows, opened in order ==")

    t0 = time.time()
    per_file, per_frame, frames, durs, fails = [], [], 0, [], 0
    durs_present = 0
    for r in rows:
        t = time.time()
        try:
            n, px, by, d = all_frames(r["path"])
        except Exception:
            fails += 1
            continue
        per_file.append(time.time() - t)
        frames += n
        per_frame.append((time.time() - t) / n)
        durs += [x for x in d if x]
        durs_present += sum(1 for x in d if x)
        if len(per_file) % 200 == 0:
            print(f"  ... {len(per_file)} files, {frames:,} frames")
    el = time.time() - t0
    ok = len(per_file)
    rate = frames / el
    print(f"files decoded: {ok} of {len(rows)} ({fails} failed)")
    print(f"{frames:,} frames in {el:.1f}s = {rate:,.1f} frames/s,"
          f" {ok / el:,.2f} files/s")
    print(f"per file: p50 {pct(per_file, 0.5) * 1000:.1f} ms,"
          f" p90 {pct(per_file, 0.9) * 1000:.1f} ms,"
          f" max {max(per_file) * 1000:.1f} ms")
    print(f"per frame: p50 {pct(per_frame, 0.5) * 1000:.2f} ms,"
          f" p90 {pct(per_frame, 0.9) * 1000:.2f} ms,"
          f" max {max(per_frame) * 1000:.2f} ms")
    print(f"durations: {durs_present} of {frames} frames carry a non-zero"
          f" duration ({durs_present / frames:.3f})")
    print(f"peak RSS: {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024:.1f} MB")

    for cores in (1, 12):
        h = n_frames / rate / cores / 3600
        print(f"the corpus's {n_frames:,} frames at this rate:"
              f" {h:.1f} h on {cores} core{'s' if cores > 1 else ''}")

    # The other way in: the keyframe montage, cut through its recorded grid.
    t0 = time.time()
    cells = cut = sheets = 0
    for r in rows:
        if not r["clean_path"]:
            continue
        meta = db.execute("SELECT meta FROM image_side WHERE image_id = ?",
                          (r["id"],)).fetchone()
        if not meta or not meta[0]:
            continue
        # psycopg adapts a jsonb column to a dict, not the JSON text
        m = meta[0]
        g = (json.loads(m) if isinstance(m, str) else m).get("grid")
        if not g:
            continue
        sheets += 1
        try:
            cells += montage_cells(r["clean_path"], g)
            cut += 1
        except Exception:
            continue
    el2 = time.time() - t0
    print(f"== montage cut: {sheets} rows carry a grid, {cut} cut,"
          f" {cells} cells in {el2:.1f}s = {cells / el2:,.1f} cells/s ==")
    print("=== done (read-only; no writes) ===")


if __name__ == "__main__":
    main()
