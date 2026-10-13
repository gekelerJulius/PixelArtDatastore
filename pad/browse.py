"""The review UI: look at what is actually in the library.

`pad browse`, then open localhost:8800. An overview dashboard (what is in the
store, what the pipeline has done to it, what it looks like statistically), the
corpus grid, the labels the models produced, the sprite sheets, the recorded
duplicates, the outlier ranking, and what the ingest filter threw away — plus a per-image detail page
that explains its outlier score axis by axis.

`/label` is the one view that writes rather than reads: one image and one
question - a single caption, a single tag, or the class chips - answered yes or
no and gone. An image comes back later carrying a different question, so the
ruler entry 14 is about (`verdicts`) fills in a keystroke at a time instead of
twelve decisions a card. The one card that asks for typing is the last one an
image can reach: every proposal about it rejected, so what it *is* has to be
written (`captions.model='gt-human'`).

**Nothing is reachable only by knowing a url.** Every query parameter a view
branches on has a control in that view's filter bar, or a link somewhere that
arrives with it set - `?st=` and `?fam=` were live filters for months that
nothing in the app could produce, and a debug tool whose features live in
someone's shell history is a tool with no features.
`tests/test_browse_reachable.py` walks the source and fails on the next one;
adding a parameter means adding its `sel()`, its `check()`, or its link.

stdlib http.server on purpose: this is a debug tool for one person on one
machine, and a web framework would be a dependency and a deploy story for a
page that is two SQL queries and an <img> grid.

This module is the server - `H`, `serve`, and the facade that re-exports the
rest. The views live beside it, in dependency order: `browse_util` (the shell,
the helpers, the static files), `browse_views` (the read-only pages),
`browse_review` (`/pairs` and `/cuts`), `browse_dash` (the aggregates) and
`browse_label` (`/label`). The javascript lives in `pad/static/*.js`, not in a
python string.

The one thing it does not draw itself is charts: Chart.js comes from a CDN
<script> tag, because a plotting library is exactly the kind of thing not to
reimplement and a server-side one (matplotlib) would mean rendering, caching
and serving PNGs of things that want a tooltip. Offline, every panel still
renders its numbers and only the canvases stay blank.
"""
# ruff: noqa: F403, F405 - the facade below is deliberately a star re-export
import json
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


# The facade. `browse.py` was one module of 3,353 lines until 2026-09-14 (TODO
# entry 54), and every caller - cli.py, four test files, restart-browse.sh -
# names it, so the split moves no name: importing this module still gets all of
# them. The order below is the dependency order and it is a DAG; a star import
# rather than a list because the list would be 130 names and would go stale.
#
# What a facade cannot carry is `monkeypatch.setattr`: `label_save` resolves
# `reject_image` in `browse_label`'s globals, so a test patching it here would
# patch a name nothing reads. The four tests that patch name the owning module
# instead, which is the more honest address anyway.
from .browse_util import *          # noqa: E402
from .browse_views import *         # noqa: E402
from .browse_review import *        # noqa: E402
from .browse_dash import *          # noqa: E402
from .browse_label import *         # noqa: E402
from .browse_util import (          # noqa: E402  - what `H` itself reaches for
    THUMB, THUMB_MIN, outlier_view, q, reject_image, restore_image, static, thumb)



class H(BaseHTTPRequestHandler):
    def do_GET(self):
        u = urllib.parse.urlparse(self.path)
        args = urllib.parse.parse_qs(u.query)
        parts = u.path.strip("/").split("/")
        try:
            # every id-taking route validates its id here: /i, /t and /i/abc
            # used to raise out of the handler and be reported as a 500
            if parts[0] in ("t", "f", "i", "similar", "cut", "bg", "fg", "obj", "objb", "objj", "objp", "part") and not (
                    len(parts) > 1 and parts[1].split(".")[0].isdigit()):
                return self.send_error(404)
            if args.get("refresh"):
                clear_caches()
            if parts[0] == "static" and len(parts) > 1:
                blob, kind = static(parts[1])
                return (self._send(blob, f"{kind}; charset=utf-8") if blob
                        else self.send_error(404))
            if parts[0] == "avg.png":
                return self._send(avg_png(), "image/png")
            if parts[0] == "label" and len(parts) > 1:
                only = (args.get("only") or [""])[0]
                # a multi-image card is known by its key (`hand:1|2`), the rest by id
                skip = {int(i) if i.isdigit() else i
                        for i in (args.get("skip") or [""])[0].split(",") if i}
                focus, _ = label_focus((args.get("focus") or [""])[0],
                                       (args.get("until") or [""])[0])
                items = (label_details([int(only)]) if only.isdigit() else
                         label_items(int((args.get("n") or ["10"])[0]), skip,
                                     mode_of((args.get("q") or [""])[0]), focus)
                         if parts[1] == "queue.json" else
                         label_stats((args.get("focus") or [""])[0],
                                     (args.get("until") or [""])[0],
                                     mode_of((args.get("q") or [""])[0])))
                return self._send(json.dumps(items).encode(), "application/json")
            if parts[0] == "pairs" and len(parts) > 1:
                if parts[1] == "queue.json":
                    skip = set((args.get("skip") or [""])[0].split("~")) - {""}
                    draw, n = pair_draw(args), int((args.get("n") or ["8"])[0])
                    if draw == "groups":
                        return self._send(json.dumps(group_items(min(n, 2), skip)).encode(),
                                          "application/json")
                    items = pair_items(n, skip, draw)
                    for it in items:      # the urls, so the page never builds one
                        it["srca"] = pair_src(it, "a")
                        it["srcb"] = pair_src(it, "b")
                    return self._send(json.dumps(items).encode(), "application/json")
                return self._send(json.dumps(
                    {"groups": group_stats}.get(
                        pair_draw(args), pair_stats)()).encode(),
                    "application/json")
            if parts[0] == "cuts" and len(parts) > 1:
                mode = "regrid" if (args.get("q") or [""])[0] == "regrid" else "new"
                if parts[1] == "queue.json":
                    skip = {int(i) for i in (args.get("skip") or [""])[0].split(",") if i}
                    return self._send(json.dumps(cut_items(
                        int((args.get("n") or ["6"])[0]), skip, mode)).encode(),
                        "application/json")
                return self._send(json.dumps(
                    cut_stats() if mode == "new" else regrid_stats()).encode(),
                    "application/json")
            if parts[0] == "ab" and len(parts) > 1:
                skip = {int(i) for i in (args.get("skip") or [""])[0].split(",") if i}
                return self._send(json.dumps(
                    ab_items(int((args.get("n") or ["4"])[0]), skip, ab_name(args))
                    if parts[1] == "queue.json" else ab_stats(ab_name(args))).encode(),
                    "application/json")
            # these two decks are /label cards now; an old bookmark lands there
            if parts[0] == "style" or (parts[0] == "pairs" and pair_draw(args) == "hand"):
                self.send_response(302)
                self.send_header("Location", "/label?q=" + ("style" if parts[0] == "style"
                                                             else "hand"))
                self.end_headers()
                return
            if parts[0] in ("cut", "cutdisk") and parts[1].split(".")[0].isdigit():
                blob = (cut_png if parts[0] == "cut" else cutdisk_png)(
                    int(parts[1].split(".")[0]))
                return (self._send(blob, "image/png") if blob
                        else self.send_error(404))
            if parts[0] in ("objp", "objj"):
                blob = len(parts) > 2 and (pair_png if parts[0] == "objp" else lambda i, k: bg_png(i, "objj", k))(
                    int(parts[1]), parts[2].rsplit(".", 1)[0])
                return self._send(blob, "image/png") if blob else self.send_error(404)
            if parts[0] in ("bg", "fg", "obj", "objb"):
                blob = bg_png(int(parts[1].split(".")[0]), parts[0])
                return self._send(blob, "image/png") if blob else self.send_error(404)
            if parts[0] == "part":
                blob = part_png(int(parts[1].split(".")[0]))
                return self._send(blob, "image/png") if blob else self.send_error(404)
            if parts[:2] == ["dupes", "calibration.json"]:
                return self._send(json.dumps(dupe_calibration()).encode(),
                                  "application/json")
            if parts[0] == "pending.json":
                return self._send(json.dumps(pending_counts()).encode(),
                                  "application/json")
            if parts[0] == "similar":
                return self._send(similar(int(parts[1])).encode(),
                                  "text/html; charset=utf-8")
            if parts[0] in ("t", "f"):
                col = "clean_path" if (args.get("clean") or parts[0] == "t") else "path"
                row = q(f"SELECT coalesce({col}, path), path FROM images WHERE id=?",
                        (int(parts[1]),))
                # A retired image keeps its id and its row, but `pad purge`
                # takes its derived file: the original is then the only
                # picture of it, and a re-ask (entry 100) draws retired images
                # too. The draw itself skips purged ones, so a blind card never
                # lands here; the fallback is for a grid or a link.
                shot = ((lambda p: thumb(p, THUMB, THUMB_MIN)) if parts[0] == "t"
                        else (lambda p: thumb(p, 1024)))
                blob = (shot(row[0][0]) or (row[0][1] != row[0][0] and shot(row[0][1]))
                        if row else None)
                if not blob:
                    return self.send_error(404)
                return self._send(blob, "image/png")
            if parts[0] == "r":
                # only paths a retired row names: this is still a file
                # server, and the query string must not choose the file.
                path = (args.get("path") or [""])[0]
                if not q("SELECT 1 FROM images WHERE path=? AND state <> 'live'",
                         (path,)):
                    return self.send_error(404)
                size = int((args.get("size") or [THUMB])[0])
                blob = thumb(path, size, min(THUMB_MIN, size))
                return self._send(blob, "image/png") if blob else self.send_error(404)
            # an unknown path is a 404, not the index: /nope/x used to render
            # the image grid, so a mistyped or renamed url looked like it worked
            if parts[0] not in ("", "images", "label", "labels", "groups", "outliers",
                                "rejects", "dupes", "pairs", "cuts", "ab", "i", "static"):
                return self.send_error(404)
            body = (label_view(mode_of((args.get("q") or [""])[0]),
                               (args.get("focus") or [""])[0],
                               (args.get("until") or [""])[0])
                    if parts[0] == "label" else
                    pairs_view(args) if parts[0] == "pairs" else
                    cuts_view(args) if parts[0] == "cuts" else
                    ab_view(args) if parts[0] == "ab" else
                    outlier_view(args) if parts[0] == "outliers" else
                    dupes_view(args) if parts[0] == "dupes" else
                    rejects(args) if parts[0] == "rejects" else
                    labels_view(args) if parts[0] == "labels" else
                    groups_view(args) if parts[0] == "groups" else
                    index(args) if parts[0] == "images" else
                    detail(int(parts[1])) if parts[0] == "i" else dash(args))
            self._send(body.encode(), "text/html; charset=utf-8")
        except Exception as ex:
            self.send_error(500, str(ex))

    def do_POST(self):
        u = urllib.parse.urlparse(self.path)
        args = urllib.parse.parse_qs(u.query)
        if u.path in ("/label/save", "/label/undo"):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            try:
                got = (label_save(body) if u.path.endswith("save")
                       else multi_undo(body) if body.get("mode") in ("hand", "style", "pair", "ab")
                       else label_undo(int(body["id"]), body.get("models"),
                                       body.get("path")))
            except Exception as ex:
                return self.send_error(500, str(ex))
            # an undo that brought an image back names the id it came back as
            return self._send(str(got).encode() if type(got) is int else b"ok",
                              "text/plain")
        if u.path == "/ab/save":
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            try:
                ab_save(body)
            except Exception as ex:
                return self.send_error(500, str(ex))
            return self._send(b"ok", "text/plain")
        if u.path == "/cuts/save":
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            try:
                cut_save(body)
            except Exception as ex:
                return self.send_error(500, str(ex))
            return self._send(b"ok", "text/plain")
        if u.path == "/obj/join":
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            try:
                done = obj_join(body)
            except Exception as ex:
                return self.send_error(500, str(ex))
            return self._send(b"ok" if done else b"none", "text/plain")
        if u.path == "/pairs/save":
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            try:
                pair_save(body)
            except Exception as ex:
                return self.send_error(500, str(ex))
            return self._send(b"ok", "text/plain")
        if u.path not in ("/reject", "/restore") or not (args.get("id") or [""])[0].isdigit():
            return self.send_error(404)
        try:
            n = (reject_image if u.path == "/reject" else restore_image)(int(args["id"][0]))
        except Exception as ex:
            return self.send_error(500, str(ex))
        self._send(str(n).encode(), "text/plain") if n else self.send_error(404)

    def _send(self, blob, ctype):
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(blob)))
        # The queue endpoints are asked for the same URL every time - `n` and
        # `skip` do not change while a session is committing - so a cached
        # response hands back the deck that was just judged, and the reviewer
        # sees the same few images over and over however correct the server is.
        # `no-cache` for the images rather than `no-store`: the bytes behind
        # /t/<id> are *not* immutable by name - they move whenever THUMB_MIN or
        # the clean lane does - and a stale grid reads exactly like a change
        # that did not work, which is the same trap ./restart-browse.sh exists
        # for. Revalidating 60 thumbnails off an in-process cache over loopback
        # is free.
        self.send_header("Cache-Control",
                         "no-store" if ctype.startswith(("text/html", "application/json"))
                         else "no-cache")
        self.end_headers()
        self.wfile.write(blob)

    def log_message(self, fmt, *a):
        # Silent for the file and thumbnail requests a grid makes 60 of, loud
        # for everything that decides something. A save that never arrived and
        # a save that arrived and was refetched look identical from the
        # browser; they do not look identical here.
        if not self.path.startswith(("/f/", "/r?", "/static/", "/i/")):
            super().log_message(fmt, *a)


def serve(port=8800, host="127.0.0.1"):
    """Localhost by default: this serves files named by the db and has no auth,
    so `--host 0.0.0.0` hands file-by-path to anyone on the LAN."""
    print(f"http://{'localhost' if host == '127.0.0.1' else host}:{port}")
    # The default deck's sub-decks, filled in priority order so the first card
    # of each is a cache hit instead of a stalled page: the dealt-out ones
    # ahead of the live one were ~1s each before idx_facts_attr_only, and the
    # first fetch pays all of them. The priority-0 decks follow, last: a
    # focused attrs draw was 150s (edges) to 270s (viewpoint) cold, and opened
    # by name unwarmed that is the page's first load.
    import threading
    threading.Thread(target=lambda: [queue_ids(m, f or None) for _, d, *_ in QUEUE
                                     for m, _, f in [d.partition(":")]],
                     daemon=True).start()
    # `/`'s and `/outliers`' sample, on its own thread so it is not queued
    # behind the attrs draws: ~1.5s, which a first `/` otherwise waits on.
    threading.Thread(target=scoring, daemon=True).start()
    ThreadingHTTPServer((host, port), H).serve_forever()
