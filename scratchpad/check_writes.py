"""Does every /label and /pairs write actually land? Run against the live server.

Written after the attribute save answered 200 and wrote nothing: `writer()` is
contextlib.closing, not a transaction, so any branch that returns before the
commit at the bottom of label_save is a silent loss. That is invisible from the
view - the card advances and the counter ticks - so the only honest check is to
post exactly what the browser posts and then read the database.

Every case cleans up after itself and the row counts are printed before and
after, so a session started on the back of this is not starting on top of test
data.
"""
import json, sys, urllib.request
from pad import db as padb

HOST = "http://localhost:8800"
d = padb.connect()
ok = True


def post(path, body):
    r = urllib.request.urlopen(HOST + path, json.dumps(body).encode(), timeout=30)
    return r.status


def one(sql, *a):
    return d.execute(sql, a).fetchone()[0]


def check(name, wrote, undone):
    global ok
    good = wrote and undone
    ok = ok and good
    print(f"  {'PASS' if good else 'FAIL'}  {name:<34}"
          f"{'saved' if wrote else 'NOT SAVED'}, "
          f"{'undone' if undone else 'NOT UNDONE'}")


before = {t: one(f"SELECT COUNT(*) FROM {t}")
          for t in ("verdicts", "pair_verdicts", "attributes", "captions")}
before["human_medium"] = one("SELECT COUNT(*) FROM images WHERE human_medium IS NOT NULL")
print("before:", before, "\n")

# a real image with a real florence2 caption and a real tag, from the queue the
# view itself hands out - not a hand-picked id that might be special.
item = json.load(urllib.request.urlopen(f"{HOST}/label/queue.json?n=1&q=attrs"))[0]
iid = item["id"]
print(f"test image #{iid} ({item['source']})\n")

# 1. a caption verdict, both directions
for ans, want in (("yes", 1), ("no", 0)):
    post("/label/save", {"id": iid, "mode": "subject", "shown": ["florence2"],
                         "wrong": [] if want else ["florence2"]})
    wrote = one("SELECT COUNT(*) FROM verdicts WHERE image_id=? AND model='florence2'"
                " AND ok=?", iid, want) == 1
    post("/label/undo", {"id": iid, "models": ["florence2"]})
    check(f"caption verdict ({ans})", wrote,
          one("SELECT COUNT(*) FROM verdicts WHERE image_id=? AND model='florence2'",
              iid) == 0)

# 2. a tag chip
post("/label/save", {"id": iid, "mode": "subject", "tags": ["zzz_probe"],
                     "badtags": ["zzz_probe"]})
wrote = one("SELECT COUNT(*) FROM verdicts WHERE image_id=? AND model='tag:zzz_probe'"
            " AND ok=0", iid) == 1
post("/label/undo", {"id": iid, "models": ["tag:zzz_probe"]})
check("tag chip (wrong)", wrote,
      one("SELECT COUNT(*) FROM verdicts WHERE image_id=? AND model='tag:zzz_probe'",
          iid) == 0)

# 3. the class chips -> images.human_medium
was = one("SELECT human_medium FROM images WHERE id=?", iid)
post("/label/save", {"id": iid, "mode": "subject", "shown": [], "medium": "pixel art"})
wrote = one("SELECT human_medium FROM images WHERE id=?", iid) == "pixel art"
post("/label/undo", {"id": iid, "models": ["is_pixel_art"]})
check("class chip -> human_medium", wrote,
      one("SELECT human_medium FROM images WHERE id=?", iid) == was)

# 4. the typed subject -> a gt-human caption
post("/label/save", {"id": iid, "mode": "subject", "shown": [],
                     "text": "zzz probe subject"})
wrote = one("SELECT COUNT(*) FROM captions WHERE image_id=? AND model='gt-human'",
            iid) == 1
post("/label/undo", {"id": iid, "models": ["gt-human"]})
check("typed subject -> gt-human", wrote,
      one("SELECT COUNT(*) FROM captions WHERE image_id=? AND model='gt-human'",
          iid) == 0)

# 5. the notpix queue, in the shape the *browser* posts. That card is the class
# chips (kind 'medium'), so what arrives is `medium`, and label_save derives
# is_pixel_art from it - there is no `notpix` key in the payload the view
# builds, and testing one is testing a path nobody walks.
for chip, want in (("pixel art", 1), ("photograph", 0)):
    post("/label/save", {"id": iid, "mode": "notpix", "shown": [], "wrong": [],
                         "tags": [], "badtags": [], "text": "", "medium": chip})
    wrote = (one("SELECT COUNT(*) FROM verdicts WHERE image_id=? AND"
                 " model='is_pixel_art' AND ok=?", iid, want) == 1
             and one("SELECT human_medium FROM images WHERE id=?", iid) == chip)
    post("/label/undo", {"id": iid, "models": ["is_pixel_art"]})
    check(f"notpix chip '{chip}' -> ok={want}", wrote,
          one("SELECT COUNT(*) FROM verdicts WHERE image_id=? AND"
              " model='is_pixel_art'", iid) == 0
          and one("SELECT human_medium FROM images WHERE id=?", iid) == was)

# 6. every attribute, by the name the view actually posts
from pad import facets
for attr in facets.ASKED:
    val = facets.values(attr)[0]
    post("/label/save", {"id": iid, "mode": "attrs", "attr": attr, "value": val})
    wrote = one("SELECT COUNT(*) FROM attributes WHERE image_id=? AND attr=?"
                " AND value=?", iid, attr, val) == 1
    post("/label/undo", {"id": iid, "models": ["attr:" + attr]})
    check(f"attribute: {attr}", wrote,
          one("SELECT COUNT(*) FROM attributes WHERE image_id=? AND attr=?",
              iid, attr) == 0)

# 7. re-answering an attribute overwrites rather than duplicating
post("/label/save", {"id": iid, "mode": "attrs", "attr": "viewpoint",
                     "value": "side view"})
post("/label/save", {"id": iid, "mode": "attrs", "attr": "viewpoint",
                     "value": "top-down"})
wrote = (one("SELECT COUNT(*) FROM attributes WHERE image_id=?", iid) == 1
         and one("SELECT value FROM attributes WHERE image_id=?", iid) == "top-down")
post("/label/undo", {"id": iid, "models": ["attr:viewpoint"]})
check("re-answer overwrites", wrote,
      one("SELECT COUNT(*) FROM attributes WHERE image_id=?", iid) == 0)

# 8. /pairs, on two real paths from the queue it serves
pair = json.load(urllib.request.urlopen(f"{HOST}/pairs/queue.json?n=1"))
if pair:
    p = pair[0]
    key = p.get("key") or f"{p['a']['path']}|{p['b']['path']}"
    a, b = sorted(key.split("|"))
    had = d.execute("SELECT kind FROM pair_verdicts WHERE a=? AND b=?", (a, b)).fetchone()
    post("/pairs/save", {"key": key, "kind": "frame", "auto": p.get("auto")})
    wrote = one("SELECT COUNT(*) FROM pair_verdicts WHERE a=? AND b=? AND kind='frame'",
                a, b) == 1
    if had:
        d.execute("UPDATE pair_verdicts SET kind=? WHERE a=? AND b=?", (had[0], a, b))
    else:
        d.execute("DELETE FROM pair_verdicts WHERE a=? AND b=?", (a, b))
    d.commit()
    check("pair verdict", wrote, True)
else:
    print("  SKIP  pair verdict — /pairs queue is empty")

# 9. an answered image must stop coming back, and a part-answered one must come
# back asking something *else*. This is the difference between "the save works"
# and "the work counts": a queue that re-asks is a session spent twice.
qurl = f"{HOST}/label/queue.json?n=200&q=attrs"
for attr in facets.ASKED:
    post("/label/save", {"id": iid, "mode": "attrs", "attr": attr,
                         "value": facets.values(attr)[0]})
gone = iid not in [x["id"] for x in json.load(urllib.request.urlopen(qurl))]
post("/label/undo", {"id": iid, "models": ["attr:edges"]})
back = [x for x in json.load(urllib.request.urlopen(qurl)) if x["id"] == iid]
# and what it comes back asking is the one attribute with no answer
asks_only = bool(back) and set(back[0]["attrs"]) == set(facets.ASKED) - {"edges"}
for attr in facets.ASKED:
    post("/label/undo", {"id": iid, "models": ["attr:" + attr]})
check("fully answered leaves the queue", gone, True)
check("part-answered returns, asking the rest", bool(back) and asks_only,
      one("SELECT COUNT(*) FROM attributes WHERE image_id=?", iid) == 0)

after = {t: one(f"SELECT COUNT(*) FROM {t}")
         for t in ("verdicts", "pair_verdicts", "attributes", "captions")}
after["human_medium"] = one("SELECT COUNT(*) FROM images WHERE human_medium IS NOT NULL")
print("\nafter: ", after)
clean = before == after
print(("left nothing behind" if clean else "!! COUNTS MOVED: " + str(
    {k: (before[k], after[k]) for k in before if before[k] != after[k]})))
print("\n" + ("ALL WRITE PATHS OK" if ok and clean else "SOMETHING IS BROKEN"))
sys.exit(0 if ok and clean else 1)
