"""Simulate a real labelling session against the live server.

The unit tests prove one answer lands. This proves the *queue* survives being
worked: the deck is a 400-id cached list filtered by an in-process JUDGED set,
and the failure mode that costs a session is not a lost write, it is a view that
says "queue empty" with 400,000 images left. That is exactly what happened
before the JUDGED bookkeeping was added to the attribute branch - the deck died
after about twelve images.

Walks the client's own loop: fetch queue.json, answer every question each item
carries, fetch again. Deletes everything it wrote.
"""
import json, sys, time, urllib.request
from pad import db as padb, facets

HOST, WANT = "http://localhost:8800", 200
t0 = time.time()
d = padb.connect()
before = d.execute("SELECT COUNT(*) FROM attributes").fetchone()[0]

def post(path, body):
    urllib.request.urlopen(HOST + path, json.dumps(body).encode(), timeout=30).read()

answered, seen, stalls, start = 0, set(), 0, time.time()
while answered < WANT:
    items = json.load(urllib.request.urlopen(
        f"{HOST}/label/queue.json?n=12&q=attrs", timeout=60))
    fresh = [it for it in items if set(it["attrs"]) != set(facets.ASKED)]
    if not fresh:
        stalls += 1
        print(f"  !! the queue handed back {len(items)} items with nothing to ask"
              f" ({answered} answered so far)")
        if stalls > 1:
            break
        continue
    stalls = 0
    for it in fresh:
        seen.add(it["id"])
        for attr in facets.ASKED:
            if attr in it["attrs"] or answered >= WANT:
                continue
            post("/label/save", {"id": it["id"], "mode": "attrs", "attr": attr,
                                 "value": facets.values(attr)[0]})
            answered += 1

rate = answered / max(time.time() - start, 1e-9)
now = d.execute("SELECT COUNT(*) FROM attributes").fetchone()[0]
print(f"\n{answered} answers over {len(seen)} images, {rate:.0f}/s over http")
print(f"attributes table: {before} -> {now}  (expected +{answered})")
ok = answered == WANT and now - before == answered and stalls == 0

d.execute("DELETE FROM attributes WHERE at >= ?", (t0,))
d.commit()
after = d.execute("SELECT COUNT(*) FROM attributes").fetchone()[0]
print(f"cleaned up: {after} rows left (started at {before})")
print("\n" + ("THE DECK SURVIVES A SESSION" if ok and after == before
              else "STALLED OR LOST WRITES"))
sys.exit(0 if ok and after == before else 1)
