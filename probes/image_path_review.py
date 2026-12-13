"""Read-only checks behind the pipeline review."""
from pad import db as dbm

d = dbm.connect()
q = lambda s, *a: d.execute(s, a).fetchall()

print("== medium: live, no human_medium, pix_conf band, by arrival vs 2026-09-22")
for r in q("""SELECT added_at >= '2026-09-22' late,
       count(*) FILTER (WHERE pix_conf < 0.05) lt05,
       count(*) FILTER (WHERE pix_conf >= 0.05 AND pix_conf < 0.5) mid,
       count(*) FILTER (WHERE pix_conf >= 0.5) ge5,
       count(*) n
  FROM images WHERE state='live' AND human_medium IS NULL GROUP BY 1 ORDER BY 1"""):
    print(dict(r))

print("== reject: pixilart reject_p by post age at 2026-09-01 (days, negative = after)")
for r in q("""SELECT width_bucket(('2026-09-01'::date - (s.meta->>'created')::date), -60, 360, 7) b,
       min(('2026-09-01'::date - (s.meta->>'created')::date)) lo,
       count(*) n, round(avg(i.reject_p)::numeric,3) mean_p,
       round(avg((i.state='rejected' AND i.reason LIKE 'reject_gate%')::int)::numeric,3) retired
  FROM images i JOIN image_side s ON s.image_id=i.id
 WHERE i.source LIKE 'pixilart%' AND i.reject_at IS NOT NULL AND jsonb_exists(s.meta, 'created')
   AND i.added_at > now() - interval '45 days'
 GROUP BY 1 ORDER BY 1"""):
    print(dict(r))

print("== caption-qwen3-vl: empty texts stored")
print([dict(r) for r in q("""SELECT count(*) FILTER (WHERE text='') empty, count(*) n
  FROM captions WHERE model='qwen3-vl'""")])
