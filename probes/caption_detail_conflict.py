"""How often does the florence2 paragraph that PLAN inserts contradict its own title on a detail (owner, 2026-11-03)?
caption_conflict.plan keeps florence2 only where the subject agrees with the title; counts, actions, species and
side objects are not checked. Hour 30's draws miss on exactly those (two smokers drawn as three drinkers, a dog
as a cat), so this asks of the paragraphs a training visit actually gets.

Dumps N agreeing (title, florence2) pairs from Iris' training pool (rows()'s filter at the scene run's sides) to
scratchpad/caption_detail_conflict.json for a judge to read; the labels and their tally live beside the measurement."""
import json
import os
import random

N = int(os.environ.get("N", 200))


def main():
    from pad import db, nouns as nh, pg
    from probes import caption_conflict as cc
    vocab = set(nh.head()["vocab"].tolist())
    conn = db.connect()
    got = conn.execute(f"""
        SELECT i.id, q.text, f2.text FROM images i TABLESAMPLE SYSTEM (2) REPEATABLE (0)
        JOIN image_facts f ON f.image_id = i.id AND f.attr = 'pref_pred' AND f.conf >= 4.0
        JOIN captions q ON q.image_id = i.id AND q.model = 'qwen3-vl'
        JOIN captions f2 ON f2.image_id = i.id AND f2.model = 'florence2'
        WHERE i.state = 'live' AND {pg.gate_sql()} AND i.was_lossy = false AND i.clean_path IS NOT NULL
          AND least(i.native_w, i.native_h) >= 128 AND greatest(i.native_w, i.native_h) <= 512""").fetchall()
    conn.close()
    random.Random(0).shuffle(got)
    out, seen = [], 0
    for i, q, f in got:
        seen += 1
        title = q.split("\n\n")[0]
        if cc.agrees(title, f, vocab):
            out.append({"id": i, "title": title, "florence2": " ".join(f.split())})
        if len(out) == N:
            break
    print(f"{len(got)} pool rows sampled, {seen} read, {len(out)} agree on the subject ({len(out) / seen:.3f})")
    json.dump(out, open("scratchpad/caption_detail_conflict.json", "w"), indent=1)


if __name__ == "__main__":
    main()
