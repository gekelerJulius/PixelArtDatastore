"""What `answers.AUDIT` flags, and how much of it cleanlab already deals (TODO entry 104.3).

Per rule: the labels it fires on by class and state, the NULL share of its
columns by state (a NULL never fires - § 14fa's leak - so this is what the
audit cannot see), how many of the contradicted labels can be asked again, and
where they sit in cleanlab's order against the 200 `--ranked` already dealt.

Run: taskset -c 8-19 env -u PYTHONPATH .venv/bin/python probes/medium_audit.py
"""
import sys
from collections import Counter

sys.path.insert(0, ".")
from pad import answers, db as dbmod, medium  # noqa: E402


def main():
    db = dbmod.connect()
    lab = medium.labels(db)
    ids = list(lab)
    state = dict(db.execute("SELECT id, state FROM images WHERE id = ANY(?)", (ids,)))
    for name, col in (("true_colors", "i.true_colors"), ("aa", "s.aa")):
        miss = Counter()
        for i, m in db.execute(f"SELECT i.id, {col} IS NULL FROM images i LEFT JOIN image_stats s"
                               " ON s.image_id = i.id WHERE i.id = ANY(?)", (ids,)):
            miss[(lab[i][0], state[i], m)] += 1
        print(f"{name} NULL:", ", ".join(
            f"y={y} {st} {miss[(y, st, True)] / (miss[(y, st, True)] + miss[(y, st, False)]):.3f}"
            for y, st in sorted({k[:2] for k in miss})))
    order = answers._quality(db)
    rank = {i: k for k, i in enumerate(order)}
    ok = {i for _, i in answers.draw(db, ["medium"], len(lab))}
    top = set(answers.ranked(db, 200))
    for y, rule in answers.AUDIT.items():
        hit = [r[0] for r in db.execute(
            "SELECT i.id FROM images i LEFT JOIN image_stats s ON s.image_id = i.id"
            f" WHERE i.id = ANY(?) AND {rule}", (ids,))]
        c = Counter((lab[i][0], state[i]) for i in hit)
        bad = [i for i in hit if lab[i][0] == y]
        ask = [i for i in bad if i in ok]
        print(f"\nrule for label {y}: {rule}")
        print("  fires on", dict(sorted(c.items())), f"- label {y} is {len(bad) / len(hit):.0%} of them")
        print(f"  contradicted {len(bad)}, askable {len(ask)}, already in --ranked 200: "
              f"{len(top & set(ask))}; cleanlab rank of the askable, median "
              f"{sorted(rank[i] for i in ask if i in rank)[len(ask) // 2] if ask else '-'} of {len(order)}")
    print(f"\naudit deck: {len(answers.audit(db))} cards")


if __name__ == "__main__":
    main()
