# Import every pad module, so a dependency staging missed shows up before a run rather than 70 s into one.
# Run from the repo: PYTHONPATH=. python colab/imports.py
import collections
import importlib
import pathlib

miss = collections.Counter()
bad = []
for p in sorted(pathlib.Path("pad").rglob("*.py")):
    m = ".".join(p.with_suffix("").parts)
    if m.endswith("__main__"):
        continue
    try:
        importlib.import_module(m)
    except ModuleNotFoundError as e:
        miss[e.name] += 1
        bad.append((m, e.name))
    except Exception as e:  # noqa: BLE001 - a module that fails any other way is reported, not fatal
        bad.append((m, repr(e)[:120]))
print("missing:", dict(miss))
for b in bad:
    print(" ", b)
