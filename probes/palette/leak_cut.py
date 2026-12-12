# A's drawn link maps put too much area in 256+ px regions (link_errors.py): one wrong join across a boundary merges two
# regions. Draw-time repair test: cut every joined link that is a bridge of the link graph (its removal splits a region)
# when both sides hold at least S pixels. Applied to the real maps too: a good repair moves drawn toward real and leaves
# real nearly as is. CPU: .venv/bin/python probes/palette/leak_cut.py <links_<step>.npz> [S ...]
import sys
import numpy as np
import networkx as nx
from link_errors import summary

DIRS = [(0, 1), (1, 0), (1, 1), (1, -1)]


def cut_bridges(lk, S):
    G = lk.shape[0]
    g = nx.Graph()
    g.add_nodes_from(range(G * G))
    edges = {}
    for ch, (dy, dx) in enumerate(DIRS):
        for y, x in zip(*np.nonzero(lk[..., ch])):
            a, b = y * G + x, (y + dy) * G + x + dx
            g.add_edge(a, b); edges[(min(a, b), max(a, b))] = (y, x, ch)
    out = lk.copy()
    for comp in nx.connected_components(g):
        if len(comp) < 2 * S:
            continue
        sub = g.subgraph(comp)
        for a, b in nx.bridges(sub):
            h = sub.copy(); h.remove_edge(a, b)
            n = len(nx.node_connected_component(h, a))
            if min(n, len(comp) - n) >= S:
                out[edges[(min(a, b), max(a, b))]] = False
    return out


def main():
    z = np.load(sys.argv[1])
    real, drawn, v = z["real"], z["drawn"], z["valid"]
    keys = ("area_17-64", "area_65-255", "area_256-", "regions_per_win", "share_right", "violations_2x2", "run_len")
    rows = {"real": summary(real, real, v), "drawn": summary(drawn, real, v)}
    for S in (int(s) for s in sys.argv[2:] or ["8", "16", "32"]):
        rows[f"real cut{S}"] = summary(np.stack([cut_bridges(x, S) for x in real]), real, v)
        rows[f"drawn cut{S}"] = summary(np.stack([cut_bridges(x, S) for x in drawn]), real, v)
    print(f"{'':16s}" + "".join(f"{k:>13s}" for k in rows))
    for k in keys:
        print(f"{k:16s}" + "".join(f"{r[k]:13.4f}" for r in rows.values()), flush=True)


if __name__ == "__main__":
    main()
