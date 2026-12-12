# B's mismatch with stage A's links (card-free): the same held-out windows coloured by stage B given the REAL links and given
# links stage A DREW (links_mdm3.draw, the plan-conditioned NL=4 net). If B|drawn is as clean as B|real, B is not hurt by A's errors
# and a joint net buys little; a gap (more lone pixels, links not obeyed, odd region counts) is what B fine-tuned on A's draws would fix.
# CPU: DEV=cpu N=16 ASTEPS=256 CKPT_A=scratchpad/links2c/last.pt CKPT_B=scratchpad/mdm4/stageB_30.pt scratchpad/mismatch.sh
import json, os, sys
import numpy as np
import torch

os.environ.setdefault("LINKS", "1")
sys.path[:0] = [".", "scratchpad", "probes/palette"]
import mdm, mdm_diag, links_mdm3 as L3
from mdm import OUTT, links, used
from links_diag import draw_c, regions


def adherence(m, lk):
    """share of the given links the colours obey, then the colour joins the links forbade and the links the colours cut"""
    got, v = L3.alinks(m), L3.valid(m)
    return float((got[v] == lk[v]).float().mean()), float(((got == 1) & (lk == 0) & v).sum() / v.sum()), float(((got == 0) & (lk == 1) & v).sum() / v.sum())


def lstats(lk, m):
    """link share, lone-pixel share, regions per window, area share in regions <= 4 px / >= 256 px (links_diag.lstats for NL=4)"""
    sh, lone = L3.stats(lk, L3.valid(m))
    rs = regions(lk, m != OUTT)
    allsz = np.concatenate(rs)
    return dict(share=sh, lone=lone, regions=float(np.mean([len(r) for r in rs])), small4=float(allsz[allsz <= 4].sum() / allsz.sum()),
                big256=float(allsz[allsz >= 256].sum() / allsz.sum()))

DEV = mdm_diag.DEV


def load(net, path):
    net.load_state_dict({k[7:]: v for k, v in torch.load(path, map_location=DEV)["ema"].items() if k.startswith("module.")})
    return net.to(DEV).eval()


def main():
    A, B = load(L3.LinkNet(), os.environ["CKPT_A"]), load(mdm.Net(), os.environ["CKPT_B"])
    held, _, _ = mdm_diag.data()
    res = {k: [] for k in ("real", "drawnA", "B|real", "B|drawn")}
    for m, pv, pl in held:
        lr = L3.alinks(m)
        with torch.no_grad():
            la = L3.draw(A, m, pl, steps=int(os.environ.get("ASTEPS", "256")), seed=3)
        res["real"].append(lstats(lr, m)); res["drawnA"].append(lstats(la, m))
        for tag, lk in (("real", lr), ("drawn", la)):
            c = draw_c(B, pv, m != OUTT, used(m), pl, seed=3, lk=lk)
            s = lstats(L3.alinks(c), c)
            s["obeys"], s["extra_join"], s["missed_join"] = adherence(c, lk)
            s["colours"] = float(np.mean([len(np.unique(c[k][m[k] != OUTT].cpu().numpy())) for k in range(len(c))]))
            res[f"B|{tag}"].append(s)
        print(f"batch of {len(m)} done", flush=True)
    for name, rows in res.items():
        print(f"{name:8s}", "  ".join(f"{k} {np.mean([r[k] for r in rows]):.4f}" for k in rows[0]), flush=True)
    d = os.environ.get("DIAG_OUT", "scratchpad/links2c/diag"); os.makedirs(d, exist_ok=True)
    json.dump(res, open(f"{d}/links_mismatch.json", "w"), default=float, indent=1)


if __name__ == "__main__":
    main()
