# The no-information ceiling for stage A's BCE (links_by_rate.json): predict each link kind's base rate and nothing else. Fully masked
# held BCE has to sit below it; the gap is what the plan and the count buy. CPU: DEV=cpu N=256 scratchpad/floor.sh
import json, os, sys
import torch

os.environ.setdefault("LINKS", "1")
sys.path[:0] = [".", "scratchpad", "probes/palette"]
import mdm_diag, links_mdm3 as L3


def h(p):
    return float(-(p * p.log() + (1 - p) * (1 - p).log()))


def main():
    held, _, _ = mdm_diag.data()
    m = torch.cat([b[0] for b in held])[:int(os.environ.get("N", "256"))]
    lk, v = L3.alinks(m).float(), L3.valid(m)
    pk = torch.stack([lk[..., k][v[..., k]].mean() for k in range(lk.shape[-1])])
    w = torch.stack([v[..., k].sum() for k in range(lk.shape[-1])]).float()
    res = {"base_rate_per_kind": pk.tolist(), "pooled_rate": float((pk * w).sum() / w.sum()),
           "bce_kind_rate": float(sum(h(pk[k]) * w[k] for k in range(len(pk))) / w.sum())}
    res["bce_pooled_rate"] = h(torch.tensor(res["pooled_rate"]))
    print(json.dumps(res), flush=True)
    json.dump(res, open(os.path.join(os.environ.get("DIAG_OUT", "scratchpad/cpu_an"), "links_floor.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
