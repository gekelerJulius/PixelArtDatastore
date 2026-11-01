"""Can the student's objects be elicited, or must they be taught? Best-of-N per prompt, picked by a judge (TODO 184, G1).

The student's coarse layout is Iris's and its R@1 is not (student-duo.md, layout_metrics): it lacks object identity.
If 16 seeds of it already hold a draw that shows the caption, a reward that picks it out (RL: DiffusionNFT,
Flow-GRPO) has something to sharpen. If none of them do, the knowledge is absent and has to be taught (synthetic
SANA data, a converted SANA). The judge is qwen3-vl, not SigLIP: the bench's R@1 *is* SigLIP, so a SigLIP pick
would score its own choice. The SigLIP-picked set is still written, as the ceiling a perfect picker on the bench's
own scale would reach (`oracle`: how many prompts have any seed that ranks first).

    probes/best_of_n.py ARM_s0 ARM_s1 ...   (student_swap draws, one SEED each; writes ARM_pick and ARM_oracle)
"""
import concurrent.futures as cf
import json
import re
import os
import sys

import numpy as np

ASK = ('Caption: "{}"\n\nHow completely does this image show what the caption describes? Count every subject, object, '
       "setting and attribute it names; ignore art style and image quality. Answer with only a number from 0 (none of it) "
       "to 10 (all of it).")


def judge(im, prompt):
    import base64
    import io

    from PIL import Image

    from pad import attrs, caption
    buf = io.BytesIO()
    caption.cap(caption.prepare(Image.fromarray(im))).save(buf, format="PNG")
    url = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
    # a bare number, not schema-constrained JSON: under the grammar qwen3-vl padded its JSON with newlines until
    # max_tokens 20 cut it mid-value, and at 64 one answer in ~1,000 still came back unparseable and killed the run
    out = attrs.ask([{"type": "text", "text": ASK.format(prompt)}, {"type": "image_url", "image_url": {"url": url}}],
                    "qwen3-vl", schema=None, max_tokens=8)
    m = re.search(r"\d+", out)
    return min(int(m.group()), 10) if m else 0


def pick(scores):
    """Per prompt, the seed with the highest score; a tie goes to the lowest seed, so a judge that says the same
    thing for every draw picks seed 0 and the pick reduces to a single draw."""
    return np.asarray(scores).argmax(0)


def save(d, ims, cfg):
    os.makedirs(d, exist_ok=True)
    np.savez(f"{d}/samples.npz", student=np.array(ims, dtype=object), cfg=json.dumps(cfg),
             jobs=np.c_[np.arange(len(ims)), np.zeros(len(ims), int)])


def main(*arms):
    from pad import attrs
    from probes import bench, prompt_follow, semgap
    prompts = [p[0] for p in json.load(open(f"{bench.BENCH}/prompts.json"))]
    draws = [list(np.load(f"{a}/samples.npz", allow_pickle=True)["student"]) for a in arms]
    base = arms[0].rsplit("_s", 1)[0]
    path = f"{base}_judge.npy"
    S = np.load(path) if os.path.exists(path) else np.full((len(arms), len(prompts)), -1)
    todo = [(i, k) for i in range(len(arms)) for k in range(len(prompts)) if S[i, k] < 0]
    print(f"judging {len(todo)} of {S.size} draws", flush=True)
    with cf.ThreadPoolExecutor(attrs.PARALLEL) as ex:  # llama-swap 429s past its -np, so never lead it
        futs = {ex.submit(judge, draws[i][k][..., :3], prompts[k]): (i, k) for i, k in todo}
        for n, f in enumerate(cf.as_completed(futs), 1):
            S[futs[f]] = f.result()
            if n % 128 == 0:
                np.save(path, S)
                print(f"  {n}/{len(todo)}", flush=True)
    np.save(path, S)
    T = semgap.unit(bench.cache()["T"])
    V = np.stack([semgap.unit(bench.fake_vecs(a, "bon", [d[..., :3] for d in draws[i]])) for i, a in enumerate(arms)])
    cos = (V * T[None]).sum(-1)  # (seed, prompt) cos to its own prompt
    r1 = np.stack([prompt_follow.ranks(v, T) == 1 for v in V])
    j, o = pick(S), cos.argmax(0)
    ks = np.arange(len(prompts))
    for name, p in (("pick", j), ("oracle", o)):
        save(f"{base}_{name}", [draws[i][k] for k, i in zip(ks, p)], {"arms": list(arms), "by": name})
    print(json.dumps({
        "n": len(arms), "judge_mean": round(float(S.mean()), 2), "judge_pick_mean": round(float(S[j, ks].mean()), 2),
        "r1_single": round(float(r1.mean()), 3), "r1_any": round(float(r1.any(0).mean()), 3),
        "r1_judge_pick": round(float(r1[j, ks].mean()), 3), "r1_oracle": round(float(r1[o, ks].mean()), 3),
        # does the judge agree with the bench at all? rank correlation of its score with SigLIP cos, within prompt
        "judge_vs_cos_spearman": round(float(np.nanmean([_rho(S[:, k], cos[:, k]) for k in ks])), 3),
    }), flush=True)


def _rho(a, b):
    from scipy.stats import spearmanr
    return spearmanr(a, b).statistic if np.ptp(a) and np.ptp(b) else np.nan


if __name__ == "__main__":
    main(*sys.argv[1:])
