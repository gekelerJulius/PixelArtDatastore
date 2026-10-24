import json

import numpy as np
import torch

from probes import student as s
from probes import student_bench as sb


def test_draws_each_prompt_at_its_size_from_the_average(monkeypatch, tmp_path):
    for k, v in (("DIM", 64), ("DEPTH", 3), ("PATCH", 8), ("DEC", 8), ("DEC_DEPTH", 1), ("TEXT", "tokens")):
        monkeypatch.setattr(s, k, v)
    torch.manual_seed(0)
    net = s.build(16)  # a REPA projector in the state dict, as the corpus run saves
    ema = [p.detach() + 0.02 * torch.randn_like(p) for p in net.parameters()]
    torch.save({"net": net.state_dict(), "ema": [ema, ema], "state": {"step": 7, "train_s": 9.0}}, tmp_path / "last.pt")
    (tmp_path / "prompts.json").write_text(json.dumps([["a cat", 40, 72], ["a dog", 33, 33]]))
    monkeypatch.setattr(s, "text_cache", lambda caps, path: (np.ones((6, s.TXT_DIM), np.float16), np.array([0, 2, 6])))
    for k, v in (("CKPT", str(tmp_path / "last.pt")), ("OUT", str(tmp_path / "out")), ("BENCH", str(tmp_path)),
                 ("STEPS", 2)):
        monkeypatch.setattr(sb, k, v)
    monkeypatch.setenv("PAD_DEVICE", "cpu")
    sb.main()
    z = np.load(tmp_path / "out/samples.npz", allow_pickle=True)
    assert [im.shape for im in z["student"]] == [(40, 72, 3), (33, 33, 3)]
    assert json.loads(str(z["cfg"]))["ema"] and z["student"][0].std() > 0  # the average, not the zero-init head
