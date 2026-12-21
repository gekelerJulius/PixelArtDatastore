"""The words path (todo 222 B): pad.gen.words' strip, composer and caption cache; one3.Net with arch.words reads as
its parent's no-caption path at the fork and trains its new tensors; Data draws every row at the pool's share of windows,
the captioned ones at cap_share; the real encoder gives zero rows for padding and for no text, its length padded to a bucket the net reads
the same."""
import dataclasses as dc
import importlib.util
import os

import numpy as np
import pytest
import torch

from pad.gen import one3 as O
from pad.gen import words as W

from test_gen_one3 import _batch

SMALL = dict(d=32, depth=2, heads=2, w0=8, w1=16)


def test_strip_medium_mends_what_it_cuts():
    f = W.strip_medium
    assert f("A green, pixelated creature floats.") == "A green creature floats."
    assert f("A pixelated house icon with a blue roof.") == "A house icon with a blue roof."
    assert f("An 8-bit sword lies on a table.") == "A sword lies on a table."
    assert f("A red frame encloses a white oval, both rendered in pixelated detail.") == \
        "A red frame encloses a white oval."
    assert f("Pixel art of a red car.") == "A red car."
    assert f("A unicorn eats grass.") == "A unicorn eats grass."  # no cut: nothing else is rewritten


def test_compose_keeps_at_least_one_part():
    rng = np.random.default_rng(0)
    got = [W.compose("A cat.", ["cat", "tree"], rng) for _ in range(400)]
    assert set(got) == {"A cat.", "cat, tree.", "A cat. cat, tree."}
    assert np.mean([g.startswith("A cat.") for g in got]) > 0.85  # the caption at KEEP[0], or alone when none is
    assert W.compose("", [], rng) == "" and W.compose("", ["cat"], rng) == "cat."


def test_a_missing_cache_has_no_captions_yet(tmp_path):
    c = W.Captions(str(tmp_path / "caps.npz"))
    assert len(c) == 0 and not c.has(np.array([0, 7])).any() and c.get(np.array([3])) == [""]
    assert not c.reload()


def test_caption_cache_round_trip(tmp_path):
    W.build({7: "A pixelated cat.", 2: "A dog."}, tmp_path / "caps.npz")
    c = W.Captions(tmp_path / "caps.npz")
    assert len(c) == 2 and c.has(np.array([2, 3, 7, 9])).tolist() == [True, False, True, False]
    assert c.get(np.array([7, 3, 2])) == ["A cat.", "", "A dog."]


def _words(b, n=5, width=24, seed=0):
    g = torch.Generator().manual_seed(seed)
    w = torch.randn(b, n, width, generator=g)
    w[1, 3:] = 0  # the second caption is shorter
    return w


def _pair():
    torch.manual_seed(0)
    parent = O.Net(O.Arch(**SMALL))
    child = O.Net(O.Arch(**SMALL, words=24, wbias=-8.0))
    missing, extra = child.load_state_dict(parent.state_dict(), strict=False)
    assert not extra and all(k.split(".")[0] in ("wproj", "wkind", "wpos", "wbias", "ada", "ada_blk") for k in missing)
    return parent.eval(), child.eval()


def test_fork_reads_as_its_parents_no_caption_path():
    parent, child = _pair()
    m, pal, sig, taste, geo = _batch()
    x, px, _, _ = O.hide(m, pal, np.random.default_rng(0), 3.0)
    with torch.no_grad():
        ref = parent(x, px, sig * 0, taste, geo)[0]
        none = child(x, px, torch.zeros(2, 5, 24), taste, geo)[0]  # no word: exactly the parent
        some = child(x, px, _words(2), taste, geo)[0]
    assert torch.allclose(none, ref, atol=1e-5)
    assert (some - ref).abs().max() < 1e-2 * ref.abs().max()  # e^-8 of a weight a word: within noise


def test_words_train_their_new_tensors_and_guidance_drops_them():
    _, child = _pair()
    child.train()
    m, pal, _, taste, geo = _batch()
    x, px, _, _ = O.hide(m, pal, np.random.default_rng(0), 3.0)
    w = _words(2)
    lo, _ = O.loss(child, m, pal, x, px, w, taste, geo)
    lo.backward()
    for p in (child.wbias, child.wproj[1].weight, child.ada.weight, child.ada_blk, child.wpos):
        assert p.grad is not None and p.grad.abs().sum() > 0
    keep = torch.tensor([True, False])  # main's guidance drop on 3-D states: the dropped row has no word left
    assert (w * keep.view(-1, 1, 1))[1].abs().sum() == 0


def test_word_mask_aligns_and_closes_padding():
    _, child = _pair()
    w = _words(2)
    ct = cg = torch.zeros(2, SMALL["d"])
    toks, mask, mod = child.word_tokens(w, ct, cg, 1091)
    assert (1091 + toks.shape[1]) % 8 == 0 and mask.shape == (SMALL["depth"], 2, SMALL["heads"], 1, 1096)
    assert (mask[..., :1091] == 0).all() and (mask[:, 0, :, 0, 1091:1096] == -8).all()
    assert (mask[:, 1, :, 0, 1094:] == -1e4).all() and (mod == 0).all()  # padding closed; adaLN starts at zero


def test_padding_a_batchs_words_to_its_bucket_changes_nothing():
    """the encoder pads a batch's word length up to a multiple of words.BUCKET (static shapes for torch.compile):
    the extra zero rows are closed keys and out of the words' mean, so the net reads the same"""
    _, child = _pair()
    with torch.no_grad():
        child.wbias.fill_(0.0)  # the words open, so a leak through the padding would show
        child.ada.weight.normal_(0, 0.1)
    m, pal, _, taste, geo = _batch()
    x, px, _, _ = O.hide(m, pal, np.random.default_rng(0), 3.0)
    w = _words(2)
    with torch.no_grad():
        a = child(x, px, w, taste, geo)[0]
        b = child(x, px, torch.nn.functional.pad(w, (0, 0, 0, W.BUCKET - w.shape[1])), taste, geo)[0]
    assert torch.allclose(a, b, atol=1e-4)


def test_grow_into_words_adds_only_the_word_tensors():
    from pad.gen import config
    spec = importlib.util.spec_from_file_location("one3_grow", "probes/palette/one3_grow.py")
    G = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(G)
    small = dict(SMALL, depth=1, detail_w=16)
    r13 = config.load("pad/gen/recipes/one3_pyr13.toml", O.Train)
    r13 = dc.replace(r13, arch=dc.replace(r13.arch, **small))
    rw = config.load("pad/gen/recipes/one3_words.toml", O.Train)
    rw = dc.replace(rw, arch=dc.replace(rw.arch, **small))
    torch.manual_seed(0)
    net = O.Net(r13.arch)
    heads = {id(p) for p in net.pyrhead.parameters()}
    opt = torch.optim.AdamW([{"params": [p for p in net.parameters() if id(p) not in heads]},
                             {"params": [p for p in net.parameters() if id(p) in heads], "mult": 5.0}])
    sum(p.sum() for p in net.parameters()).backward()
    opt.step()
    ck = {"net": net.state_dict(), "ema": torch.optim.swa_utils.AveragedModel(net).state_dict(),
          "opt": opt.state_dict()}
    ck, added, n = G.grow(ck, r13, rw)
    assert sorted({a.split(".")[0] for a in added}) == ["ada", "ada_blk", "wbias", "wkind", "wpos", "wproj"]
    new = O.Net(rw.arch)
    new.load_state_dict(ck["net"])
    assert torch.equal(new.wbias, torch.full_like(new.wbias, -8.0))


def _data(tmp_path, n=12):
    import zlib
    a = np.zeros((2, 3), np.uint8)
    blob = zlib.compress(a.tobytes())
    (tmp_path / "maps.bin").write_bytes(blob * n)
    np.save(tmp_path / "index.npy", np.array([[j * len(blob), len(blob), 2, 3] for j in range(n)]))
    np.save(tmp_path / "pals.npy", np.zeros((n, O.K, 3), np.uint8))
    np.save(tmp_path / "npal.npy", np.ones(n, np.uint8))
    sig = np.zeros((n, O.SIG), np.float16)
    sig[:, 5] = 1
    np.save(tmp_path / "sig.npy", sig)
    np.save(tmp_path / "taste.npy", np.zeros(n, np.float32))
    np.save(tmp_path / "place.npy", np.tile([0, 0, 2, 3], (n, 1)).astype(np.int32))
    held = np.zeros(n, bool)
    held[-1] = True
    np.save(tmp_path / "held.npy", held)
    kind = np.array([0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 0], np.uint8)  # 8 of the 11 pool rows windows
    np.save(tmp_path / "kind.npy", kind)
    W.build({0: "A cat.", 3: "A tree.", 4: "A sky.", 11: "A held row."}, tmp_path / "caps.npz")


def test_data_trains_whole_and_encoded_rows_with_or_without_a_caption(tmp_path, monkeypatch):
    from pad import nouns
    _data(tmp_path)
    Wn = np.zeros((O.SIG, 3), np.float32)
    Wn[5, 1] = 10.0  # every row's vector says noun 1 ("tree")
    monkeypatch.setattr(nouns, "head", lambda: {"W": Wn, "b": np.full(3, -2.0, np.float32),
                                                "vocab": np.array(["image", "tree", "cat"])})
    D = O.Data(str(tmp_path), "cpu", words="caps.npz")
    D.win, D.csig, D.tower = np.load(tmp_path / "kind.npy").astype(bool), np.load(tmp_path / "sig.npy"), None
    D.cdone = np.isin(np.arange(12), [3, 4, 5])  # crops()'s state: three windows already encoded
    D.words_pool()
    assert D.pool.tolist() == [0, 1, 2, 3, 4, 5] and D.held.tolist() == [11]  # the bench keeps its rows
    assert abs(D.win_share - 8 / 11) < 1e-9  # the parent's mix, read before the unencoded windows left
    r = D.draw(np.random.default_rng(0), 4000)
    assert set(r.tolist()) == set(range(6)) and abs(np.isin(r, [3, 4, 5]).mean() - 8 / 11) < 0.03
    assert D.tags(np.array([0, 3])) == [["tree"], ["tree"]]
    txt = D.caption_text(np.array([0, 3, 1]), np.random.default_rng(1))
    assert txt[0] in ("A cat.", "tree.", "A cat. tree.") and txt[2] == "tree."  # no caption yet: its tags alone
    W.build({0: "A cat.", 1: "A rock.", 3: "A tree.", 4: "A sky.", 11: "A held row."}, tmp_path / "next.npz")
    os.replace(tmp_path / "next.npz", tmp_path / "caps.npz")  # the controller's swap of a new merge
    os.utime(tmp_path / "caps.npz", (D.caps.mtime + 5, D.caps.mtime + 5))
    assert D.caps.reload() and not D.caps.reload() and D.caps.has(D.pool).tolist() == [1, 1, 0, 1, 1, 0]
    assert D.caption_text(np.array([1]), np.random.default_rng(1))[0].startswith("A rock.")
    D.hi = np.array([0, 2, 3, 5])  # the taste tilt's rows
    D.lean(0.5)  # Train.cap_share: half of each draw from the captioned rows, the mix of windows kept
    assert [c.tolist() for c in D.cap_k] == [[0, 1], [3, 4]] and D.cap_hi.tolist() == [0, 3]
    r = D.draw(np.random.default_rng(0), 20000)
    assert abs(np.isin(r, [3, 4, 5]).mean() - 8 / 11) < 0.02
    assert abs(np.isin(r, [0, 1, 3, 4]).mean() - (0.5 + 0.5 * 2 / 3)) < 0.02  # two of each kind's three captioned
    t = D.tilted(np.random.default_rng(1), 20000)
    assert set(t.tolist()) == {0, 2, 3, 5} and abs(np.isin(t, [0, 3]).mean() - 0.75) < 0.02
    D.lean(0.0)  # off: every row alike, as before the share existed
    assert abs(np.isin(D.draw(np.random.default_rng(0), 20000), [0, 1, 3, 4]).mean() - 2 / 3) < 0.02

    class Enc:
        def __init__(s, dev):
            pass

        def __call__(s, texts):
            return torch.tensor([[[float(len(t))]] for t in texts])
    monkeypatch.setattr(W, "Encoder", Enc)
    assert D.caption_words(np.array([0]), np.random.default_rng(1)).shape == (1, 1, 1)
    torch.manual_seed(0)  # held CE reads the eval's caption words, not the image vector
    got = O.held(O.Net(O.Arch(**SMALL, words=1, wbias=-8.0)), D, np.array([0, 3, 11]))
    assert {"held_pix_ce", "held_pal_ce", "held_sparse_ce"} <= set(got) and np.isfinite(got["held_pix_ce"])


ENC_CACHED = os.path.isdir(os.path.join(os.environ.get("HF_HUB_CACHE", os.path.expanduser("~/.cache/huggingface/hub")),
                                        "models--Qwen--Qwen3-0.6B"))


@pytest.mark.skipif(not ENC_CACHED, reason="Qwen3-0.6B is not in the HF cache")
def test_encoder_zero_rows_for_padding_and_no_text():
    enc = W.Encoder("cpu")
    h = enc(["A red cat sits on a green mat.", "", "A dog."])
    assert h.shape[0] == 3 and h.shape[2] == 1024 and h.dtype == torch.float16
    on = h.abs().sum(-1) > 0
    assert h.shape[1] == W.BUCKET and on[0, :5].all() and not on[0, -1] and not on[1].any()
    assert 0 < on[2].sum() < on[0].sum()
    assert enc(["", ""]).abs().sum() == 0 and enc(["", ""]).shape[1] == W.BUCKET
    enc.floor = W.WMAX  # --fit's trial: the longest a batch can be
    assert enc(["A dog."]).shape[1] == W.WMAX


def test_deepen_reads_as_its_parent_and_keeps_the_moments():
    """probes/palette/one3_grow.deepen: a words net at twice the depth, the new blocks the identity, reads exactly as
    the shallow one (the words open and adaLN live, so the per-block tables must follow their blocks); every old
    parameter's moments follow it by name, and the new blocks still get a gradient"""
    from pad.gen import config
    spec = importlib.util.spec_from_file_location("one3_grow", "probes/palette/one3_grow.py")
    G = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(G)
    rw = config.load("pad/gen/recipes/one3_words.toml", O.Train)
    rw = dc.replace(rw, arch=dc.replace(rw.arch, **SMALL, words=24, detail_w=16, pk=0, pyr=(), pyr_w=(), pal_w=()))
    torch.manual_seed(0)
    net = O.Net(rw.arch)
    with torch.no_grad():
        net.wbias.normal_(0, 1.0)
        net.ada.weight.normal_(0, 0.1)
        net.ada_blk.normal_(0, 0.1)
    opt = torch.optim.AdamW(net.parameters())
    sum(p.sum() for p in net.parameters()).backward()
    opt.step()
    ck = {"net": net.state_dict(), "ema": torch.optim.swa_utils.AveragedModel(net).state_dict(),
          "opt": opt.state_dict()}
    ck, deep_r = G.deepen(ck, rw, 4)
    deep = O.Net(deep_r.arch)
    deep.load_state_dict(ck["net"])
    net.eval(), deep.eval()
    m, pal, _, taste, geo = _batch()
    x, px, _, _ = O.hide(m, pal, np.random.default_rng(0), 3.0)
    w = _words(2)
    with torch.no_grad():
        assert torch.allclose(net(x, px, w, taste, geo)[0], deep(x, px, w, taste, geo)[0], atol=1e-5)
    o2 = torch.optim.AdamW(deep.parameters())
    o2.load_state_dict(ck["opt"])
    st = {n: o2.state[p] for n, p in deep.named_parameters() if p in o2.state}
    assert torch.equal(st["blocks.2.qkv.weight"]["exp_avg"], opt.state[net.blocks[1].qkv.weight]["exp_avg"])
    assert "blocks.1.qkv.weight" not in st and torch.equal(st["wbias"]["exp_avg"][[0, 2]],
                                                         opt.state[net.wbias]["exp_avg"])
    deep.train()
    lo, _ = O.loss(deep, m, pal, x, px, w, taste, geo)
    lo.backward()
    assert deep.blocks[1].o.weight.grad.abs().sum() > 0 and deep.blocks[3].mlp[2].weight.grad.abs().sum() > 0
