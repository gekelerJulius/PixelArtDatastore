import dataclasses

import pytest
import torch

from pad.gen import checkpoint, config

RECIPE = "pad/gen/recipes/duo6.toml"


def test_the_shipped_recipes_load():
    t = config.load(RECIPE, config.Train)
    assert t.sampler.refine == "lloyd" and t.duo_acc == (0.6, 0.8) and isinstance(t.pix_lr, float)
    assert config.load("pad/gen/recipes/deploy.toml", config.Draw).sampler.refine == ""
    assert config.load("pad/gen/recipes/eam.toml", config.Eam).sampler.steps == 10


def test_set_overrides_and_rejects_what_is_not_there():
    t = config.load(RECIPE, config.Train, ['train.captions="parts"', "train.sampler.cfg=2"])
    assert t.captions == "parts" and t.sampler.cfg == 2.0
    with pytest.raises(ValueError, match="no such key"):
        config.load(RECIPE, config.Train, ["train.emma=0.99"])
    with pytest.raises(ValueError, match="is not"):
        config.load(RECIPE, config.Train, ['train.ema="high"'])


def test_unknown_and_missing_keys_stop_the_load(tmp_path):
    text = open(RECIPE).read()
    (tmp_path / "extra.toml").write_text(text.replace("rank = 64", "rank = 64\nrank_old = 32"))
    (tmp_path / "missing.toml").write_text(text.replace("rank = 64\n", ""))
    with pytest.raises(ValueError, match="unknown key.*rank_old"):
        config.load(tmp_path / "extra.toml", config.Train)
    with pytest.raises(ValueError, match="missing key.*rank"):
        config.load(tmp_path / "missing.toml", config.Train)


def test_a_resume_refuses_another_recipe_and_takes_a_legacy_one_once(tmp_path, capsys):
    t = config.load(RECIPE, config.Train)
    assert checkpoint.resume(tmp_path, t) is None
    torch.save({"state": {}}, tmp_path / "last.pt")
    assert checkpoint.resume(tmp_path, t) is not None and "predates recipes" in capsys.readouterr().out
    torch.save({"state": {}, "config": config.as_dict(t)}, tmp_path / "last.pt")
    assert checkpoint.resume(tmp_path, t) is not None
    with pytest.raises(SystemExit, match=r"ema: 0.999 -> 0.99"):
        checkpoint.resume(tmp_path, dataclasses.replace(t, ema=0.99))
