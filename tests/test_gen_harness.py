"""The harness (pad/gen/harness.py): the rules hold by behaviour, and no new trainer can write its own last.pt."""
import os
import re
import subprocess

import pytest

torch = pytest.importorskip("torch")
import numpy as np

from pad.gen import harness as H

# Trainers that still write their own last.pt, from before the harness. The list only shrinks: port one, delete its line.
LEGACY = ['pad/gen/train.py', 'probes/dcae_dec.py', 'probes/iris_caption.py', 'probes/iris_head.py', 'probes/iris_lora.py', 'probes/objects_m2f.py', 'probes/palette/g10_flow.py', 'probes/palette/g10e_flow.py', 'probes/palette/g2_index.py', 'probes/palette/g9_tree.py', 'probes/palette/infill.py', 'probes/palette/l2_ar.py', 'probes/palette/l4_ar.py', 'probes/palette/links_mdm.py', 'probes/palette/links_mdm2.py', 'probes/palette/links_mdm3.py', 'probes/palette/mdm.py', 'probes/palette/prior_ar_cool.py', 'probes/palette/t4_style.py', 'probes/palette_ar.py', 'probes/palette_complete.py', 'probes/parts_sam_ft.py', 'probes/pix_adv.py', 'probes/pix_render.py', 'probes/pixeldit_ft.py', 'probes/prefix_caption.py', 'probes/sana_ft.py', 'probes/sprite_gate.py', 'probes/token_render.py']


class Clock:
    """each step takes half a train-second"""
    t = 0.0

    def time(self):
        self.t += 0.5
        return self.t


@pytest.fixture(autouse=True)
def small(monkeypatch):
    monkeypatch.setattr(H, "time", Clock())
    monkeypatch.setattr(H, "SAVE_S", 3); monkeypatch.setattr(H, "EVAL_FIRST", 5); monkeypatch.setattr(H, "EVAL_EVERY", 5)


def toy(out, evals=None, bad=None):
    net = torch.nn.Linear(2, 1)
    ema = torch.optim.swa_utils.AveragedModel(net, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(0.9))
    opt = torch.optim.SGD(net.parameters(), 0.01)
    log = []

    def step(i):
        if bad and i == bad:
            net.weight.data.fill_(float("nan"))
        l = net(torch.ones(1, 2)).sum() ** 2
        opt.zero_grad(); l.backward(); opt.step(); ema.update_parameters(net)
        if os.environ.get("TOY_STOP") == str(i):
            open(f"{out}/stop", "w").close()
        return l

    def evaluate(s, t):
        log.append((s, os.path.exists(f"{out}/last.pt") and torch.load(f"{out}/last.pt")["step"]))
        if evals:
            return evals(s, t)
        return H.Eval({"fd": 10.0 - s}, "fd", {"real": [np.zeros((4, 4, 3), np.uint8)], "draw": [np.ones((4, 4, 3), np.uint8)]})

    return net, ema, opt, step, evaluate, log


def run(out, train_s=12, recipe=None, **kw):
    net, ema, opt, step, evaluate, log = toy(out, **kw)
    H.run(str(out), train_s, recipe or {"a": 1}, net, ema, opt, step=step, evaluate=evaluate)
    return log


def test_last_pt_is_written_before_every_eval_and_sheets_exist(tmp_path):
    log = run(tmp_path)
    assert log[0] == (0, False) and all(saved == s for s, saved in log[1:])  # the eval at step s sees last.pt of step s
    assert [p for p in os.listdir(tmp_path) if p.startswith("sheet_")]
    ck = torch.load(tmp_path / "last.pt")
    assert {"net", "ema", "opt", "step", "t", "best", "recipe", "harness"} <= set(ck) and not (tmp_path / "last.pt.tmp").exists()


def test_an_empty_or_ragged_sheet_fails_the_first_eval(tmp_path):
    for sheet in ({}, {"a": [], "b": []}, {"a": [np.zeros((2, 2, 3), np.uint8)], "b": []}, {"a": [np.zeros((2, 2), np.uint8)]}):
        with pytest.raises(ValueError):
            run(tmp_path, evals=lambda s, t, sheet=sheet: H.Eval({"fd": 1.0}, "fd", sheet))


def test_a_later_eval_crash_loses_nothing_and_two_in_a_row_stop(tmp_path):
    def evals(s, t):
        if s == 0:
            return H.Eval({"fd": 1.0}, "fd", {"a": [np.zeros((2, 2, 3), np.uint8)]})
        raise RuntimeError("boom")
    with pytest.raises(SystemExit, match="two evals"):
        run(tmp_path, evals=evals)
    assert torch.load(tmp_path / "last.pt")["step"] > 0


def test_stop_saves_removes_the_file_and_runs_no_eval(tmp_path, monkeypatch):
    monkeypatch.setenv("TOY_STOP", "3")
    log = run(tmp_path, train_s=1000)
    assert [s for s, _ in log] == [0] and not (tmp_path / "stop").exists() and torch.load(tmp_path / "last.pt")["step"] == 4


def test_non_finite_weights_never_overwrite_last_pt(tmp_path):
    with pytest.raises(SystemExit, match="non-finite"):
        run(tmp_path, bad=4)
    assert torch.load(tmp_path / "last.pt")["step"] < 4


def test_resume_repairs_a_stale_best_and_refuses_another_recipe(tmp_path):
    run(tmp_path, train_s=7)
    ck = torch.load(tmp_path / "last.pt"); ck["best"] = 99.0; ck["best_key"] = "fd"; torch.save(ck, tmp_path / "last.pt")
    best = torch.load(tmp_path / "best.pt")["best"]
    net, ema, opt, step, evaluate, _ = toy(tmp_path)
    H.run(str(tmp_path), 8, {"a": 1}, net, ema, opt, step=step, evaluate=evaluate)
    assert torch.load(tmp_path / "last.pt")["best"] <= best
    with pytest.raises(SystemExit, match="another recipe"):
        run(tmp_path, recipe={"a": 2})


def test_a_pre_harness_checkpoint_resumes_and_keeps_its_best(tmp_path):
    net, ema, opt, *_ = toy(tmp_path)
    torch.save({"net": net.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(), "step": 7, "t": 6.0, "best": 3.0}, tmp_path / "last.pt")
    run(tmp_path, train_s=8, evals=lambda s, t: H.Eval({"fd": 10.0}, "fd", {"a": [np.zeros((2, 2, 3), np.uint8)]}))  # never beats 3.0
    ck = torch.load(tmp_path / "last.pt")
    assert ck["step"] > 7 and ck["best"] == 3.0 and ck["best_key"] == "fd" and ck["harness"] == 1


def test_no_new_trainer_writes_its_own_last_pt():
    files = subprocess.run(["git", "ls-files", "*.py"], capture_output=True, text=True).stdout.split()
    own = {f for f in files if f.startswith(("probes/", "pad/")) and os.path.exists(f)
           and re.search(r"torch\.save\(.*(last|{name})|save\(.last\.pt", open(f).read())}
    assert own <= set(LEGACY), f"write the trainer on pad.gen.harness: {sorted(own - set(LEGACY))}"


def test_the_stall_rule_and_metrics_jsonl(tmp_path):
    import json
    vals = iter([(5.0, 1.0), (5.0, 0.9), (5.0, 0.8999), (5.0, 0.95), (4.0, 0.95)])

    def evals(s, t):
        fd, ce = next(vals)
        return H.Eval({"fd": fd, "ce": ce}, "fd", {"a": [np.zeros((2, 2, 3), np.uint8)]}, watch=("ce",))
    run(tmp_path, train_s=21, evals=evals)
    rows = [json.loads(l) for l in open(tmp_path / "metrics.jsonl")]
    assert [r["new_best"] for r in rows] == [["fd", "ce"], ["ce"], [], [], ["fd"]]  # 0.8999 is within STALL_DELTA
    assert [r["stale"] for r in rows] == [0, 0, 1, 2, 0]
    ck = torch.load(tmp_path / "last.pt")
    assert ck["bests"] == {"fd": 4.0, "ce": 0.9} and ck["stale"] == 0


def test_a_kill_during_an_eval_reruns_that_eval_on_resume(tmp_path):
    def killed(s, t):
        if s > 0:
            raise KeyboardInterrupt  # the machine went down after the eval's save, before its metrics line
        return H.Eval({"fd": 1.0}, "fd", {"a": [np.zeros((2, 2, 3), np.uint8)]})
    with pytest.raises(KeyboardInterrupt):
        run(tmp_path, evals=killed)
    saved = torch.load(tmp_path / "last.pt")["step"]
    assert run(tmp_path)[0][0] == saved + 1  # the eval the kill cut off runs after one step, not at the next hour


def test_a_new_knob_off_resumes_and_on_is_refused():
    assert H.recipe_diff({"a": 1}, {"a": 1, "flip": 0.0}) == [] and H.recipe_diff({"a": 1}, {"a": 1, "flip": 0.2})
    assert H.recipe_diff({"arch": {"d": 1}}, {"arch": {"d": 1, "pf": 0}}) == [] and H.recipe_diff({"arch": {"d": 1}}, {"arch": {"d": 2}})


def test_a_plateau_steps_the_lr_down_after_patience_stalled_evals_and_resume_keeps_it(tmp_path):
    def evals(s, t):  # a new best at the first eval only: every later one stalls
        return H.Eval({"fd": 5.0}, "fd", {"a": [np.zeros((2, 2, 3), np.uint8)]})
    net, ema, opt, step, evaluate, _ = toy(tmp_path, evals=evals)
    H.run(str(tmp_path), 21, {"a": 1}, net, ema, opt, step=step, evaluate=evals, plateau=0.5, patience=2)
    import json
    stalled = len([l for l in open(tmp_path / "metrics.jsonl") if not json.loads(l)["new_best"]])
    assert stalled >= 2 and opt.param_groups[0]["lr"] == pytest.approx(0.01 * 0.5 ** (stalled // 2))
    assert torch.load(tmp_path / "last.pt")["opt"]["param_groups"][0]["lr"] == pytest.approx(opt.param_groups[0]["lr"])


def test_a_flat_held_loss_steps_the_lr_and_a_falling_one_does_not(tmp_path, monkeypatch):
    monkeypatch.setattr(H, "PROBE_EVERY", 1); monkeypatch.setattr(H, "PROBE_SPAN", 3)
    reads = iter([1.0, 0.8, 0.6, 0.4, 0.2] + [0.2] * 100)  # falling for 4 train-s, then flat
    net, ema, opt, step, evaluate, _ = toy(tmp_path)
    H.run(str(tmp_path), 12, {"a": 1}, net, ema, opt, step=step, evaluate=evaluate, plateau=0.5, flat=0.01,
          probe=lambda: next(reads))
    import json
    rows = [json.loads(l) for l in open(tmp_path / "probe.jsonl")]
    steps = [r for a, r in zip(rows, rows[1:]) if r["lr"] < a["lr"]]
    assert rows[3]["fall_h"] > 0.01 and rows[3]["lr"] == pytest.approx(0.01)  # still falling: no step
    assert steps and opt.param_groups[0]["lr"] < 0.01  # flat for a span: stepped


def test_init_forks_under_another_recipe_with_its_own_best_and_a_read_at_once(tmp_path):
    run(tmp_path / "a", train_s=7)
    parent = torch.load(tmp_path / "a" / "last.pt")
    net, ema, opt, step, evaluate, log = toy(tmp_path / "b")
    H.run(str(tmp_path / "b"), 9, {"a": 1, "decay": 5}, net, ema, opt, step=step, evaluate=evaluate,
          init=str(tmp_path / "a" / "last.pt"))
    ck = torch.load(tmp_path / "b" / "last.pt")
    assert log[0][0] == parent["step"] + 1 and ck["step"] > parent["step"] and ck["recipe"]["decay"] == 5
    assert (tmp_path / "b" / "best.pt").exists()
    with pytest.raises(SystemExit, match="another recipe"):  # the fork's own last.pt now rules a resume
        run(tmp_path / "b", recipe={"a": 1})


def test_a_fork_without_its_read_evals_on_the_parents_clock_also_after_a_resume(tmp_path):
    run(tmp_path / "a", train_s=7)
    parent = torch.load(tmp_path / "a" / "last.pt")
    kw = dict(init=str(tmp_path / "a" / "last.pt"), fork_eval=False)
    net, ema, opt, step, evaluate, log = toy(tmp_path / "b")
    H.run(str(tmp_path / "b"), 9.5, {"a": 1, "decay": 5}, net, ema, opt, step=step, evaluate=evaluate, **kw)
    first = torch.load(tmp_path / "b" / "last.pt")
    assert log[0][0] - parent["step"] >= 4  # 2 train-s on, at the parent's next point (10), not its first step
    net, ema, opt, step, evaluate, log2 = toy(tmp_path / "c")
    os.makedirs(tmp_path / "c")  # c: the fork's own last.pt before it logged an eval (a VM lost mid-way)
    ck = dict(parent, recipe={"a": 1, "decay": 5}); torch.save(ck, tmp_path / "c" / "last.pt")
    H.run(str(tmp_path / "c"), 9.5, {"a": 1, "decay": 5}, net, ema, opt, step=step, evaluate=evaluate, **kw)
    assert log2[0][0] - parent["step"] >= 4  # a resume with no eval logged yet keeps the parent's clock
    assert first["step"] > parent["step"]


def test_a_fork_past_the_first_eval_with_its_evals_spaced_out_does_not_eval_at_once(tmp_path, monkeypatch):
    run(tmp_path / "a", train_s=7)  # the parent's clock is past EVAL_FIRST (5)
    monkeypatch.setattr(H, "EVAL_EVERY", 100)  # the evals done elsewhere (kg_session.py's second card)
    net, ema, opt, step, evaluate, log = toy(tmp_path / "b")
    H.run(str(tmp_path / "b"), 9.5, {"a": 1}, net, ema, opt, step=step, evaluate=evaluate,
          init=str(tmp_path / "a" / "last.pt"), fork_eval=False)
    assert len(log) == 1  # the end's eval alone, not one at the first step for the EVAL_FIRST the parent passed


def test_a_fork_splits_one_optimiser_group_and_keeps_each_parameters_moments():
    net = torch.nn.Sequential(torch.nn.Linear(3, 4), torch.nn.Linear(4, 2))
    a = torch.optim.AdamW(net.parameters(), 1e-3)
    net(torch.randn(5, 3)).sum().backward(); a.step()
    head = list(net[1].parameters())
    b = torch.optim.AdamW([{"params": list(net[0].parameters())}, {"params": head, "mult": 5.0}], 1e-3)
    H.load_opt(b, a.state_dict(), net)
    assert all(torch.equal(b.state[p]["exp_avg"], a.state[p]["exp_avg"]) for p in net.parameters())
    assert b.param_groups[1]["mult"] == 5.0
