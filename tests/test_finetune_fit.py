"""The loop every SigLIP2 run shares: when it evaluates, what it keeps, and
that a killed run resumes onto the same weights. A two-layer model under a
real peft adapter, on the CPU, so the whole file is about a second."""

import pytest
import torch

from pad import finetune


def run(tmp_path, monkeypatch, *, scores=None, better=None, eval_s=0.0, patience=9,
        resume=False, stop=None, batches=8):
    """(yields, model, w) for one `_fit` over a fixed regression."""
    from peft import LoraConfig, get_peft_model
    monkeypatch.setattr(finetune, "CKPT", tmp_path)
    torch.manual_seed(0)
    model = get_peft_model(torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.Linear(4, 1)),
                           LoraConfig(r=2, lora_alpha=4, lora_dropout=0.0, target_modules=["0"]))
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-2, total_steps=batches)
    g = torch.Generator().manual_seed(1)
    X, y = torch.randn(64, 4, generator=g), torch.randn(64, 1, generator=g)
    # one hole, which a resume has to count past: a batch that failed to decode
    raw = [None if k == 2 else slice(k * 8 % 64, k * 8 % 64 + 8) for k in range(batches + 1)]
    w = {}

    def step(b):
        w.setdefault("first", b.start)
        loss = ((model(X[b]) - y[b]) ** 2).mean()
        return loss, loss.item()

    it = iter(scores) if scores else None
    out = []
    gen = finetune._fit(model, [opt], sched, batches, raw, step, tmp_path / "emb_test",
                        evaluate=(lambda: next(it)) if it else None, better=better,
                        patience=patience, eval_s=eval_s, w=w, resume=resume)
    for y_ in gen:
        out.append(y_)
        if stop and y_[0] == stop:
            gen.close()          # the session dying mid-run
            break
    return out, model, w


def adapter(model):
    from peft import get_peft_model_state_dict
    return {k: v.clone() for k, v in get_peft_model_state_dict(model).items()}


def test_evaluates_on_the_clock_and_at_the_end(tmp_path, monkeypatch):
    """A clock longer than the run is a baseline and a final eval, not one
    per 250 steps."""
    out, *_ = run(tmp_path, monkeypatch, scores=[(0.5,), (0.6,)], eval_s=1e9,
                  better=lambda m, b, _: b is None or m[0] > b[0])
    assert [o[0] for o in out if o[3]] == [0, 8]
    assert (tmp_path / "emb_test" / "last.pt").exists()
    assert (tmp_path / "emb_test" / "best.pt").exists()


def test_patience_stops_and_the_best_adapter_is_restored(tmp_path, monkeypatch):
    scores = [(0.1,), (0.5,), (0.9,), (0.3,), (0.2,), (0.95,)]

    def better(m, b, _):
        return b is None or m[0] > b[0]

    out, model, _ = run(tmp_path, monkeypatch, scores=scores, better=better, patience=2)
    # evals at steps 1-4: best at 2, then two worse, so step 5's 0.95 never runs
    assert [o[0] for o in out] == [0, 1, 2, 3, 4]
    # replay to step 2 to know what the best adapter was
    _, m2, _ = run(tmp_path / "again", monkeypatch, stop=2)
    seen = adapter(m2)
    got = adapter(model)
    assert all(torch.equal(got[k], seen[k]) for k in seen)


def test_the_step_zero_floor_reaches_better(tmp_path, monkeypatch):
    """train_content and train_nouns floor tag AUC against the baseline."""
    calls = []
    run(tmp_path, monkeypatch, scores=[(0.7,), (0.8,)], eval_s=1e9,
        better=lambda m, b, m0: calls.append(m0) or True)
    assert calls == [(0.7,)]


@pytest.mark.parametrize("stop", [1, 3, 6])
def test_a_killed_run_resumes_onto_the_same_weights(tmp_path, monkeypatch, stop):
    _, whole, w_whole = run(tmp_path / "a", monkeypatch)
    run(tmp_path / "b", monkeypatch, stop=stop)
    out, resumed, w = run(tmp_path / "b", monkeypatch, resume=True)
    assert out[0][0] == stop + 1
    # the first-batch weights come back from last.pt, not off a later batch
    assert w == w_whole
    a, b = adapter(whole), adapter(resumed)
    assert all(torch.allclose(a[k], b[k], atol=1e-6) for k in a)
