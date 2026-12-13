"""todo/190 gate 1 (run: SIDE=1024|768 env -u PYTHONPATH PYTHONPATH=. .venv/bin/python probes/turbo_step.py): memory and time of one full-backprop step through Turbo's 4 calls at SIDE^2, int8 base, rank-64
LoRA, full activation checkpointing (the trainer's policy). Then a DMD fake-score step on the same card: a second
LoRA's flow loss at one noised x0. Content does not move memory or time, so the caption is random tokens."""
import os
import time

import torch

from pad.gen import iris

iris.DIR = "scratchpad/iris/turbo"
SIDE = int(os.environ.get("SIDE", "1024"))
L = 160  # a long scene caption's real tokens
SIG = [1, 0.938, 0.833, 0.625]


def mem():
    return torch.cuda.max_memory_allocated() / 2**30


model = iris.load(iris.config(), "int8")
model = iris.add_lora(model, 64)
model.activation_checkpointing = "full"
model.train()
names = [n for n, p in model.named_parameters() if "lora_" in n]
for n, p in model.named_parameters():
    p.requires_grad_("lora_" in n)
nlora = sum(p.numel() for n, p in model.named_parameters() if "lora_" in n)
print(f"lora params {nlora / 1e6:.1f}M = {nlora * 4 / 2**30:.2f} GB fp32, +{nlora * 8 / 2**30:.2f} GB Adam", flush=True)
opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-6)
y = torch.randn(L, 12, 2560, device="cuda", dtype=torch.bfloat16)
torch.cuda.reset_peak_memory_stats()
print(f"base+lora+adam resident {torch.cuda.memory_allocated() / 2**30:.2f} GB", flush=True)

for keep in (1, 2, 4):  # gradient through the last KEEP calls; the earlier ones run no_grad
    for rep in range(2):
        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); t0 = time.time()
        x = torch.randn(1, 3, SIDE, SIDE, device="cuda")
        for i, (s, t) in enumerate(zip(SIG, SIG[1:] + [0.0])):
            with torch.set_grad_enabled(i >= 4 - keep):
                v = iris.forward(model, x, torch.tensor([s], device="cuda"), y).float()
                x0 = x - s * v
                x = x0 if t == 0 else (1 - t) * x0 + t * torch.randn_like(x0)  # Turbo's re-noise between calls
        x.square().mean().backward()
        opt.step(); opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        print(f"G step, grad through {keep} of 4 calls at {SIDE}^2: {time.time() - t0:.1f}s peak {mem():.2f} GB", flush=True)

# DMD's fake score: its own LoRA would be a second adapter; its step costs one flow-loss forward+backward, so time it
# on this adapter as a stand-in (memory: +nlora*16 bytes for a second adapter's weights, grads and Adam)
for rep in range(2):
    torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); t0 = time.time()
    x0 = torch.randn(1, 3, SIDE, SIDE, device="cuda")
    t = torch.rand(1, device="cuda")
    e = torch.randn_like(x0)
    v = iris.forward(model, (1 - t) * x0 + t * e, t, y).float()
    (v - (e - x0)).square().mean().backward()
    opt.step(); opt.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    print(f"fake-score step at {SIDE}^2: {time.time() - t0:.1f}s peak {mem():.2f} GB", flush=True)
with torch.no_grad():
    for rep in range(2):
        torch.cuda.synchronize(); t0 = time.time()
        iris.forward(model, x0, t, y)
        torch.cuda.synchronize()
        print(f"one no-grad call (a real-score read) at {SIDE}^2: {time.time() - t0:.2f}s", flush=True)
print("STEP DONE")
