"""bf16 / fp16 / fp32 matmul and conv+attention rates on the card at hand (util.amp_dtype's numbers: a T4 emulates
bf16 at a tenth of fp16). Run on a Colab T4: `colab run --gpu T4 probes/amp_bench.py`."""
import torch, time
print(torch.__version__, torch.cuda.get_device_name(), torch.cuda.get_device_capability(), "is_bf16_supported", torch.cuda.is_bf16_supported(), torch.cuda.is_bf16_supported(including_emulation=False))
a = torch.randn(4096, 4096, device="cuda"); b = torch.randn(4096, 4096, device="cuda")
for dt in (torch.float32, torch.float16, torch.bfloat16):
    with torch.autocast("cuda", dt, enabled=dt != torch.float32):
        for _ in range(3): (a @ b)
        torch.cuda.synchronize(); t = time.time()
        for _ in range(20): (a @ b)
        torch.cuda.synchronize(); dt_ = (time.time() - t) / 20
    print(f"{str(dt):15s} {2 * 4096**3 / dt_ / 1e12:6.1f} TFLOP/s")
# conv + attention, closer to one3's blocks
x = torch.randn(32, 256, 64, 64, device="cuda"); c = torch.nn.Conv2d(256, 256, 3, padding=1).cuda()
q = torch.randn(32, 8, 1024, 64, device="cuda")
for dt in (torch.float16, torch.bfloat16):
    with torch.autocast("cuda", dt):
        for _ in range(2): c(x); torch.nn.functional.scaled_dot_product_attention(q, q, q)
        torch.cuda.synchronize(); t = time.time()
        for _ in range(10): c(x); torch.nn.functional.scaled_dot_product_attention(q, q, q)
        torch.cuda.synchronize(); print(f"{str(dt):15s} conv+sdpa {(time.time() - t) / 10 * 1000:7.1f} ms")
