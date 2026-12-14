import time
import torch

print("torch:", torch.__version__)
print("hip:", getattr(torch.version, "hip", None))
print("cuda_available:", torch.cuda.is_available())
if not torch.cuda.is_available():
    raise SystemExit("NO GPU - abort probe")
print("device:", torch.cuda.get_device_name(0))
print("capability:", torch.cuda.get_device_capability(0))
print("vram_total_GB:", round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2))

def bench(name, fn, reps=5):
    fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(reps):
        fn()
    end.record()
    torch.cuda.synchronize()
    dt = start.elapsed_time(end) / reps
    print(f"{name}: {dt:.2f} ms/iter")

a = torch.randn(4096, 4096, device="cuda", dtype=torch.float16)
b = torch.randn(4096, 4096, device="cuda", dtype=torch.float16)
bench("matmul fp16 4096", lambda: a @ b)
ab = a.to(torch.bfloat16); bb = b.to(torch.bfloat16)
bench("matmul bf16 4096", lambda: ab @ bb)
x = torch.randn(1, 64, 256, 256, device="cuda", dtype=torch.float16)
conv = torch.nn.Conv2d(64, 64, 3, padding=1).cuda().half()
bench("conv fp16 64ch 256px", lambda: conv(x))
q = torch.randn(2, 8, 128, 64, device="cuda", dtype=torch.float16)
bench("sdpa fp16", lambda: torch.nn.functional.scaled_dot_product_attention(q, q, q))
print("peak_allocated_GB:", round(torch.cuda.max_memory_allocated() / 1e9, 3))
print("peak_reserved_GB:", round(torch.cuda.max_memory_reserved() / 1e9, 3))
print("PROBE_OK")
