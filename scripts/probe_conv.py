"""Isolate the BF16 VAE conv HIP launch failure on gfx1031."""
import torch
import torch.nn.functional as F

print("torch", torch.__version__, "avail", torch.cuda.is_available())


def trial(name, fn):
    try:
        y = fn()
        torch.cuda.synchronize()
        print(f"OK   {name} -> {tuple(y.shape)} {y.dtype} finite={bool(torch.isfinite(y).all())}")
    except Exception as e:
        print(f"FAIL {name}: {type(e).__name__}: {e}")


for dt in (torch.float16, torch.bfloat16):
    x4 = torch.randn(1, 4, 512, 512, device="cuda", dtype=dt)
    w = torch.randn(128, 4, 3, 3, device="cuda", dtype=dt)
    trial(f"conv_in 4->128 {dt}", lambda x=x4, w=w: F.conv2d(x, w, padding=1))
    x128 = torch.randn(1, 128, 256, 256, device="cuda", dtype=dt)
    w2 = torch.randn(128, 128, 3, 3, device="cuda", dtype=dt)
    trial(f"resnet 128->128 {dt}", lambda x=x128, w=w2: F.conv2d(x, w, padding=1))
    xg = torch.randn(1, 128, 256, 256, device="cuda", dtype=dt)
    wg = torch.randn(128, 1, 3, 3, device="cuda", dtype=dt)
    trial(f"depthwise-group {dt}", lambda x=xg, w=wg, padding=1: F.conv2d(x, w, padding=1, groups=128))
print("CONV_PROBE_DONE")
