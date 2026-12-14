import torch, torch.nn as nn, torch.nn.functional as F
print("torch", torch.__version__, "avail", torch.cuda.is_available())
def trial(name, fn):
    try:
        y = fn(); torch.cuda.synchronize()
        print(f"OK   {name} -> {tuple(y.shape)} finite={bool(torch.isfinite(y).all())}")
    except Exception as e:
        print(f"FAIL {name}: {type(e).__name__}: {str(e)[:160]}")
for dt in (torch.float16, torch.bfloat16):
    x = torch.randn(1,128,512,512,device="cuda",dtype=dt)
    w = torch.randn(128,128,3,3,device="cuda",dtype=dt); b = torch.randn(128,device="cuda",dtype=dt)
    trial(f"biased conv 128@512 {dt}", lambda x=x,w=w,b=b: F.conv2d(x,w,b,padding=1))
    x2 = torch.randn(1,128,512,512,device="cuda",dtype=dt)
    w2 = torch.randn(256,128,3,3,device="cuda",dtype=dt); b2 = torch.randn(256,device="cuda",dtype=dt)
    trial(f"downsample stride2 {dt}", lambda x=x2,w=w2,b=b2: F.conv2d(x,w,b,stride=2,padding=1))
    blk = nn.Sequential(nn.GroupNorm(32,128), nn.SiLU(), nn.Conv2d(128,128,3,padding=1,bias=True)).cuda().to(dt)
    trial(f"resnetblock-ish {dt}", lambda blk=blk,x=x: blk(x.float().to(dt)))
    xc = torch.randn(1,128,256,256,device="cuda",dtype=dt).to(memory_format=torch.channels_last)
    wc = torch.randn(128,128,3,3,device="cuda",dtype=dt).to(memory_format=torch.channels_last)
    trial(f"channels_last conv {dt}", lambda x=xc,w=wc: F.conv2d(x,w,padding=1))
print("CONV2_DONE")
