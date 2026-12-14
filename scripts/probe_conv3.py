import torch, torch.nn as nn, torch.nn.functional as F
print("torch", torch.__version__, "avail", torch.cuda.is_available())
def trial(name, fn):
    try:
        y = fn(); torch.cuda.synchronize()
        print(f"OK   {name} -> {tuple(y.shape)} finite={bool(torch.isfinite(y).all())}")
    except Exception as e:
        print(f"FAIL {name}: {type(e).__name__}: {str(e)[:140]}")
dt = torch.float16
for bs in (1, 4):
    for cin, res in ((512,64),(256,128),(128,256)):
        x = torch.randn(bs,cin,res,res,device="cuda",dtype=dt)
        m = nn.Conv2d(cin,cin,3,padding=1,bias=True).cuda().to(dt)
        trial(f"dec conv b{bs} {cin}@{res}", lambda m=m,x=x: m(x))
        xc = x.to(memory_format=torch.channels_last)
        trial(f"dec conv CH-input b{bs} {cin}@{res}", lambda m=m,x=xc: m(x))
        up = lambda m=m,x=x: m(F.interpolate(x, scale_factor=2, mode="nearest"))
        trial(f"upsample+conv b{bs} {cin}@{res}", up)
print("CONV3_DONE")
