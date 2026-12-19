$ErrorActionPreference = 'Continue'
Set-Location C:\Users\1\knight-anime-studio
$env:CUDA_VISIBLE_DEVICES = '1'   # RTX 2060 12GB (torch order: 0=4060, 1=2060)
$env:PYTORCH_CUDA_ALLOC_CONF = 'expandable_segments:True'
$env:PYTHONUNBUFFERED = '1'
$log = 'outputs\smoke_cuda2060.log'
New-Item -ItemType Directory -Force outputs\smoke_cuda2060 | Out-Null
& env-cuda\Scripts\python.exe scripts\run_decompose.py --input seethrough-src\common\assets\test_image.png --char-id smoke --out-full outputs\smoke_cuda2060 --skip-head --resolution 512 --steps 8 --depth-resolution 512 --depth-steps 1 --metrics-out outputs\smoke_cuda2060\metrics.json *> $log
Write-Output "SMOKE_EXIT=$LASTEXITCODE"
Get-Content $log -Tail 25
