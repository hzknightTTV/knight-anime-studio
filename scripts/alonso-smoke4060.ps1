$ErrorActionPreference = 'Continue'
Set-Location C:\Users\1\knight-anime-studio
$env:KNIGHT_LAB_ROOT = 'C:\Users\1\knight-anime-studio'
$env:CUDA_VISIBLE_DEVICES = '0'   # RTX 4060 8GB (torch order: 0=4060, 1=2060)
$env:PYTORCH_CUDA_ALLOC_CONF = 'expandable_segments:True'
$env:PYTHONUNBUFFERED = '1'
$log = 'outputs\smoke_cuda4060.log'
New-Item -ItemType Directory -Force outputs\smoke_cuda4060 | Out-Null
& env-cuda\Scripts\python.exe scripts\run_decompose.py --input seethrough-src\common\assets\test_image.png --char-id smoke4060 --out-full outputs\smoke_cuda4060 --skip-head --resolution 512 --steps 8 --depth-resolution 512 --depth-steps 1 --group-offload --metrics-out outputs\smoke_cuda4060\metrics.json *> $log
Write-Output "SMOKE4060_EXIT=$LASTEXITCODE"
Get-Content $log -Tail 6
