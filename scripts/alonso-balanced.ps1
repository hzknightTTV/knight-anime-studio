$ErrorActionPreference = 'Continue'
Set-Location C:\Users\1\knight-anime-studio
$env:KNIGHT_LAB_ROOT = 'C:\Users\1\knight-anime-studio'
$env:CUDA_VISIBLE_DEVICES = '1'
$env:PYTORCH_CUDA_ALLOC_CONF = 'expandable_segments:True'
$env:PYTHONUNBUFFERED = '1'
$log = 'outputs\balanced_test.log'
New-Item -ItemType Directory -Force outputs\balanced_test | Out-Null
& env-cuda\Scripts\python.exe scripts\run_decompose.py --input seethrough-src\common\assets\test_image.png --char-id bal --out-full outputs\balanced_test\full --out-head outputs\balanced_test\head --resolution 1024 --steps 18 --head-steps 14 --depth-resolution 512 --depth-steps 1 --group-offload --psd --metrics-out outputs\balanced_test\metrics.json *> $log
Write-Output "BALANCED_EXIT=$LASTEXITCODE"
Get-Content $log -Tail 12
