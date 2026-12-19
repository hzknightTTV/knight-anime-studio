# Install ComfyUI's backend into an isolated venv on the RX 6700 XT (ROCm gfx1031).
$ErrorActionPreference = 'Continue'
$lab = 'D:\ChatGPT-Work\knight\knight-2d-lab'
Set-Location $lab
$uv = 'C:\Users\hzknight\.local\bin\uv.exe'
$py = "$lab\env-comfy\Scripts\python.exe"

if (-not (Test-Path $py)) {
  & $uv venv --python 3.12 "$lab\env-comfy"
}
Write-Output '--- torch rocm ---'
& $uv pip install --python $py --index-url https://repo.amd.com/rocm/whl-multi-arch/ `
  "torch==2.9.1+rocm7.13.0" "amd-torch-device-gfx1031==2.9.1+rocm7.13.0" `
  "torchvision==0.24.0+rocm7.13.0" "amd-torchvision-device-gfx1031==0.24.0+rocm7.13.0"
Write-Output "torch install exit: $LASTEXITCODE"
Write-Output '--- comfy requirements ---'
& $uv pip install --python $py -r "$lab\comfy-src\requirements.txt" --index-strategy unsafe-best-match `
  --index https://repo.amd.com/rocm/whl-multi-arch/ --index https://pypi.org/simple
Write-Output "requirements exit: $LASTEXITCODE"
& $py -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '-')"
Write-Output 'COMFY_ENV_DONE'
