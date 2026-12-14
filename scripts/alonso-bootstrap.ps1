# KNIGHT ANIME STUDIO - ALONSO CUDA bootstrap (See-through smoke on RTX 4060).
# Run detached from HZKNIGHT via SSH. Logs to bootstrap.log in the workdir.
$ErrorActionPreference = 'Continue'
$Root = 'C:\Users\1\knight-anime-studio'
Set-Location $Root
$env:KNIGHT_LAB_ROOT = $Root
$env:HF_HOME = "$Root\hf-cache"
$env:HF_XET_HIGH_PERFORMANCE = '1'
$env:PYTORCH_ALLOC_CONF = 'expandable_segments:True'

function Log([string]$m) {
    $t = "[{0}] {1}" -f (Get-Date -Format 'yyyy-MM-dd HH:mm:ss'), $m
    Write-Host $t
    Add-Content -Path "$Root\bootstrap.log" -Value $t
}

Log '=== CUDA bootstrap start ==='
nvidia-smi --query-gpu=index,name,memory.total,memory.free,utilization.gpu --format=csv 2>&1 | ForEach-Object { Log "GPU $_" }

# --- venv (uv preferred, else py/python venv) ---
$Py = "$Root\env-cuda\Scripts\python.exe"
$Uv = Get-Command uv -ErrorAction SilentlyContinue
if (-not (Test-Path $Py)) {
    if ($Uv) {
        Log "uv found: $(uv --version)"
        uv venv --python 3.12 "$Root\env-cuda" --clear 2>&1 | ForEach-Object { Log "uv $_" }
    } else {
        Log 'uv not found, falling back to py/python venv'
        $cand = $null
        foreach ($args in @('-3.12', '-3.11')) {
            & py @args --version 2>$null
            if ($LASTEXITCODE -eq 0) { $cand = $args; break }
        }
        if ($cand) { & py $cand -m venv "$Root\env-cuda" }
        else { python -m venv "$Root\env-cuda" }
    }
}
if (-not (Test-Path $Py)) { Log 'FAILED: venv python missing'; exit 1 }
Log "python: $(& $Py --version 2>&1)"

# --- packages (torch CUDA first, then inference stack) ---
function PipInstall([string[]]$Pkgs, [string]$Label) {
    Log "pip install [$Label]: $($Pkgs -join ' ')"
    if ($Uv) {
        uv pip install --python $Py --index-url https://download.pytorch.org/whl/cu128 --extra-index-url https://pypi.org/simple @Pkgs 2>&1 | ForEach-Object { Log "pip $_" }
    } else {
        & $Py -m pip install @Pkgs 2>&1 | ForEach-Object { Log "pip $_" }
    }
}
if ($Uv) {
    Log 'installing torch cu128 via uv'
    uv pip install --python $Py --index-url https://download.pytorch.org/whl/cu128 --extra-index-url https://pypi.org/simple 'torch==2.8.0+cu128' 'torchvision==0.23.0+cu128' 2>&1 | ForEach-Object { Log "torch $_" }
} else {
    & $Py -m pip install --index-url https://download.pytorch.org/whl/cu128 'torch==2.8.0+cu128' 'torchvision==0.23.0+cu128' 2>&1 | ForEach-Object { Log "torch $_" }
}
PipInstall @('diffusers==0.37.0', 'transformers==5.0.0', 'accelerate==1.13.0', 'safetensors==0.7.0', 'einops', 'omegaconf', 'kornia==0.8.2', 'psd-tools[composite]==1.14.2', 'opencv-python-headless', 'scikit-image', 'scipy', 'huggingface_hub', 'timm', 'pycocotools', 'matplotlib', 'pandas', 'scikit-learn') 'stack'
& $Py -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '-')" 2>&1 | ForEach-Object { Log "torchcheck $_" }

# --- sources ---
if (-not (Test-Path "$Root\seethrough-src\.git")) {
    git clone --depth 1 https://github.com/shitagaki-lab/see-through "$Root\seethrough-src" 2>&1 | ForEach-Object { Log "clone $_" }
}
Log "see-through HEAD: $(git -C $Root\seethrough-src log -1 --oneline 2>&1)"

# --- patch (FP16 standard lab config) ---
& $Py "$Root\scripts\patch_seethrough_fp16.py" 2>&1 | ForEach-Object { Log "patch $_" }

# --- smoke on RTX 4060 (device index 1): group offload is native-safe on CUDA ---
$env:CUDA_VISIBLE_DEVICES = '1'
Log 'smoke start: 512px/8 steps on 4060 (index 1), group offload'
& $Py "$Root\scripts\run_decompose.py" --input "$Root\seethrough-src\common\assets\test_image.png" --char-id smoke --out-full "$Root\outputs\smoke_cuda4060\full" --skip-head --resolution 512 --steps 8 --depth-resolution 512 --depth-steps 1 --group-offload --metrics-out "$Root\outputs\smoke_cuda4060\metrics.json" 2>&1 | ForEach-Object { Log "smoke $_" }
Log "smoke exit=$LASTEXITCODE"
if (Test-Path "$Root\outputs\smoke_cuda4060\metrics.json") { Log 'BOOTSTRAP_DONE' } else { Log 'BOOTSTRAP_FAILED_NO_METRICS' }
