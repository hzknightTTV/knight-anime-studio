# Generate a batch of KNIGHT Operator candidates with varied seeds/prompt flavors.
# Usage: powershell -ExecutionPolicy Bypass -File scripts\gen_candidates.ps1
$ErrorActionPreference = 'Continue'
$lab = 'D:\ChatGPT-Work\knight\knight-2d-lab'
Set-Location $lab
$venv = 'env-seethrough\Scripts\python.exe'
$model = 'G:\LocalLLM\huggingface-cache\hub\models--OnomaAIResearch--Illustrious-XL-v2.0\snapshots\69459c1fe6f46db41ab31e6114f05acc0e06bcaa\Illustrious-XL-v2.0.safetensors'
$out = "$lab\outputs\studio\knight_operator\cand"
New-Item -ItemType Directory -Force $out | Out-Null

$base = 'masterpiece, best quality, very aesthetic, absurdres, white background, simple background, full body, standing, whole body, head to toe, 1girl, solo, front view, looking at viewer'
$style = 'mature female, beautiful face, detailed eyes, eyelashes, glossy lips, black hair, red hair streak, heterochromia, blue eye, red eye, futuristic armor bodysuit, red accents, armored boots, soft shading, intricate details, cinematic lighting, professional illustration'
$curvy = 'adult woman, tall, curvy, wide hips, long legs, beautiful face, detailed eyes, black hair, red hair streak, heterochromia, sleek futuristic armor, form-fitting bodysuit, red glowing accents, armored boots, glossy shading, intricate details, dramatic lighting, ultra-detailed'
$paint = 'adult woman, elegant pose, serene expression, detailed eyes, black hair with red streak, heterochromia eyes, ornate futuristic armor, black and crimson, gold accents, armored heels, painterly, soft lighting, depth of field, highly detailed'

$jobs = @(
  @{ n = 'a7';   seed = 7;   prompt = "$base, $style" },
  @{ n = 'a123'; seed = 123; prompt = "$base, $style" },
  @{ n = 'b21';  seed = 21;  prompt = "$base, $curvy" },
  @{ n = 'b314'; seed = 314; prompt = "$base, $curvy" },
  @{ n = 'c99';  seed = 99;  prompt = "$base, $paint" }
)
foreach ($j in $jobs) {
  if (Test-Path "$out\$($j.n).png") { Write-Output "=== skip $($j.n) (exists) ==="; continue }
  Write-Output "=== candidate $($j.n) seed=$($j.seed) ==="
  & $venv scripts\gen_characters.py --prompt $j.prompt --negative 'lowres, bad anatomy, bad hands, worst quality, low quality, blurry, multiple people, cropped, out of frame, close-up, upper body, portrait, mask, covered mouth' --out "$out\$($j.n).png" --seed $j.seed --model $model --steps 32 --cfg 5.5 --scheduler dpmpp_2m_karras --width 832 --height 1216 2>&1 | Select-String -Pattern '\[gen\] saved|GEN_OK|Error|Traceback' | ForEach-Object { $_.Line }
}
Write-Output 'CANDIDATES_DONE'
