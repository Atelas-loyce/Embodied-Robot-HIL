param(
    [int]$Steps = 5000,
    [int]$BatchSize = 8,
    [int]$SaveFreq = 2500,
    [string]$RepoId = "local/lekiwi_grasp_v2",
    [string]$DatasetRoot = "D:\lekiwi_vla\datasets\lekiwi_grasp_v2",
    [string]$OutputDir = "D:\lekiwi_vla\outputs\smolvla_lekiwi_v2",
    [bool]$TrainExpertOnly = $true,
    [switch]$Clean
)

$ErrorActionPreference = "Stop"

# Keep ALL HuggingFace weights, cache, and temp files strictly on D:
$env:HF_HOME = "D:\huggingface"
$env:TMP = "D:\lekiwi_vla\tmp"
$env:TEMP = "D:\lekiwi_vla\tmp"
$env:TOKENIZERS_PARALLELISM = "false"

# Warn if Basalt or Ollama is running and holding VRAM
$vramUsers = Get-Process | Where-Object { $_.ProcessName -match "basalt|ollama" }
if ($vramUsers) {
    Write-Warning "Detected Basalt/Ollama running. Consider stopping them so SmolVLA SFT has full 12GB VRAM."
}

if ($Clean -and (Test-Path $OutputDir)) {
    Remove-Item -Recurse -Force $OutputDir
}

$LocalBaseDir = "D:\huggingface\smolvla_base"
if (-not (Test-Path (Join-Path $LocalBaseDir "model.safetensors"))) {
    Write-Host "Downloading lerobot/smolvla_base to $LocalBaseDir ..." -ForegroundColor Yellow
    & "D:\lekiwi_vla\.venv\Scripts\python.exe" -c "from huggingface_hub import snapshot_download; snapshot_download('lerobot/smolvla_base', local_dir=r'$LocalBaseDir')"
    if ($LASTEXITCODE -ne 0) { throw "Failed to download lerobot/smolvla_base" }
}

Write-Host "=== SmolVLA SFT on LeKiwi (12GB VRAM) ===" -ForegroundColor Cyan
Write-Host "  HF_HOME    : $env:HF_HOME"
Write-Host "  BaseModel  : $LocalBaseDir"
Write-Host "  Dataset    : $DatasetRoot"
Write-Host "  OutputDir  : $OutputDir"
Write-Host "  Batch/Steps: batch_size=$BatchSize, steps=$Steps"

$expertFlag = if ($TrainExpertOnly) { "true" } else { "false" }

& "D:\lekiwi_vla\.venv\Scripts\lerobot-train.exe" `
    --policy.path="$LocalBaseDir" `
    --dataset.repo_id="$RepoId" `
    --dataset.root="$DatasetRoot" `
    --output_dir="$OutputDir" `
    --job_name=smolvla_lekiwi_v2 `
    --policy.device=cuda `
    --policy.use_amp=true `
    --policy.freeze_vision_encoder=true `
    --policy.train_expert_only=$expertFlag `
    --policy.push_to_hub=false `
    --batch_size=$BatchSize `
    --num_workers=0 `
    --steps=$Steps `
    --save_freq=$SaveFreq `
    --log_freq=100 `
    --trackio.enable=false
