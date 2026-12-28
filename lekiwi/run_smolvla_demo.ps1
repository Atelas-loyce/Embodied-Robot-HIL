param(
    [string]$Checkpoint = "D:\lekiwi_vla\outputs\smolvla_lekiwi_v2\checkpoints\last\pretrained_model",
    [switch]$Headless,
    [int]$Episodes = 12,
    [int]$NActionSteps = 10
)

$ErrorActionPreference = "Stop"
$env:HF_HOME = "D:\huggingface"
$env:TMP = "D:\lekiwi_vla\tmp"
$env:TEMP = "D:\lekiwi_vla\tmp"
$env:TOKENIZERS_PARALLELISM = "false"

Set-Location -LiteralPath $PSScriptRoot

$argsList = @("-m", "my_lekiwi_rl.play_smolvla", "--checkpoint", $Checkpoint, "--n-action-steps", "$NActionSteps")
if ($Headless) {
    $argsList += @("--headless", "--episodes", "$Episodes")
}

& "D:\lekiwi_vla\.venv\Scripts\python.exe" @argsList
