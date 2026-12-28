param(
    [switch]$Headless
)

$ErrorActionPreference = "Stop"
$env:HF_HOME = "D:\huggingface"
$env:TMP = "D:\lekiwi_vla\tmp"
$env:TEMP = "D:\lekiwi_vla\tmp"
$env:TOKENIZERS_PARALLELISM = "false"

Set-Location -LiteralPath $PSScriptRoot

$argsList = @("-m", "my_lekiwi_rl.play_open_vocab_grasp")
if ($Headless) {
    $argsList += "--headless"
}

& "D:\lekiwi_vla\.venv\Scripts\python.exe" @argsList
