param(
    [ValidateSet("basalt", "ollama", "auto")]
    [string]$Backend = "basalt",
    [switch]$HeadlessTest
)

$ErrorActionPreference = "Stop"
$env:HF_HOME = "D:\huggingface"
$env:TMP = "D:\lekiwi_vla\tmp"
$env:TEMP = "D:\lekiwi_vla\tmp"
$env:TOKENIZERS_PARALLELISM = "false"

Set-Location -LiteralPath $PSScriptRoot

function Test-PortOpen([int]$Port) {
    try {
        $c = New-Object System.Net.Sockets.TcpClient
        $ar = $c.BeginConnect("127.0.0.1", $Port, $null, $null)
        $ok = $ar.AsyncWaitHandle.WaitOne(500)
        if ($ok) { $c.EndConnect($ar) }
        $c.Close()
        return $ok
    } catch {
        return $false
    }
}

$basaltProc = $null
if ($Backend -in @("basalt", "auto")) {
    if (Test-PortOpen 18081) {
        Write-Host "[1/2] 检测到 Basalt (端口 18081) 已在运行，直接复用。" -ForegroundColor Green
    } else {
        $basaltRoot = "D:\Basalt"
        $basaltRelease = Join-Path $basaltRoot "0.7.3\basalt-v0.7.3-windows-x64"
        $basaltExe = Join-Path $basaltRelease "bin\basalt.exe"
        $basaltModel = Join-Path $basaltRoot "models\Qwen4-35B-A3B-NVFP4.basalt"
        if ((Test-Path $basaltExe) -and (Test-Path $basaltModel)) {
            Write-Host "[1/2] 正在后台启动 Basalt Qwen4-35B-A3B (8K ctx / 6.0GB 显存 / 512MB RAM护栏)..." -ForegroundColor Cyan
            $env:PATH = "D:\Strata\components\shapes\q4_lite\engine\0.1.77-windows-x86_64-cuda-cuda13;" + $env:PATH
            $env:NO_PROXY = "127.0.0.1,localhost"
            $oldProfile = $env:USERPROFILE
            $env:USERPROFILE = $basaltRoot
            New-Item -ItemType Directory -Force -Path (Join-Path $basaltRoot "logs") | Out-Null
            Start-Process -FilePath $basaltExe -WorkingDirectory $basaltRelease -ArgumentList @(
                "serve", $basaltModel,
                "--host", "127.0.0.1", "--port", "18081",
                "--kv", "int8", "--max-context", "8192",
                "--vision", "dynamic", "--ram-reserve-mib", "512",
                "--resident-budget-gib", "6.0"
            ) -WindowStyle Hidden `
              -RedirectStandardOutput (Join-Path $basaltRoot "logs\indoor.out.log") `
              -RedirectStandardError (Join-Path $basaltRoot "logs\indoor.err.log") | Out-Null
            $env:USERPROFILE = $oldProfile
            $ready = $false
            for ($i = 0; $i -lt 90; $i++) {
                Start-Sleep -Seconds 1
                if (Test-PortOpen 18081) { $ready = $true; break }
            }
            if (-not $ready) {
                Write-Warning "Basalt 90 秒未就绪，将尝试回退到 Ollama。"
                if ($Backend -eq "basalt") { $Backend = "auto" }
            }
        }
    }
}

Write-Host "[2/2] 启动 LeKiwi 双系统室内具身 Agent (VLM + GroundingDINO + RGB-D + IK)..." -ForegroundColor Cyan
$argsList = @("-m", "my_lekiwi_rl.indoor_vlm_agent", "--backend", $Backend)
if ($HeadlessTest) {
    $argsList += "--headless-test"
}

& "D:\lekiwi_vla\.venv\Scripts\python.exe" @argsList
