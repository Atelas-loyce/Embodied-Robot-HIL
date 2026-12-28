param(
    [int]$Seed = 42,
    [int]$Domain = 98,
    [ValidateSet("auto", "basalt", "ollama")]
    [string]$Backend = "basalt",
    [ValidateSet("patrol", "unseen")]
    [string]$Scene = "patrol",
    [switch]$WithRviz
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location -LiteralPath $Root

$Port = 16000 + $Domain
$NoRviz = if ($WithRviz) { "0" } else { "1" }
$SimPy = "$HOME\Desktop\机器人强化学习感受一下\luwu_mjlab\.venv\Scripts\python.exe"
$McpPy = Join-Path $Root ".venv\Scripts\python.exe"

$StartedBasalt = $false
if ($Backend -eq "basalt") {
    $BasaltListening = Get-NetTCPConnection -LocalPort 18081 -State Listen -ErrorAction SilentlyContinue
    if (-not $BasaltListening) {
        if (Test-Path "D:\Basalt\Start-Basalt.ps1") {
            Write-Host "[0/3] 正在启动 Basalt (Qwen4-35B-A3B-NVFP4, 32K 上下文 + 多模态视觉, 端口 18081)..." -ForegroundColor Magenta
            # Stop Ollama if running so 12GB VRAM is not split
            Get-Process -Name "ollama" -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue
            Start-Sleep -Seconds 1
            & "D:\Basalt\Start-Basalt.ps1" | Out-Null
            $StartedBasalt = $true
            Write-Host "      等待 Basalt 18081 端口就绪..." -ForegroundColor Gray
            for ($i = 0; $i -lt 45; $i++) {
                if (Get-NetTCPConnection -LocalPort 18081 -State Listen -ErrorAction SilentlyContinue) { break }
                Start-Sleep -Seconds 1
            }
        } else {
            Write-Warning "未找到 D:\Basalt\Start-Basalt.ps1，自动回退到 auto 模式。"
            $Backend = "auto"
        }
    } else {
        Write-Host "[0/3] 检测到 Basalt (端口 18081) 已在运行，直接复用。" -ForegroundColor Magenta
    }
}

Write-Host "[1/3] 正在新窗口启动 WSL2 ROS 2 (SLAM + Nav2, 端口 $Port)..." -ForegroundColor Cyan
$WslCmd = "cd '/mnt/c/Users/Loyce Karina/Desktop/layout试一下/LeKiwi-V04' && source /opt/ros/jazzy/setup.bash && export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp ROS_DOMAIN_ID=$Domain LEKIWI_PORT=$Port LEKIWI_NO_RVIZ=$NoRviz && bash start_explore.sh"
$RosProc = Start-Process -FilePath "wsl.exe" -ArgumentList @("-d", "Ubuntu-24.04", "--", "bash", "-lc", $WslCmd) -PassThru

Write-Host "      等待 WSL2 TCP 桥接端口 $Port 就绪..." -ForegroundColor Gray
$Ready = $false
for ($i = 0; $i -lt 35; $i++) {
    try {
        $tcp = New-Object System.Net.Sockets.TcpClient("127.0.0.1", $Port)
        $tcp.Close()
        $Ready = $true
        break
    } catch {
        Start-Sleep -Seconds 1
    }
}
if (-not $Ready) {
    Write-Warning "WSL2 端口 $Port 未在 30 秒内就绪，请查看弹出的 WSL2 窗口是否有报错。"
}
Start-Sleep -Seconds 3

Write-Host "[2/3] 正在新窗口启动 MuJoCo 3D 仿真 + OpenCV 视觉 (--chat --scene $Scene --seed $Seed)..." -ForegroundColor Cyan
$SimProc = Start-Process -FilePath $SimPy -ArgumentList @("-m", "my_lekiwi_rl.lekiwi_patrol_sim", "--chat", "--scene", "$Scene", "--port", "$Port", "--seed", "$Seed") -WorkingDirectory $Root -PassThru

Write-Host "      等待仿真状态快照就绪 (最多 25 秒)..." -ForegroundColor Gray
$StartTime = Get-Date
$SnapReady = $false
for ($i = 0; $i -lt 50; $i++) {
    if ($SimProc.HasExited) {
        Write-Warning "MuJoCo 仿真进程已提前退出 (ExitCode=$($SimProc.ExitCode))，请检查弹出的 MuJoCo 窗口报错。"
        break
    }
    $fresh = Get-ChildItem -Path (Join-Path $Root ".robot\*\state.json") -ErrorAction SilentlyContinue |
        Where-Object { $_.LastWriteTime -ge $StartTime.AddSeconds(-2) }
    if ($fresh) {
        $SnapReady = $true
        break
    }
    Start-Sleep -Milliseconds 500
}
if (-not $SnapReady -and -not $SimProc.HasExited) {
    Write-Warning "等待仿真快照超时，仍尝试连接对话客户端..."
}

Write-Host "[3/3] 启动感知-决策一体化对话客户端 (Backend=$Backend, 输入 exit 退出)..." -ForegroundColor Green
try {
    & $McpPy -m my_lekiwi_rl.chat_agent --backend $Backend
} finally {
    Write-Host "`n正在关闭 MuJoCo 与 WSL2 ROS 2 子窗口..." -ForegroundColor Yellow
    if ($SimProc -and -not $SimProc.HasExited) { Stop-Process -Id $SimProc.Id -Force -ErrorAction SilentlyContinue }
    if ($RosProc -and -not $RosProc.HasExited) { Stop-Process -Id $RosProc.Id -Force -ErrorAction SilentlyContinue }
}
