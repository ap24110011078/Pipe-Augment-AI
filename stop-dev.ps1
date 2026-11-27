$ErrorActionPreference = "Stop"
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$LogsDir = Join-Path $ScriptDir "dev-logs"
$PidsFile = Join-Path $LogsDir "pids.json"
$Stopped = @()

if (Test-Path $PidsFile) {
    try {
        $Pids = Get-Content $PidsFile -Raw | ConvertFrom-Json
        foreach ($Prop in @("worker_pid", "backend_pid", "frontend_pid")) {
            $PidValue = $Pids.$Prop
            if ($null -ne $PidValue -and $PidValue -gt 0) {
                $Stopped += [int]$PidValue
            }
        }
    } catch {}
}

try {
    $Connections = Get-NetTCPConnection -State Listen -ErrorAction SilentlyContinue |
        Where-Object { $_.LocalPort -in @(3000, 8000, 8001) }
    foreach ($Connection in $Connections) {
        $ListenerPid = [int]$Connection.OwningProcess
        $Process = Get-CimInstance Win32_Process -Filter "ProcessId = $ListenerPid" -ErrorAction SilentlyContinue
        $CommandLine = if ($null -ne $Process) { $Process.CommandLine } else { "" }
        $IsProjectProcess = $CommandLine -match [regex]::Escape($ScriptDir) -or
            $CommandLine -match "ai_worker_server\.py" -or
            $CommandLine -match "app\.main:app" -or
            $CommandLine -match "next.*(dev|start)"
        if ($IsProjectProcess) {
            $Stopped += $ListenerPid
        }
    }
} catch {}

$Stopped = $Stopped | Sort-Object -Unique
foreach ($PidValue in $Stopped) {
    if (Get-Process -Id $PidValue -ErrorAction SilentlyContinue) {
        & cmd.exe /c "taskkill /PID $PidValue /T /F >nul 2>&1"
    }
}

if (Test-Path $PidsFile) {
    Remove-Item $PidsFile -Force -ErrorAction SilentlyContinue
}

Write-Host "[OK] PipeAugment AI development services stopped."
