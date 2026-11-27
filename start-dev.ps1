<#
.SYNOPSIS
    PipeAugment AI - reliable local development launcher.
#>

$ErrorActionPreference = "Stop"
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $ScriptDir

$LogsDir = Join-Path $ScriptDir "dev-logs"
$PidsFile = Join-Path $LogsDir "pids.json"
$StopScript = Join-Path $ScriptDir "stop-dev.ps1"
$BackendPython = Join-Path $ScriptDir "backend\.venv\Scripts\python.exe"
$AiPython = Join-Path $ScriptDir ".venv-ai\Scripts\python.exe"
$FrontendDir = Join-Path $ScriptDir "frontend"
$FrontendModules = Join-Path $FrontendDir "node_modules"

New-Item -ItemType Directory -Force -Path $LogsDir | Out-Null

Write-Host "=========================================================="
Write-Host "         PIPEAUGMENT AI - LOCAL DEV LAUNCHER"
Write-Host "=========================================================="

if (-not (Test-Path $BackendPython)) {
    throw "Backend environment missing: $BackendPython"
}
if (-not (Test-Path $FrontendModules)) {
    throw "Frontend dependencies missing. Run: cd frontend; npm install"
}

& $BackendPython -m pip show fastapi uvicorn *> $null
if ($LASTEXITCODE -ne 0) {
    throw "Backend dependencies are incomplete. Run: backend\.venv\Scripts\python.exe -m pip install -r backend\requirements.txt"
}

$AiRuntimeReady = Test-Path $AiPython
if ($AiRuntimeReady) {
    & $AiPython -m pip show torch torchvision opencv-python-headless diffusers transformers accelerate lpips scikit-image *> $null
    $AiRuntimeReady = $LASTEXITCODE -eq 0
}

Write-Host "[OK] Backend Python environment" -ForegroundColor Green
Write-Host "[OK] Frontend dependencies" -ForegroundColor Green
if ($AiRuntimeReady) {
    Write-Host "[OK] AI GPU environment" -ForegroundColor Green
} else {
    Write-Host "[WARN] AI environment is missing or incomplete; starting without the warm worker." -ForegroundColor Yellow
    Write-Host "       Run .\setup-ai.ps1 to enable generative and GPU features."
}

if (Test-Path $StopScript) {
    & $StopScript *> $null
}
Start-Sleep -Seconds 1

$WorkerProc = $null
$BackendProc = $null
$FrontendProc = $null

function Stop-LaunchedProcesses {
    foreach ($Proc in @($FrontendProc, $BackendProc, $WorkerProc)) {
        if ($null -ne $Proc) {
            try {
                & cmd.exe /c "taskkill /PID $($Proc.Id) /T /F >nul 2>&1"
            } catch {}
        }
    }
}

$WorkerOut = Join-Path $LogsDir "worker.out.log"
$WorkerErr = Join-Path $LogsDir "worker.err.log"
$BackendOut = Join-Path $LogsDir "backend.out.log"
$BackendErr = Join-Path $LogsDir "backend.err.log"
$FrontendOut = Join-Path $LogsDir "frontend.out.log"
$FrontendErr = Join-Path $LogsDir "frontend.err.log"

foreach ($LogPath in @($WorkerOut, $WorkerErr, $BackendOut, $BackendErr, $FrontendOut, $FrontendErr, $PidsFile)) {
    if (Test-Path $LogPath) {
        Remove-Item $LogPath -Force -ErrorAction SilentlyContinue
    }
}

try {
    if ($AiRuntimeReady) {
        $WorkerScript = Join-Path $ScriptDir "ai\scripts\ai_worker_server.py"
        Write-Host "[1/3] Starting AI worker on http://127.0.0.1:8001 ..." -ForegroundColor Magenta
        $WorkerProc = Start-Process -FilePath $AiPython `
            -ArgumentList @("`"$WorkerScript`"", "--host", "127.0.0.1", "--port", "8001") `
            -WorkingDirectory $ScriptDir `
            -RedirectStandardOutput $WorkerOut `
            -RedirectStandardError $WorkerErr `
            -WindowStyle Hidden `
            -PassThru
    }

    Write-Host "[2/3] Starting backend on http://127.0.0.1:8000 ..." -ForegroundColor Cyan
    $BackendProc = Start-Process -FilePath $BackendPython `
        -ArgumentList @("-m", "uvicorn", "app.main:app", "--app-dir", "backend", "--host", "127.0.0.1", "--port", "8000") `
        -WorkingDirectory $ScriptDir `
        -RedirectStandardOutput $BackendOut `
        -RedirectStandardError $BackendErr `
        -WindowStyle Hidden `
        -PassThru

    Write-Host "[3/3] Starting frontend on http://localhost:3000 ..." -ForegroundColor Yellow
    $NodeCmd = (Get-Command node -ErrorAction Stop).Source
    $FrontendProc = Start-Process -FilePath $NodeCmd `
        -ArgumentList @("`"$(Join-Path $FrontendDir 'node_modules\next\dist\bin\next')`"", "dev", "-H", "localhost", "-p", "3000") `
        -WorkingDirectory $FrontendDir `
        -RedirectStandardOutput $FrontendOut `
        -RedirectStandardError $FrontendErr `
        -WindowStyle Hidden `
        -PassThru

    $PidData = @{
        worker_pid = if ($null -ne $WorkerProc) { $WorkerProc.Id } else { $null }
        backend_pid = $BackendProc.Id
        frontend_pid = $FrontendProc.Id
    }
    $PidData | ConvertTo-Json | Set-Content -Path $PidsFile -Encoding UTF8

    $BackendReady = $false
    $FrontendReady = $false
    $WorkerReady = $false
    $Deadline = (Get-Date).AddSeconds(90)

    while ((Get-Date) -lt $Deadline) {
        if ($BackendProc.HasExited) {
            throw "Backend exited during startup. See $BackendErr"
        }
        if ($FrontendProc.HasExited) {
            throw "Frontend exited during startup. See $FrontendErr"
        }
        if ($null -ne $WorkerProc -and $WorkerProc.HasExited) {
            Write-Host "[WARN] AI worker exited. Generative features may be unavailable." -ForegroundColor Yellow
            $WorkerProc = $null
        }

        if (-not $BackendReady) {
            try {
                $Response = Invoke-WebRequest -Uri "http://127.0.0.1:8000/api/v1/health" -TimeoutSec 2 -UseBasicParsing
                if ($Response.StatusCode -eq 200) { $BackendReady = $true }
            } catch {}
        }
        if (-not $FrontendReady) {
            try {
                $Response = Invoke-WebRequest -Uri "http://localhost:3000" -TimeoutSec 2 -UseBasicParsing
                if ($Response.StatusCode -eq 200) { $FrontendReady = $true }
            } catch {}
        }
        if (-not $WorkerReady -and $null -ne $WorkerProc) {
            try {
                $Response = Invoke-WebRequest -Uri "http://127.0.0.1:8001/health" -TimeoutSec 2 -UseBasicParsing
                if ($Response.StatusCode -eq 200) { $WorkerReady = $true }
            } catch {}
        }

        if ($BackendReady -and $FrontendReady -and (-not $AiRuntimeReady -or $WorkerReady)) {
            break
        }
        Start-Sleep -Milliseconds 500
    }

    if (-not $BackendReady) { throw "Backend did not become healthy. See $BackendErr" }
    if (-not $FrontendReady) { throw "Frontend did not become healthy. See $FrontendErr" }

    if ($AiRuntimeReady -and -not $WorkerReady) {
        Write-Host "[WARN] AI worker is still loading or unavailable. Check $WorkerErr" -ForegroundColor Yellow
    }

    Write-Host ""
    Write-Host "=========================================================="
    Write-Host "[OK] PipeAugment AI is ready" -ForegroundColor Green
    Write-Host "Frontend: http://localhost:3000"
    Write-Host "Backend:  http://127.0.0.1:8000/docs"
    if ($WorkerReady) { Write-Host "AI Worker: http://127.0.0.1:8001/health" }
    Write-Host "Logs: $LogsDir"
    Write-Host "Stop: .\stop-dev.ps1"
    Write-Host "=========================================================="

    Start-Process "http://localhost:3000"
} catch {
    Stop-LaunchedProcesses
    if (Test-Path $PidsFile) { Remove-Item $PidsFile -Force }
    Write-Host "[ERROR] $($_.Exception.Message)" -ForegroundColor Red
    exit 1
}
