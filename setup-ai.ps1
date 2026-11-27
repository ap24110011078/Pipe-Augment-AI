$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $ProjectRoot

$AiPython = Join-Path $ProjectRoot ".venv-ai\Scripts\python.exe"
if (-not (Test-Path $AiPython)) {
    Write-Host "Creating AI virtual environment..." -ForegroundColor Cyan
    py -3.13 -m venv (Join-Path $ProjectRoot ".venv-ai")
    if ($LASTEXITCODE -ne 0) {
        throw "Failed to create .venv-ai. Install Python 3.13 and retry."
    }
}

Write-Host "Installing pinned AI dependencies (including CUDA-enabled PyTorch)..." -ForegroundColor Cyan
& $AiPython -m pip install --upgrade pip
if ($LASTEXITCODE -ne 0) {
    throw "Failed to upgrade pip in .venv-ai."
}

& $AiPython -m pip install --extra-index-url "https://download.pytorch.org/whl/cu130" -r (Join-Path $ProjectRoot "ai\requirements-lock.txt")
if ($LASTEXITCODE -ne 0) {
    throw "AI dependency installation failed. Check internet access and rerun .\setup-ai.ps1."
}

Write-Host "AI environment setup complete." -ForegroundColor Green
