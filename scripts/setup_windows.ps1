<#
.SYNOPSIS
Set up ImageTrace AI Python virtual environment and React frontend dependencies on Windows.
#>
param(
    [switch]$SkipPythonDeps,
    [switch]$SkipFrontendDeps
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

Write-Host "=== ImageTrace AI Windows Setup (Root: $Root) ===" -ForegroundColor Cyan

# 1. Detect Python (prefer py -3.9 if CUDA PyTorch 2.8+cu126 is installed, else fallback to python)
$PythonLauncher = $null
if (Get-Command py -ErrorAction SilentlyContinue) {
    & py -3.9 --version *> $null
    if ($LASTEXITCODE -eq 0) {
        $PythonLauncher = @("py", "-3.9")
    }
}
if (-not $PythonLauncher -and (Get-Command python -ErrorAction SilentlyContinue)) {
    $PythonLauncher = @("python")
}
if (-not $PythonLauncher) {
    throw "Python was not found on PATH. Install Python 3.9+ and retry."
}

Write-Host "Using Python launcher: $($PythonLauncher -join ' ')" -ForegroundColor Green

# 2. Detect Node.js and npm
if (-not (Get-Command node -ErrorAction SilentlyContinue)) {
    throw "Node.js was not found on PATH. Install Node.js 20+ and retry."
}
if (-not (Get-Command npm.cmd -ErrorAction SilentlyContinue)) {
    throw "npm was not found on PATH."
}
Write-Host ("Node.js: {0} | npm: {1}" -f (node --version), (npm.cmd --version)) -ForegroundColor Green

# 3. Create .venv if missing
$VenvDir = Join-Path $Root ".venv"
$VenvPython = Join-Path $VenvDir "Scripts\python.exe"
if (-not (Test-Path $VenvPython)) {
    Write-Host "Creating virtual environment at $VenvDir ..." -ForegroundColor Cyan
    if ($PythonLauncher.Length -eq 2) {
        & $PythonLauncher[0] $PythonLauncher[1] -m venv --system-site-packages $VenvDir
    } else {
        & $PythonLauncher[0] -m venv --system-site-packages $VenvDir
    }
    if ($LASTEXITCODE -ne 0) { throw "Failed to create virtual environment." }
}

if (-not $SkipPythonDeps) {
    Write-Host "Installing Python dependencies from requirements.txt ..." -ForegroundColor Cyan
    & $VenvPython -m pip install --upgrade pip setuptools wheel
    if ($LASTEXITCODE -ne 0) { throw "pip upgrade failed." }
    $PipArgs = @("-m", "pip", "install", "-r", (Join-Path $Root "requirements.txt"))
    if (Get-Command nvidia-smi -ErrorAction SilentlyContinue) {
        $PipArgs += @("--extra-index-url", "https://download.pytorch.org/whl/cu126")
    }
    & $VenvPython @PipArgs
    if ($LASTEXITCODE -ne 0) { throw "requirements.txt install failed." }
    & $VenvPython -m pip install -e $Root --no-deps --no-build-isolation
    if ($LASTEXITCODE -ne 0) { throw "Editable package install failed." }
}

# 4. Install frontend packages
$FrontendDir = Join-Path $Root "frontend"
if (-not $SkipFrontendDeps) {
    Write-Host "Installing frontend npm dependencies ..." -ForegroundColor Cyan
    Push-Location $FrontendDir
    try {
        & npm.cmd ci
        if ($LASTEXITCODE -ne 0) { throw "npm ci failed." }
    } finally {
        Pop-Location
    }
}

# 5. Verify CUDA and environment
& $VenvPython (Join-Path $PSScriptRoot "verify_environment.py")
if ($LASTEXITCODE -ne 0) { throw "Environment verification failed." }

Write-Host "Setup complete. Launch the app using .\scripts\run_all.ps1" -ForegroundColor Green
