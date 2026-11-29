<#
.SYNOPSIS
Start the ImageTrace AI FastAPI backend server on Windows.
#>
param(
    [string]$BindHost = "127.0.0.1",
    [int]$Port = 8000
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
$VenvPython = Join-Path $Root ".venv\Scripts\python.exe"

if (-not (Test-Path $VenvPython)) {
    throw "Virtual environment not found at $VenvPython. Run .\scripts\setup_windows.ps1 first."
}

Set-Location $Root
Write-Host "Starting ImageTrace AI Backend on http://${BindHost}:${Port} ..." -ForegroundColor Cyan
& $VenvPython -m uvicorn backend.app.main:app --host $BindHost --port $Port
if ($LASTEXITCODE -ne 0) {
    throw "Backend exited with code $LASTEXITCODE."
}
