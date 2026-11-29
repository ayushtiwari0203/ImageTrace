<#
.SYNOPSIS
Start the ImageTrace AI React + Vite frontend dev server on Windows.
#>
param(
    [int]$Port = 5173
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
$FrontendDir = Join-Path $Root "frontend"

if (-not (Get-Command node -ErrorAction SilentlyContinue)) {
    throw "Node.js not found on PATH."
}
if (-not (Test-Path (Join-Path $FrontendDir "node_modules"))) {
    throw "frontend\node_modules is missing. Run .\scripts\setup_windows.ps1 first."
}

Set-Location $FrontendDir
Write-Host "Starting ImageTrace AI Frontend on http://localhost:${Port} ..." -ForegroundColor Cyan
& npm.cmd run dev -- --port $Port
if ($LASTEXITCODE -ne 0) {
    throw "Frontend dev server exited with code $LASTEXITCODE."
}
