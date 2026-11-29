<#
.SYNOPSIS
Launch both ImageTrace AI backend (FastAPI) and frontend (Vite) from MTM111 root.
#>
param(
    [int]$BackendPort = 8000,
    [int]$FrontendPort = 5173
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
$VenvPython = Join-Path $Root ".venv\Scripts\python.exe"
$FrontendDir = Join-Path $Root "frontend"

if (-not (Test-Path $VenvPython)) {
    throw "Virtual environment not found at $VenvPython. Run .\scripts\setup_windows.ps1 first."
}
if (-not (Get-Command npm.cmd -ErrorAction SilentlyContinue)) {
    throw "npm.cmd not found on PATH. Install Node.js 20+."
}
if (-not (Test-Path (Join-Path $FrontendDir "node_modules"))) {
    throw "frontend\node_modules not found. Run .\scripts\setup_windows.ps1 first."
}

Write-Host "Starting ImageTrace AI Backend on http://127.0.0.1:$BackendPort ..." -ForegroundColor Cyan
$BackendProc = Start-Process -FilePath $VenvPython `
    -ArgumentList "-m", "uvicorn", "backend.app.main:app", "--host", "127.0.0.1", "--port", "$BackendPort" `
    -WorkingDirectory $Root -PassThru

Write-Host "Starting ImageTrace AI Frontend on http://localhost:$FrontendPort ..." -ForegroundColor Cyan
$FrontendProc = Start-Process -FilePath "npm.cmd" `
    -ArgumentList "run", "dev", "--", "--port", "$FrontendPort" `
    -WorkingDirectory $FrontendDir -PassThru

Start-Sleep -Seconds 2
if ($BackendProc.HasExited) {
    if ($FrontendProc -and -not $FrontendProc.HasExited) { Stop-Process -Id $FrontendProc.Id -Force }
    throw "Backend failed to stay running (exit code $($BackendProc.ExitCode))."
}

Write-Host ""
Write-Host "ImageTrace AI is running:" -ForegroundColor Green
Write-Host "  Web UI:   http://localhost:$FrontendPort"
Write-Host "  API Docs: http://127.0.0.1:$BackendPort/docs"
Write-Host ""

try {
    Read-Host "Press Enter to shut down ImageTrace AI servers"
} finally {
    if ($BackendProc -and -not $BackendProc.HasExited) { Stop-Process -Id $BackendProc.Id -Force }
    if ($FrontendProc -and -not $FrontendProc.HasExited) { Stop-Process -Id $FrontendProc.Id -Force }
    Write-Host "Servers stopped cleanly." -ForegroundColor Yellow
}
