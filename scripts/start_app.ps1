<#
.SYNOPSIS
Launch ImageTrace AI backend (FastAPI/Uvicorn) and frontend (Vite) for local use on Windows.
#>
param(
    [int]$BackendPort = 8000,
    [int]$FrontendPort = 5173
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
$VenvPython = Join-Path $Root ".venv\Scripts\python.exe"

if (-not (Test-Path $VenvPython)) {
    throw "Virtual environment python not found at $VenvPython. Follow README setup first."
}

Write-Host "Starting ImageTrace AI Backend on http://127.0.0.1:$BackendPort ..." -ForegroundColor Cyan
$BackendProc = Start-Process -FilePath $VenvPython `
    -ArgumentList "-m", "uvicorn", "backend.app.main:app", "--host", "127.0.0.1", "--port", "$BackendPort" `
    -WorkingDirectory $Root -PassThru

Write-Host "Starting ImageTrace AI Frontend on http://127.0.0.1:$FrontendPort ..." -ForegroundColor Cyan
$FrontendProc = Start-Process -FilePath "npm.cmd" `
    -ArgumentList "run", "dev", "--", "--port", "$FrontendPort" `
    -WorkingDirectory (Join-Path $Root "frontend") -PassThru

Write-Host ""
Write-Host "ImageTrace AI is running:" -ForegroundColor Green
Write-Host "  Web UI:  http://localhost:$FrontendPort"
Write-Host "  API:     http://127.0.0.1:$BackendPort/docs"
Write-Host "Press Ctrl+C or Enter to stop both servers."

try {
    Read-Host "Press Enter to shut down ImageTrace AI servers"
} finally {
    if ($BackendProc -and -not $BackendProc.HasExited) { Stop-Process -Id $BackendProc.Id -Force }
    if ($FrontendProc -and -not $FrontendProc.HasExited) { Stop-Process -Id $FrontendProc.Id -Force }
    Write-Host "Servers stopped cleanly." -ForegroundColor Yellow
}
