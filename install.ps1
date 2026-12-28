# Create a virtual environment and install the dependencies.
# Usage: .\install.ps1 [-Optional]
param(
    [switch]$Optional
)
$ErrorActionPreference = "Stop"
Set-Location -Path $PSScriptRoot

$Venv = ".venv"
if (-not (Test-Path $Venv)) {
    python -m venv $Venv
}

& "$Venv\Scripts\python.exe" -m pip install --upgrade pip
& "$Venv\Scripts\python.exe" -m pip install -r requirements.txt
if ($Optional) {
    & "$Venv\Scripts\python.exe" -m pip install -r requirements-optional.txt
}

& "$Venv\Scripts\python.exe" data\prepare.py --status
Write-Host "Done. Activate with: .\.venv\Scripts\Activate.ps1"
