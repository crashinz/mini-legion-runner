param([Parameter(Mandatory=$true)][string]$ReplayReport)
$ErrorActionPreference = 'Stop'
$root = $PSScriptRoot
Set-Location -LiteralPath $root
$python = Join-Path $root '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $python)) {
    py -3.12 -m venv .venv
    if ($LASTEXITCODE -ne 0) { throw 'Could not create build environment' }
}
& $python -m pip install -r requirements.txt
if ($LASTEXITCODE -ne 0) { throw 'Dependency installation failed' }
& $python -m unittest discover -s tests -v
if ($LASTEXITCODE -ne 0) { throw 'Tests failed' }
& $python reliability_gate.py verify $ReplayReport
if ($LASTEXITCODE -ne 0) { throw 'Complete passing replay evidence for these exact sources is required before packaging' }
& $python -m PyInstaller --noconfirm --clean --windowed --onedir --name 'Mini Legion Runner' --add-data 'assets;assets' --add-data 'GUIDE.html;.' app.py
if ($LASTEXITCODE -ne 0) { throw 'Build failed' }
Write-Output 'Built dist\Mini Legion Runner\Mini Legion Runner.exe'
