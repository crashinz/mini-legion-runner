param(
    [Parameter(Mandatory=$true)][string]$ReplayReport,
    [switch]$Experimental,
    [string]$UnitReport
)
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
if ($Experimental) {
    if (-not $UnitReport) { throw 'Experimental packaging requires -UnitReport and -ReplayReport for these exact sources' }
    Write-Warning 'EXPERIMENTAL supervised-test update. Known failures remain failures; this is not a qualified release.'
    $experimentalReceipt = Join-Path $root ('test-output\experimental-build-' + (Get-Date -Format 'yyyyMMdd-HHmmss-fff') + '.json')
    & $python experimental_validation.py --unit-report $UnitReport --replay-report $ReplayReport --output $experimentalReceipt
    if ($LASTEXITCODE -ne 0) { throw 'Experimental source-bound evidence checks failed' }
} else {
    & $python -m unittest discover -s tests -v
    if ($LASTEXITCODE -ne 0) { throw 'Tests failed' }
    & $python reliability_gate.py verify $ReplayReport
    if ($LASTEXITCODE -ne 0) { throw 'Complete passing replay evidence for these exact sources is required before packaging' }
}
& $python -m PyInstaller --noconfirm --clean --windowed --onedir --name 'Mini Legion Runner' --add-data 'assets;assets' --add-data 'GUIDE.html;.' app.py
if ($LASTEXITCODE -ne 0) { throw 'Build failed' }
if ($Experimental) {
    & $python experimental_validation.py --unit-report $UnitReport --replay-report $ReplayReport --output $experimentalReceipt
    if ($LASTEXITCODE -ne 0) { throw 'Sources/evidence changed while building; do not install this build' }
    Copy-Item -LiteralPath $experimentalReceipt -Destination (Join-Path $root 'dist\Mini Legion Runner\EXPERIMENTAL-VALIDATION.json')
    Write-Warning 'Built for supervised testing only. Inspect EXPERIMENTAL-VALIDATION.json for unchanged failed outcomes.'
}
Write-Output 'Built dist\Mini Legion Runner\Mini Legion Runner.exe'
