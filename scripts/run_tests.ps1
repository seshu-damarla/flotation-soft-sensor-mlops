# Run all repository tests from the correct project directory.
$ErrorActionPreference = "Stop"

$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Set-Location $ProjectRoot

$VirtualPython = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
if (Test-Path $VirtualPython) {
    & $VirtualPython -m pytest -q
}
else {
    python -m pytest -q
}
