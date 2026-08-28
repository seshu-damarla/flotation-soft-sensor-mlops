# Start the employer-facing replay dashboard on the local computer.
$ErrorActionPreference = "Stop"

$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Set-Location $ProjectRoot

$VirtualPython = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
if (Test-Path $VirtualPython) {
    & $VirtualPython -m streamlit run app/streamlit_app.py
}
else {
    python -m streamlit run app/streamlit_app.py
}
