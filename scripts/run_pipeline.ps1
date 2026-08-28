# Run every local Approach 1 model-development stage in order.
$ErrorActionPreference = "Stop"

# Find the repository root and make it the current directory.
$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Set-Location $ProjectRoot

# Prefer the repository virtual environment when it exists.
$VirtualPython = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
if (Test-Path $VirtualPython) {
    $Python = $VirtualPython
}
else {
    $Python = "python"
}

# Make training and evaluation use the MLflow Docker server.
$env:MLFLOW_TRACKING_URI = "http://127.0.0.1:5000"

# Give a clear message when the local MLflow server is not running.
try {
    Invoke-WebRequest `
        -Uri "$env:MLFLOW_TRACKING_URI/health" `
        -UseBasicParsing `
        -TimeoutSec 5 | Out-Null
}
catch {
    throw "MLflow is not reachable. Run .\scripts\start_mlflow.ps1 first."
}

function Invoke-PythonStep {
    param(
        [string]$Name,
        [string]$File
    )

    Write-Host ""
    Write-Host "============================================================"
    Write-Host $Name
    Write-Host "============================================================"

    & $Python $File

    if ($LASTEXITCODE -ne 0) {
        throw "$Name failed with exit code $LASTEXITCODE"
    }
}

Invoke-PythonStep "1. Validate data" "src/validate_data.py"
Invoke-PythonStep "2. Prepare sequences" "src/prepare_sequences.py"
Invoke-PythonStep "3. Train LSTM" "src/train_lstm.py"
Invoke-PythonStep "4. Evaluate model" "src/evaluate_model.py"
Invoke-PythonStep "5. Test saved inference" "src/inference_smoke_test.py"
Invoke-PythonStep "6. Promote champion model" "src/promote_model.py"

Write-Host ""
Write-Host "Pipeline completed."
Write-Host "Start the dashboard with: .\scripts\run_dashboard.ps1"
