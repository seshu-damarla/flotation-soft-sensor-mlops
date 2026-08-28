# Stop the MLflow container while keeping the local database and artifacts.
$ErrorActionPreference = "Stop"

$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Set-Location $ProjectRoot

docker compose -f compose.mlflow.yaml down

Write-Host "MLflow stopped. Experiment data remains in mlflow-local/."
