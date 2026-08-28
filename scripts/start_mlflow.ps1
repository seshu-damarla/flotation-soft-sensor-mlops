# Build and start the local MLflow Tracking Server in Docker.
$ErrorActionPreference = "Stop"

# Always run Docker Compose from the repository root.
$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Set-Location $ProjectRoot

Write-Host "Building and starting the local MLflow Docker service..."

docker compose -f compose.mlflow.yaml up -d --build

Write-Host ""
Write-Host "MLflow should be available at http://127.0.0.1:5000"
Write-Host "Check status with: docker compose -f compose.mlflow.yaml ps"
