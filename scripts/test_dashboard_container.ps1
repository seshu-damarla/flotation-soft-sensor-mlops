# Build and run the public dashboard in a normal Docker container.
$ErrorActionPreference = "Stop"

$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Set-Location $ProjectRoot

$ImageName = "flotation-soft-sensor-dashboard:1.0.0"

Write-Host "Building $ImageName ..."
docker build -f docker/Dockerfile.streamlit -t $ImageName .

Write-Host "Starting the dashboard at http://localhost:8501 ..."
docker run --rm -p 127.0.0.1:8501:8501 $ImageName
