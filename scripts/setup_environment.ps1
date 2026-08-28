# Stop immediately when a command fails.
$ErrorActionPreference = "Stop"

# Find the main project folder.
$ProjectRoot = (
    Resolve-Path (
        Join-Path $PSScriptRoot ".."
    )
).Path

# Move PowerShell into the project folder.
Set-Location $ProjectRoot

# Check whether the python command is available.
if (-not (Get-Command python -ErrorAction SilentlyContinue)) {
    throw @"
Python was not found.

Install a supported 64-bit version of Python and make sure that
the 'python' command is available in PowerShell.

Supported project versions:
Python 3.10, 3.11, 3.12, or 3.13.
"@
}

# Display the Python version being used.
Write-Host "Python interpreter:"
python --version

# Create the virtual environment only if it does not already exist.
if (-not (Test-Path ".venv")) {
    Write-Host "Creating virtual environment..."
    python -m venv .venv
}
else {
    Write-Host "The .venv folder already exists."
}

# Use Python from the virtual environment.
$VirtualEnvironmentPython = Join-Path `
    $ProjectRoot `
    ".venv\Scripts\python.exe"

# Confirm that virtual-environment Python exists.
if (-not (Test-Path $VirtualEnvironmentPython)) {
    throw "Virtual-environment Python was not created correctly."
}

# Upgrade pip.
Write-Host "Upgrading pip..."
& $VirtualEnvironmentPython -m pip install --upgrade pip

# Install all project packages.
Write-Host "Installing project dependencies..."
& $VirtualEnvironmentPython -m pip install -r requirements.txt

# Show completion instructions.
Write-Host ""
Write-Host "Environment setup completed successfully."
Write-Host "Activate it with:"
Write-Host ".\.venv\Scripts\Activate.ps1"