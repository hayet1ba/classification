param(
    [string]$PythonExe = "py -3.10"
)

$ErrorActionPreference = "Stop"

if (-not (Test-Path ".venv")) {
    & $PythonExe -m venv .venv
}

& .venv\Scripts\python.exe -m pip install --upgrade pip
& .venv\Scripts\python.exe -m pip install -r requirements.txt

Write-Host "Virtual environment ready. Activate it with: .\\.venv\\Scripts\\Activate.ps1"
Write-Host "Then train with: python src\\train.py --data_dir data --model_out models\\spectrogram_cnn.keras"