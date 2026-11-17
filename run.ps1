$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$runtimePython = Join-Path $PSScriptRoot '.venv-app\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $runtimePython)) {
    Write-Host 'Creating the application environment with Python 3.13...'
    py -3.13 -m venv .venv-app
    if ($LASTEXITCODE -ne 0) { throw 'Python 3.13 is required. Install it and run this script again.' }
}
& $runtimePython -c "import streamlit, sklearn, xgboost, pandas, plotly" 2>$null
if ($LASTEXITCODE -ne 0) {
    & $runtimePython -m pip install -r requirements-runtime.txt
    if ($LASTEXITCODE -ne 0) { throw 'Dependency installation failed. Run this script again to retry.' }
}
if (-not (Test-Path -LiteralPath 'models\creditguard_model.joblib')) {
    & $runtimePython -m src.train
    if ($LASTEXITCODE -ne 0) { throw 'Training failed.' }
}
& $runtimePython -m streamlit run app/app.py
