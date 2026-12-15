$ErrorActionPreference = 'Stop'
Push-Location $PSScriptRoot
try {
    $backend = Join-Path $PSScriptRoot 'backend'
    $venv = Join-Path $backend '.venv'
    $interpreter = Join-Path $venv 'Scripts\python.exe'
    if (!(Test-Path -LiteralPath $interpreter)) {
        uv venv --system-site-packages --python 3.12 $venv
        if ($LASTEXITCODE -ne 0) { throw 'Python environment setup failed' }
    }
    if (!(Test-Path (Join-Path $venv 'Lib\site-packages\learning_vault-*.dist-info'))) {
        uv pip install --python $interpreter -e $backend
        if ($LASTEXITCODE -ne 0) { throw 'Backend dependency setup failed' }
    }
    & $interpreter -m app.desktop
    exit $LASTEXITCODE
} finally {
    Pop-Location
}
