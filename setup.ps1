param([string]$Python)
$ErrorActionPreference = 'Stop'
$runtime = Join-Path $env:LOCALAPPDATA 'BCG586-ASL/venv'
$interpreter = Join-Path $runtime 'Scripts/python.exe'
if (!(Test-Path -LiteralPath $interpreter)) {
    if (!$Python) {
        $Python = Join-Path $env:LOCALAPPDATA 'Programs/Python/Python313/python.exe'
    }
    if (!(Test-Path -LiteralPath $Python)) {
        throw 'Install 64-bit Python 3.13 with Tcl/Tk, then run setup.ps1 -Python "path to python.exe".'
    }
    & $Python -c "import struct, sys, tkinter; assert sys.version_info[:2] == (3,13) and struct.calcsize('P') == 8, 'Use 64-bit Python 3.13'"
    if ($LASTEXITCODE) { throw 'Python or Tk check failed.' }
    & $Python -m venv $runtime
    if ($LASTEXITCODE) { throw 'Virtual environment setup failed.' }
}
& $interpreter -m pip install --disable-pip-version-check -r (Join-Path $PSScriptRoot 'requirements.txt')
if ($LASTEXITCODE) { throw 'Dependency installation failed.' }
$modelDir = Join-Path $PSScriptRoot 'models'
[void][IO.Directory]::CreateDirectory($modelDir)
$asset = Join-Path $modelDir 'hand_landmarker.task'
$hash = 'FBC2A30080C3C557093B5DDFC334698132EB341044CCEE322CCF8BCF3607CDE1'
if (!(Test-Path -LiteralPath $asset) -or (Get-FileHash -LiteralPath $asset).Hash -ne $hash) {
    $partial = Join-Path $modelDir ([Guid]::NewGuid().ToString() + '.partial')
    try {
        Invoke-WebRequest -UseBasicParsing 'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task' -OutFile $partial
        if ((Get-FileHash -LiteralPath $partial).Hash -ne $hash) { throw 'Hand tracker checksum mismatch.' }
        Move-Item -LiteralPath $partial -Destination $asset -Force
    } finally {
        if (Test-Path -LiteralPath $partial) { Remove-Item -LiteralPath $partial }
    }
}
& $interpreter -m pip check
if ($LASTEXITCODE) { throw 'Dependency check failed.' }
Write-Host 'Setup complete. Open run.cmd and select Collect samples.'
