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
function Install-Model($name, $hash) {
    $asset = Join-Path $modelDir "$name.task"
    if ((Test-Path -LiteralPath $asset) -and (Get-FileHash -LiteralPath $asset).Hash -eq $hash) { return }
    $partial = Join-Path $modelDir ([Guid]::NewGuid().ToString() + '.partial')
    try {
        Invoke-WebRequest -UseBasicParsing "https://storage.googleapis.com/mediapipe-models/$name/$name/float16/1/$name.task" -OutFile $partial
        if ((Get-FileHash -LiteralPath $partial).Hash -ne $hash) { throw "$name checksum mismatch." }
        Move-Item -LiteralPath $partial -Destination $asset -Force
    } finally {
        if (Test-Path -LiteralPath $partial) { Remove-Item -LiteralPath $partial }
    }
}
Install-Model 'hand_landmarker' 'FBC2A30080C3C557093B5DDFC334698132EB341044CCEE322CCF8BCF3607CDE1'
Install-Model 'gesture_recognizer' '97952348CF6A6A4915C2EA1496B4B37EBABC50CBBF80571435643C455F2B0482'
& $interpreter -m pip check
if ($LASTEXITCODE) { throw 'Dependency check failed.' }
Write-Host 'Setup complete. Open run.cmd, start the camera, and capture one of the listed signs.'
