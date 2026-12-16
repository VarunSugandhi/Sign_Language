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
$bundle = Join-Path $PSScriptRoot 'models/public_signs.keras'
if (!(Test-Path -LiteralPath $bundle)) { throw 'Restore models/public_signs.keras from the project before starting the app.' }
& $interpreter -c "import sys, zipfile, hashlib; z=zipfile.ZipFile(sys.argv[1]); assert hashlib.sha256(z.read('assets/hand_landmarker.task')).hexdigest() == 'fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1', 'Hand tracker checksum mismatch'" $bundle
if ($LASTEXITCODE) { throw 'The sign model bundle is incomplete. Restore it from the project.' }
$oldStarter = Join-Path $PSScriptRoot 'models/gesture_recognizer.task'
if ((Test-Path -LiteralPath $oldStarter) -and (Get-FileHash -LiteralPath $oldStarter).Hash -eq '97952348CF6A6A4915C2EA1496B4B37EBABC50CBBF80571435643C455F2B0482') {
    Remove-Item -LiteralPath $oldStarter
}
& $interpreter -m pip check
if ($LASTEXITCODE) { throw 'Dependency check failed.' }
try {
    & (Join-Path $PSScriptRoot 'build-launcher.ps1')
} catch {
    Write-Warning "The optional desktop launcher was not built. $($_.Exception.Message)"
}
Write-Host 'Setup complete. Open Sign Language.exe or run.cmd. Start the camera, then click Capture sign.'
