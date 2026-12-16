# Build a small Windows entry point that uses the existing project and Python environment.
$ErrorActionPreference = 'Stop'
$compiler = Join-Path $env:WINDIR 'Microsoft.NET\Framework64\v4.0.30319\csc.exe'
if (!(Test-Path -LiteralPath $compiler)) { throw 'Windows .NET Framework compiler unavailable. Use run.cmd instead.' }
$output = Join-Path $PSScriptRoot 'Sign Language.exe'
Push-Location -LiteralPath $PSScriptRoot
try {
    & $compiler /nologo /target:winexe /optimize+ /win32icon:speech.ico /reference:System.Windows.Forms.dll '/out:Sign Language.exe' launcher.cs
} finally {
    Pop-Location
}
if ($LASTEXITCODE) { throw "Could not build $output." }
Write-Host "Built $output"
