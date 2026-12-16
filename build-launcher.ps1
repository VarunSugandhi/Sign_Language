# Build a small Windows entry point that uses the existing project and Python environment.
$ErrorActionPreference = 'Stop'
$compiler = Join-Path $env:WINDIR 'Microsoft.NET\Framework64\v4.0.30319\csc.exe'
if (!(Test-Path -LiteralPath $compiler)) { throw 'Windows .NET Framework compiler unavailable. Use run.cmd instead.' }
$source = Join-Path $PSScriptRoot 'launcher.cs'
$output = Join-Path $PSScriptRoot 'Sign Language.exe'
& $compiler /nologo /target:winexe /optimize+ /reference:System.Windows.Forms.dll "/out:$output" $source
if ($LASTEXITCODE) { throw "Could not build $output." }
Write-Host "Built $output"
