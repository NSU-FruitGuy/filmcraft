<#
.SYNOPSIS
  Assemble the FilmCraft AI Portable folder and zip it (run by .github/workflows/portable-windows.yml).

.PARAMETER Bin      Folder with the release filmcraft.exe and filmcraft-cli.exe.
.PARAMETER Launcher Folder with FilmCraft.exe (GUI launcher) and FilmCraft-console.exe.
.PARAMETER Uv       Path to uv.exe.
.PARAMETER Lock     The compiled, CI-tested requirements-windows-cu128.txt.
.PARAMETER Version  Version string for the zip name.
.PARAMETER Out      Output folder for the zip.
#>
param(
  [Parameter(Mandatory)] [string] $Bin,
  [Parameter(Mandatory)] [string] $Launcher,
  [Parameter(Mandatory)] [string] $Uv,
  [Parameter(Mandatory)] [string] $Lock,
  [Parameter(Mandatory)] [string] $Version,
  [Parameter(Mandatory)] [string] $Out
)
$ErrorActionPreference = 'Stop'
$Root = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$Name = 'FilmCraft AI Portable'
$Stage = Join-Path $Out $Name
Remove-Item -Recurse -Force $Stage -ErrorAction SilentlyContinue
New-Item -ItemType Directory -Force -Path $Stage, "$Stage\app", "$Stage\ai", "$Stage\system\bin", "$Stage\licenses", "$Stage\models" | Out-Null

# FilmCraft itself, in portable mode (its settings, presets and logs stay in app\data)
Copy-Item (Join-Path $Bin 'filmcraft.exe'), (Join-Path $Bin 'filmcraft-cli.exe') "$Stage\app"
Set-Content -Encoding ascii -Path "$Stage\app\portable.txt" -Value @(
  'FilmCraft portable: preferences, presets, logs and crash recovery are kept in the data folder',
  'next to this file. Delete this file to use the per-user data folder instead.'
)
Copy-Item (Join-Path $Root 'NOTICE') "$Stage\app\NOTICE.txt"

# launcher: FilmCraft.exe at the top, a console build for FilmCraft.bat
Copy-Item (Join-Path $Launcher 'FilmCraft.exe') "$Stage\FilmCraft.exe"
Copy-Item (Join-Path $Launcher 'FilmCraft-console.exe') "$Stage\system\bin\FilmCraft-console.exe"
Copy-Item $Uv "$Stage\system\bin\uv.exe"
Set-Content -Encoding ascii -Path "$Stage\FilmCraft.bat" -Value @(
  '@echo off',
  'rem Starts FilmCraft AI Portable. Use this when FilmCraft.exe is blocked (for example by an antivirus check).',
  'rem This window shows the launcher log; closing FilmCraft closes it.',
  'cd /d "%~dp0"',
  '"%~dp0system\bin\FilmCraft-console.exe" %*'
)

# AI engine source and the exact package set CI tested
Copy-Item -Recurse (Join-Path $PSScriptRoot 'ai\fcai') "$Stage\ai\fcai"
Copy-Item -Recurse (Join-Path $PSScriptRoot 'ai\tests') "$Stage\ai\tests"
Copy-Item (Join-Path $PSScriptRoot 'ai\requirements.in') "$Stage\ai\requirements.in"
Copy-Item $Lock "$Stage\ai\requirements-windows-cu128.txt"
Get-ChildItem -Recurse -Directory -Filter __pycache__ $Stage | Remove-Item -Recurse -Force

Copy-Item (Join-Path $PSScriptRoot 'READ ME.txt') "$Stage\READ ME.txt"
Copy-Item (Join-Path $Root 'LICENSE-APACHE') "$Stage\licenses\FilmCraft-LICENSE-APACHE.txt"
Copy-Item (Join-Path $Root 'LICENSE-MIT') "$Stage\licenses\FilmCraft-LICENSE-MIT.txt"
Copy-Item (Join-Path $PSScriptRoot 'licenses\*') "$Stage\licenses\"
Set-Content -Encoding ascii -Path "$Stage\models\READ ME.txt" -Value 'AI models download here the first time a tool needs them (or from AI > AI Models & Setup...). Each model folder can be deleted to free space; it downloads again when needed.'

# checks: PE machine and subsystem of every exe (GUI where no console window should open)
function Get-PeHeader([string] $Path) {
  $bytes = [System.IO.File]::ReadAllBytes($Path)
  $pe = [BitConverter]::ToInt32($bytes, 0x3C)
  return @{ Machine = [BitConverter]::ToUInt16($bytes, $pe + 4); Subsystem = [BitConverter]::ToUInt16($bytes, $pe + 0x5C) }
}
foreach ($c in @(@('FilmCraft.exe', 2), @('app\filmcraft.exe', 2), @('app\filmcraft-cli.exe', 3), @('system\bin\FilmCraft-console.exe', 3))) {
  $h = Get-PeHeader (Join-Path $Stage $c[0])
  if ($h.Machine -ne 0x8664) { throw "$($c[0]) is not x64" }
  if ($h.Subsystem -ne $c[1]) { throw "$($c[0]) has PE subsystem $($h.Subsystem), expected $($c[1])" }
  Write-Output "ok $($c[0]): x64, subsystem $($h.Subsystem)"
}

$Zip = Join-Path $Out "FilmCraft-AI-Portable-$Version-windows-x64.zip"
Remove-Item -Force $Zip -ErrorAction SilentlyContinue
Compress-Archive -Path $Stage -DestinationPath $Zip -CompressionLevel Optimal
Write-Output "wrote $Zip ($([math]::Round((Get-Item $Zip).Length / 1MB, 1)) MB)"
