param([string]$Python = 'python', [string]$Arch = '75')
$ErrorActionPreference = 'Stop'
if (Test-Path -LiteralPath $Python) {
    $Python = (Resolve-Path -LiteralPath $Python).Path
} else {
    $Python = (Get-Command $Python -ErrorAction Stop).Source
}
$nvcc = (Get-Command nvcc -ErrorAction Stop).Source
if (-not (Get-Command cl -ErrorAction SilentlyContinue)) {
    $vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
    $vsInstall = & $vswhere -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
    if (-not $vsInstall) { throw 'Visual Studio C++ Build Tools are required.' }
    & (Join-Path $vsInstall 'Common7\Tools\Launch-VsDevShell.ps1') -Arch amd64 -HostArch amd64 -SkipAutomaticLocation | Out-Host
}
& $Python (Join-Path $PSScriptRoot 'build.py') --arch $Arch
if ($LASTEXITCODE -ne 0) { throw 'Build failed.' }
