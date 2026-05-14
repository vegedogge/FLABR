param(
    [string]$OutputName = "flabr-crypten-bundle.zip"
)

$ErrorActionPreference = "Stop"

$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$OutputPath = Join-Path $Root $OutputName
$StageDir = Join-Path $Root ".bundle_stage"

if (Test-Path $StageDir) {
    Remove-Item -Recurse -Force $StageDir
}
New-Item -ItemType Directory -Path $StageDir | Out-Null

$Include = @(
    "client.py",
    "mpc_nodes.py",
    "main_server.py",
    "main.py",
    "requirements.txt",
    "environment-crypten.yml",
    "INSTALL_CRYPTEN.md",
    "bootstrap_crypten_linux.sh",
    "run_experiment.sh"
)

foreach ($Item in $Include) {
    Copy-Item -Path (Join-Path $Root $Item) -Destination $StageDir
}

if (Test-Path $OutputPath) {
    Remove-Item -Force $OutputPath
}

Compress-Archive -Path (Join-Path $StageDir "*") -DestinationPath $OutputPath
Remove-Item -Recurse -Force $StageDir

Write-Host "Created bundle: $OutputPath"
