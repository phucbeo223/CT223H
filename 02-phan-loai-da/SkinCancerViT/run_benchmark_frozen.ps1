param(
    [string]$DataDir = "data/2",
    [string]$OutputDir = "results/benchmark_70train_30frozen",
    [int]$BatchSize = 32,
    [int]$MaxEpochs = 30,
    [int]$Patience = 5,
    [float]$MinDelta = 0.001,
    [float]$Lr = 0.0001,
    [float]$FreezeRatio = 0.30,
    [string[]]$Models = @()
)

$ErrorActionPreference = 'Continue'
Set-Location $PSScriptRoot

$python = "$PSScriptRoot\.venv\Scripts\python.exe"
if (-not (Test-Path $python)) {
    $python = "python"
}

$cmdArgs = @(
    "benchmark_frozen.py",
    "--data-dir", $DataDir,
    "--output-dir", $OutputDir,
    "--batch-size", $BatchSize,
    "--max-epochs", $MaxEpochs,
    "--patience", $Patience,
    "--min-delta", $MinDelta,
    "--lr", $Lr,
    "--freeze-ratio", $FreezeRatio
)

if ($Models.Count -gt 0) {
    $cmdArgs += "--models"
    $cmdArgs += $Models
}

New-Item -ItemType Directory -Force -Path $OutputDir | Out-Null
$logFile = Join-Path $OutputDir "benchmark.log"

Write-Host '==========================================================================' -ForegroundColor Cyan
Write-Host '   BAT DAU BENCHMARK 8 MO HINH (70% TRAIN / 30% DONG BANG THAM SO)' -ForegroundColor Green
Write-Host "   Thu muc du lieu: $DataDir" -ForegroundColor Yellow
Write-Host "   Thu muc ket qua: $OutputDir" -ForegroundColor Yellow
Write-Host "   Toi da Epochs:   $MaxEpochs (Early Stopping: patience=$Patience, min_delta=$MinDelta)" -ForegroundColor Yellow
Write-Host "   Ty le dong bang: $FreezeRatio (30% dong bang, 70% huan luyen)" -ForegroundColor Yellow
Write-Host "   File ghi log:    $logFile" -ForegroundColor Yellow
Write-Host '==========================================================================' -ForegroundColor Cyan

# Keep system awake while training
if (Test-Path "$PSScriptRoot\keep_training_awake.ps1") {
    Start-Process -FilePath "powershell.exe" -ArgumentList "-ExecutionPolicy Bypass -File `"$PSScriptRoot\keep_training_awake.ps1`" -TrainerPid $PID" -WindowStyle Hidden
}

# Khoi chay huan luyen (benchmark_frozen.py tu dong ghi file benchmark.log)
$env:PYTHONUNBUFFERED = "1"
& $python @cmdArgs
