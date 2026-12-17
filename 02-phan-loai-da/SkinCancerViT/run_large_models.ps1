param(
    [string[]]$Models = @('vit_b_16', 'efficientnet_v2_l'),
    [int]$Epochs = 30,
    [int]$BatchSize = 4,
    [int]$GradientAccumulation = 4,
    [int]$FreezeEpochs = 5,
    [int]$EarlyStopPatience = 7,
    [double]$EarlyStopMinDelta = 0.002,
    [int]$EarlyStopMinEpochs = 10,
    [string]$OutputDir = "results/large_models"
)
$ErrorActionPreference = 'Stop'
Push-Location $PSScriptRoot
try {
    foreach ($m in $Models) {
        Write-Host "==========================================================" -ForegroundColor Cyan
        Write-Host "Running Large Model: $m" -ForegroundColor Green
        Write-Host "Freeze Backbone: $FreezeEpochs epochs | Early Stop Patience: $EarlyStopPatience" -ForegroundColor Yellow
        Write-Host "==========================================================" -ForegroundColor Cyan

        $cmdArgs = @(
            '--models', $m,
            '--epochs', "$Epochs",
            '--batch-size', "$BatchSize",
            '--gradient-accumulation', "$GradientAccumulation",
            '--freeze-epochs', "$FreezeEpochs",
            '--early-stop-patience', "$EarlyStopPatience",
            '--early-stop-min-delta', "$EarlyStopMinDelta",
            '--early-stop-min-epochs', "$EarlyStopMinEpochs",
            '--save-last',
            '--skip-completed',
            '--output-dir', $OutputDir
        )
        & "$PSScriptRoot\benchmark.ps1" @cmdArgs @args
        if ($LASTEXITCODE -ne 0) {
            throw "Benchmark failed for $m (exit code $LASTEXITCODE)."
        }
    }
}
finally {
    Pop-Location
}
