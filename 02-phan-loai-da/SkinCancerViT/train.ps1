param(
    [double]$Epochs = 5,
    [int]$BatchSize = 4,
    [double]$FreezeVisionEpochs = 2,
    [switch]$FreezeVision,
    [int]$EarlyStopPatience = 3,
    [double]$EarlyStopMinDelta = 0.002,
    [string]$ResumeFromCheckpoint = ""
)
$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
$env:HF_HOME = Join-Path $PSScriptRoot '.cache\huggingface'
$env:PYTHONUNBUFFERED = '1'
$trainArgs = @(
    '-m', 'skincancer_vit.train_local',
    '--epochs', "$Epochs",
    '--batch-size', "$BatchSize"
)
if ($FreezeVision) {
    $trainArgs += '--freeze-vision'
} elseif ($FreezeVisionEpochs -gt 0) {
    $trainArgs += @('--freeze-vision-epochs', "$FreezeVisionEpochs")
}
if ($EarlyStopPatience -gt 0) {
    $trainArgs += @(
        '--early-stop-patience', "$EarlyStopPatience",
        '--early-stop-min-delta', "$EarlyStopMinDelta"
    )
}
if ($ResumeFromCheckpoint) {
    $trainArgs += @('--resume-from-checkpoint', $ResumeFromCheckpoint)
}
& "$PSScriptRoot\.venv\Scripts\python.exe" @trainArgs @args
exit $LASTEXITCODE

