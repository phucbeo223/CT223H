$ErrorActionPreference = 'Stop'
$env:KERAS_BACKEND = 'torch'
$env:KERAS_HOME = Join-Path $PSScriptRoot '.cache\keras'
$env:MPLCONFIGDIR = Join-Path $PSScriptRoot '.cache\matplotlib'
& "$PSScriptRoot\benchmark.ps1" --models legacy_efficientnet_b0 legacy_resnet50 yolov8n_cls --epochs 30 --output-dir results/legacy_papers30 --skip-completed @args
