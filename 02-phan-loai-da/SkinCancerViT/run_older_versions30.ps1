$ErrorActionPreference = 'Stop'
$env:MPLCONFIGDIR = Join-Path $PSScriptRoot '.cache\matplotlib'
$env:HF_HUB_OFFLINE = '1'

& "$PSScriptRoot\benchmark.ps1" `
    --models mobilenet_v3_small yolov8n_cls `
    --split-dir data/2/splits `
    --output-dir results/older_versions30_dataset2_20260924 `
    --epochs 30 `
    --seeds 42 `
    --batch-size 4 `
    --gradient-accumulation 4 `
    --learning-rate 0.0001 `
    --weight-decay 0.0001 `
    --device cuda `
    --save-last `
    @args
